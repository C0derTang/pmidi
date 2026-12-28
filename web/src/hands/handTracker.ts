/**
 * Finds hands in the video, with MediaPipe's Hand Landmarker.
 *
 * Each new video frame (requestVideoFrameCallback) is cut into the pieces
 * planner.ts asks for (the whole frame, or a tile around each hand when
 * hands are small in the picture), and the pieces go to a Worker
 * (handWorker.ts) that runs the model. One run takes 10 to 14 ms on a
 * laptop GPU, and 30 to 70 ms without one, which on the main thread would
 * cost the bars most of a frame every time; in the Worker it costs them
 * nothing. While the Worker is busy, frames are skipped: the tracker runs
 * as fast as the model allows and no faster.
 *
 * The model and MediaPipe's runtime are served by the page itself; run
 * scripts/fetch_hand_model.sh once to install them. Without them `start()`
 * rejects, and the page carries on without hands.
 *
 * Tuning: `?hands.<name>=<value>` sets any of planner.ts's TrackerSettings.
 *
 * The exported names and signatures are the contract with main.ts.
 */

import { overridesFromUrl } from '../config';
import { HAND_MODEL_PATH, HAND_WASM_DIR, missingAssetsMessage } from './detector';
import type { WorkerReply, WorkerRequest } from './handWorker';
import {
  createPlanner,
  DEFAULT_TRACKER_SETTINGS,
  type Job,
  type Region,
  type TrackerSettings,
} from './planner';
import { FINGERTIPS, type HandFrame, type HandObservation } from './types';

export type { Region } from './planner';
export { regionForCalibration } from './planner';

export interface HandTrackerStatus {
  state: 'off' | 'loading' | 'running' | 'error';
  /** Video frames analysed per second, lately. */
  fps: number;
  /** Hands found in the most recent frame. */
  hands: number;
  /** Human-readable reason when `state` is 'error'. */
  error?: string;
}

export interface HandTrackerOptions {
  /** Called for every analysed video frame, including frames with no hands. */
  onFrame(frame: HandFrame): void;
  /** Called on state changes and about once a second while running. */
  onStatus?(status: HandTrackerStatus): void;
  maxHands?: number;
  /**
   * Element that exactly covers the video (the stage). When given, the
   * tracker may append one child to it for drawing what it sees; the child
   * must not take pointer events.
   */
  debugLayer?: HTMLElement | null;
  /** Draw the landmarks into the debug layer from the start. */
  debug?: boolean;
}

export interface HandTracker {
  /**
   * Begin analysing frames of `video`, replacing whatever was being
   * analysed. Rejects (and reports state 'error') when the model cannot be
   * loaded; the page then carries on without hands.
   */
  start(video: HTMLVideoElement): Promise<void>;
  stop(): void;
  /**
   * Look for hands only inside `region` (null = the whole picture). Hands
   * are small when all 88 keys are in view, so searching just the keyboard
   * area at full resolution finds them more reliably. Landmarks are still
   * reported in whole-picture video pixels.
   */
  setRegion(region: Region | null): void;
  status(): HandTrackerStatus;
  setDebug(on: boolean): void;
}

/** Running totals, for measuring the tracker: `__pmidi.hands.counters()` in the console. */
export interface HandTrackerCounters {
  /** Video frames the browser presented while tracking. */
  presented: number;
  /** Of those, frames analysed. */
  analysed: number;
  /** Of those, frames skipped because the model was still busy. */
  skipped: number;
  /** Analysed frames by number of hands found: [none, one, two, ...]. */
  byHands: number[];
  /** Total time the model took, ms, and the most for one frame. */
  modelMs: number;
  modelMaxMs: number;
  /** Total time from a frame being presented to its hands being reported, ms. */
  latencyMs: number;
  /** Detection jobs (crops) run. */
  jobs: number;
  /** 'GPU' or 'CPU' once the model is loaded. */
  delegate: string;
}

/** Give up after this many frames in a row on which the model threw. */
const MAX_FAILURES = 5;
const STATUS_EVERY_MS = 1000;
const WORKER_START_TIMEOUT_MS = 30_000;

/** Pairs of landmarks joined by a bone, for drawing. */
const BONES: readonly (readonly [number, number])[] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const JOB_COLOURS: Record<Job['kind'], string> = {
  whole: 'rgba(255, 255, 255, 0.5)',
  fixed: 'rgba(120, 200, 255, 0.8)',
  follow: 'rgba(120, 255, 160, 0.8)',
  sweep: 'rgba(255, 200, 80, 0.8)',
};

type FrameMetadata = { expectedDisplayTime?: number };
type FrameCallback = (now: number, metadata: FrameMetadata) => void;
type FrameVideo = HTMLVideoElement & {
  requestVideoFrameCallback?(callback: FrameCallback): number;
  cancelVideoFrameCallback?(handle: number): void;
};

function siteUrl(path: string): string {
  return new URL(`${import.meta.env.BASE_URL}${path}`, location.href).href;
}

/** The tracker plus its counters; what `createHandTracker` really returns. */
export interface MeasuredHandTracker extends HandTracker {
  counters(): HandTrackerCounters;
}

export function createHandTracker(options: HandTrackerOptions): MeasuredHandTracker {
  const maxHands = options.maxHands ?? 2;
  const settings: TrackerSettings = overridesFromUrl('hands.', DEFAULT_TRACKER_SETTINGS);
  const planner = createPlanner(maxHands, settings);

  const status: HandTrackerStatus = { state: 'off', fps: 0, hands: 0 };
  const counters: HandTrackerCounters = {
    presented: 0,
    analysed: 0,
    skipped: 0,
    byHands: [],
    modelMs: 0,
    modelMaxMs: 0,
    latencyMs: 0,
    jobs: 0,
    delegate: '',
  };

  let worker: Worker | null = null;
  let workerReady: Promise<void> | null = null;
  let video: FrameVideo | null = null;
  /** Bumped by every start() and stop(), so that what an older one began can tell. */
  let generation = 0;
  let frameHandle = 0;
  let usingAnimationFrames = false;
  /** The frame the Worker is working on. */
  let pending: {
    id: number;
    generation: number;
    jobs: Job[];
    timeMs: number;
    presentedMs: number;
  } | null = null;
  let nextId = 1;
  let failures = 0;
  let statusTimer: ReturnType<typeof setInterval> | null = null;
  let analysedAtLastStatus = 0;
  let lastStatusMs = 0;

  let debugOn = options.debug ?? false;
  let canvas: HTMLCanvasElement | null = null;
  let lastDrawn: { jobs: Job[]; hands: HandObservation[] } = { jobs: [], hands: [] };

  function report(): void {
    options.onStatus?.({ ...status });
  }

  function setState(state: HandTrackerStatus['state'], error?: string): void {
    status.state = state;
    if (error === undefined) delete status.error;
    else status.error = error;
    if (state !== 'running') {
      status.fps = 0;
      status.hands = 0;
    }
    report();
  }

  function fail(message: string): void {
    stopFrames();
    dropWorker();
    setState('error', message);
  }

  function dropWorker(): void {
    worker?.terminate();
    worker = null;
    workerReady = null;
    pending = null;
  }

  function stopFrames(): void {
    generation++;
    if (video && frameHandle) {
      if (usingAnimationFrames) cancelAnimationFrame(frameHandle);
      else video.cancelVideoFrameCallback?.(frameHandle);
    }
    frameHandle = 0;
    video = null;
    if (statusTimer !== null) clearInterval(statusTimer);
    statusTimer = null;
  }

  function startWorker(): Promise<void> {
    if (workerReady) return workerReady;
    const made = new Worker(new URL('./handWorker.ts', import.meta.url), { type: 'module' });
    worker = made;
    const ready = new Promise<void>((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error('hand tracking did not start in time')),
        WORKER_START_TIMEOUT_MS,
      );
      made.addEventListener('message', (event: MessageEvent<WorkerReply>) => {
        const reply = event.data;
        if (reply.type === 'ready') {
          clearTimeout(timer);
          counters.delegate = reply.delegate;
          resolve();
        } else if (reply.type === 'failed') {
          clearTimeout(timer);
          reject(new Error(reply.message));
        } else if (reply.type === 'result') {
          onResult(reply);
        }
      });
      made.addEventListener('error', (event) => {
        clearTimeout(timer);
        const message = `hand tracking failed: ${event.message || 'the worker could not be loaded'}`;
        reject(new Error(message));
        // After start-up this is the only word of a Worker that died.
        if (status.state === 'running' && worker === made) fail(message);
      });
    });
    const init: WorkerRequest = {
      type: 'init',
      wasmBase: siteUrl(HAND_WASM_DIR),
      modelUrl: siteUrl(HAND_MODEL_PATH),
      maxHands,
      minDetectionConfidence: settings.minDetection,
      minPresenceConfidence: settings.minPresence,
    };
    made.postMessage(init);
    workerReady = ready;
    return ready;
  }

  function onResult(reply: Extract<WorkerReply, { type: 'result' }>): void {
    const frame = pending;
    if (!frame || reply.id !== frame.id) return;
    pending = null;
    if (frame.generation !== generation) return;

    if (reply.error !== undefined) {
      failures++;
      if (failures >= MAX_FAILURES) {
        fail(`hand tracking failed: ${reply.error}`);
      }
      // Dropping an unreadable frame preserves the difference between a
      // tracking failure and a valid observation of an empty keyboard.
      return;
    }
    failures = 0;

    const hands = planner.ingest(frame.jobs, reply.hands);
    counters.analysed++;
    counters.byHands[hands.length] = (counters.byHands[hands.length] ?? 0) + 1;
    counters.modelMs += reply.costMs;
    counters.modelMaxMs = Math.max(counters.modelMaxMs, reply.costMs);
    counters.latencyMs += performance.now() - frame.presentedMs;
    counters.jobs += frame.jobs.length;
    status.hands = hands.length;
    lastDrawn = { jobs: frame.jobs, hands };
    if (debugOn) draw();
    options.onFrame({ timeMs: frame.timeMs, hands });
  }

  /** A new video frame is on show: send it to the model unless the model is busy. */
  function onVideoFrame(now: number, metadata: FrameMetadata, mine: number): void {
    if (mine !== generation || !video || !worker) return;
    arm(mine);
    counters.presented++;
    if (pending) {
      counters.skipped++;
      return;
    }
    const source = video;
    const width = source.videoWidth;
    const height = source.videoHeight;
    if (!width || !height || source.readyState < 2) return;
    planner.setPicture(width, height);
    const jobs = planner.plan();
    if (jobs.length === 0) return;

    // When this frame is (to be) on screen, on the performance.now() clock.
    const shown = metadata.expectedDisplayTime;
    const timeMs = typeof shown === 'number' && Number.isFinite(shown) ? shown : now;
    const frame = { id: nextId++, generation: mine, jobs, timeMs, presentedMs: performance.now() };
    pending = frame;
    const to = worker;
    Promise.all(
      jobs.map((job) =>
        createImageBitmap(source, job.rect.x, job.rect.y, job.rect.width, job.rect.height),
      ),
    ).then(
      (images) => {
        if (pending !== frame || worker !== to) {
          images.forEach((image) => image.close());
          return;
        }
        const request: WorkerRequest = {
          type: 'detect',
          id: frame.id,
          jobs: jobs.map((job, index) => ({
            image: images[index],
            stream: job.stream,
            timestampMs: Math.round(timeMs),
          })),
        };
        to.postMessage(request, images);
      },
      () => {
        // The frame could not be read (the video was just replaced, say): let it go.
        if (pending === frame) pending = null;
      },
    );
  }

  function arm(mine: number): void {
    if (!video) return;
    if (video.requestVideoFrameCallback) {
      usingAnimationFrames = false;
      frameHandle = video.requestVideoFrameCallback((now, metadata) =>
        onVideoFrame(now, metadata, mine),
      );
    } else {
      // No per-frame callback in this browser: look at every screen refresh
      // and analyse when the video has moved on.
      usingAnimationFrames = true;
      const source = video;
      let lastTime = -1;
      frameHandle = requestAnimationFrame(function poll(now) {
        if (mine !== generation) return;
        if (source.currentTime !== lastTime && !source.paused) {
          lastTime = source.currentTime;
          onVideoFrame(now, {}, mine);
        } else {
          frameHandle = requestAnimationFrame(poll);
        }
      });
    }
  }

  function everySecond(): void {
    const now = performance.now();
    const elapsed = now - lastStatusMs;
    if (elapsed > 0) {
      status.fps = ((counters.analysed - analysedAtLastStatus) * 1000) / elapsed;
    }
    analysedAtLastStatus = counters.analysed;
    lastStatusMs = now;
    if (status.fps === 0) status.hands = 0;
    report();
  }

  // --- debug layer -----------------------------------------------------------

  function ensureCanvas(): HTMLCanvasElement | null {
    if (!options.debugLayer) return null;
    if (!canvas) {
      canvas = document.createElement('canvas');
      canvas.className = 'pmidi-hands-debug';
      canvas.style.pointerEvents = 'none';
      options.debugLayer.appendChild(canvas);
    }
    return canvas;
  }

  function draw(): void {
    const target = ensureCanvas();
    const width = video?.videoWidth ?? 0;
    const height = video?.videoHeight ?? 0;
    if (!target || !width || !height) return;
    if (target.width !== width || target.height !== height) {
      target.width = width;
      target.height = height;
    }
    const g = target.getContext('2d');
    if (!g) return;
    g.clearRect(0, 0, width, height);
    const unit = Math.max(width, height) / 1000;

    const region = planner.region();
    if (region) {
      g.setLineDash([8 * unit, 6 * unit]);
      g.lineWidth = 1.5 * unit;
      g.strokeStyle = 'rgba(255, 255, 255, 0.7)';
      g.strokeRect(region.x, region.y, region.width, region.height);
      g.setLineDash([]);
    }
    g.lineWidth = unit;
    for (const job of lastDrawn.jobs) {
      g.strokeStyle = JOB_COLOURS[job.kind];
      g.strokeRect(job.rect.x, job.rect.y, job.rect.width, job.rect.height);
    }

    g.font = `${12 * unit}px sans-serif`;
    for (const hand of lastDrawn.hands) {
      const colour = hand.handedness === 'Left' ? '#ff9f43' : '#54a0ff';
      g.strokeStyle = colour;
      g.lineWidth = 1.5 * unit;
      g.beginPath();
      for (const [a, b] of BONES) {
        const p = hand.landmarks[a];
        const q = hand.landmarks[b];
        if (!p || !q) continue;
        g.moveTo(p.x, p.y);
        g.lineTo(q.x, q.y);
      }
      g.stroke();
      g.fillStyle = '#fff';
      for (const p of hand.landmarks) {
        g.beginPath();
        g.arc(p.x, p.y, 1.6 * unit, 0, Math.PI * 2);
        g.fill();
      }
      g.fillStyle = '#ff3b6b';
      g.strokeStyle = '#fff';
      g.lineWidth = unit;
      for (const index of FINGERTIPS) {
        const p = hand.landmarks[index];
        if (!p) continue;
        g.beginPath();
        g.arc(p.x, p.y, 3.2 * unit, 0, Math.PI * 2);
        g.fill();
        g.stroke();
      }
      const wrist = hand.landmarks[0];
      if (wrist) {
        g.fillStyle = colour;
        g.fillText(`${hand.handedness} ${hand.score.toFixed(2)}`, wrist.x + 6 * unit, wrist.y);
      }
    }
  }

  // ---------------------------------------------------------------------------

  return {
    async start(next) {
      stopFrames();
      const mine = generation;
      pending = null;
      failures = 0;
      setState('loading');
      try {
        if (typeof Worker === 'undefined' || typeof createImageBitmap === 'undefined') {
          throw new Error('hand tracking needs a browser with Workers and createImageBitmap');
        }
        await startWorker();
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        if (mine === generation) fail(message || missingAssetsMessage('unknown'));
        throw error instanceof Error ? error : new Error(message);
      }
      // Stopped, or started again, while loading: that call has taken over.
      if (mine !== generation) return;
      video = next;
      planner.reset();
      analysedAtLastStatus = counters.analysed;
      lastStatusMs = performance.now();
      statusTimer = setInterval(everySecond, STATUS_EVERY_MS);
      setState('running');
      arm(mine);
    },

    stop() {
      stopFrames();
      dropWorker();
      planner.reset();
      lastDrawn = { jobs: [], hands: [] };
      canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
      setState('off');
    },

    setRegion(region) {
      planner.setRegion(region);
      if (debugOn) draw();
    },

    status: () => ({ ...status }),

    setDebug(on) {
      debugOn = on;
      if (on) {
        draw();
      } else {
        canvas?.remove();
        canvas = null;
      }
    },

    counters: () => ({ ...counters, byHands: [...counters.byHands] }),
  };
}
