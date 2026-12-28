/**
 * Finds where the player is in each video frame, so that the bars can be
 * drawn behind them (see `BarRenderer.setPerson`).
 *
 * Every new video frame (requestVideoFrameCallback) is shrunk to
 * `MASK_WIDTH` wide and handed to a Worker (personWorker.ts) running the
 * segmenter; frames that arrive while it is busy are skipped. A run takes a
 * few ms on a laptop GPU. Masks carry the time their frame was shown, the
 * same clock as the hand frames and the notes.
 *
 * Never fatal: without the model (scripts/fetch_hand_model.sh) `start`
 * rejects and the bars are simply drawn over everything, as before.
 */

import { HAND_WASM_DIR } from '../hands/detector';
import type { PersonWorkerReply, PersonWorkerRequest } from './personWorker';
import { PERSON_MODEL_PATH } from './segmenter';

/** Where the person is in one video frame. */
export interface PersonMask {
  /** `performance.now()` time the frame was shown, ms. */
  timeMs: number;
  width: number;
  height: number;
  /** width * height bytes, rows from the top: 0 not the person, 255 the person. */
  data: Uint8Array;
}

export interface PersonTrackerStatus {
  state: 'off' | 'loading' | 'running' | 'error';
  fps: number;
  error?: string;
}

export interface PersonTracker {
  start(video: HTMLVideoElement): Promise<void>;
  stop(): void;
}

export interface PersonTrackerOptions {
  onMask(mask: PersonMask): void;
  onStatus?(status: PersonTrackerStatus): void;
}

/** Width of the picture the segmenter is given; its model works at 256x256. */
const MASK_WIDTH = 384;
const MAX_FAILURES = 5;
const START_TIMEOUT_MS = 30_000;

type FrameMetadata = { expectedDisplayTime?: number };
type FrameVideo = HTMLVideoElement & {
  requestVideoFrameCallback?(callback: (now: number, metadata: FrameMetadata) => void): number;
  cancelVideoFrameCallback?(handle: number): void;
};

function siteUrl(path: string): string {
  return new URL(`${import.meta.env.BASE_URL}${path}`, location.href).href;
}

export function createPersonTracker(options: PersonTrackerOptions): PersonTracker {
  let worker: Worker | null = null;
  let ready: Promise<void> | null = null;
  let video: FrameVideo | null = null;
  let generation = 0;
  let handle = 0;
  let viaAnimationFrames = false;
  let busy: { id: number; timeMs: number } | null = null;
  let nextId = 1;
  let failures = 0;
  let done = 0;
  let statusTimer: ReturnType<typeof setInterval> | null = null;
  const status: PersonTrackerStatus = { state: 'off', fps: 0 };

  function report(state: PersonTrackerStatus['state'], error?: string): void {
    status.state = state;
    if (error === undefined) delete status.error;
    else status.error = error;
    if (state !== 'running') status.fps = 0;
    options.onStatus?.({ ...status });
  }

  function stopFrames(): void {
    if (video && handle) {
      if (viaAnimationFrames) cancelAnimationFrame(handle);
      else video.cancelVideoFrameCallback?.(handle);
    }
    handle = 0;
    if (statusTimer) clearInterval(statusTimer);
    statusTimer = null;
  }

  function ensureWorker(): Promise<void> {
    if (ready) return ready;
    const made = new Worker(new URL('./personWorker.ts', import.meta.url), { type: 'module' });
    worker = made;
    ready = new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('the segmenter took too long to load')), START_TIMEOUT_MS);
      made.addEventListener('message', function first(event: MessageEvent<PersonWorkerReply>) {
        const reply = event.data;
        if (reply.type === 'ready') resolve();
        else if (reply.type === 'failed') reject(new Error(reply.message));
        else return;
        clearTimeout(timer);
        made.removeEventListener('message', first);
      });
      made.addEventListener('error', (event) => {
        clearTimeout(timer);
        reject(new Error(event.message || 'the segmenter worker failed'));
      });
    });
    made.addEventListener('message', (event: MessageEvent<PersonWorkerReply>) => {
      const reply = event.data;
      if (reply.type !== 'mask' || !busy || reply.id !== busy.id) return;
      const timeMs = busy.timeMs;
      busy = null;
      if (!reply.data) {
        if (++failures >= MAX_FAILURES) {
          stopFrames();
          report('error', reply.error ?? 'segmentation failed');
        }
        return;
      }
      failures = 0;
      done++;
      options.onMask({ timeMs, width: reply.width, height: reply.height, data: reply.data });
    });
    const init: PersonWorkerRequest = {
      type: 'init',
      wasmBase: siteUrl(HAND_WASM_DIR),
      modelUrl: siteUrl(PERSON_MODEL_PATH),
    };
    made.postMessage(init);
    ready.catch(() => {
      made.terminate();
      if (worker === made) {
        worker = null;
        ready = null;
      }
    });
    return ready;
  }

  function onFrame(mine: number, now: number, metadata: FrameMetadata): void {
    if (mine !== generation || !video) return;
    schedule(mine);
    if (busy || !worker || video.readyState < 2 || !video.videoWidth) return;
    const shown = metadata.expectedDisplayTime;
    const timeMs = typeof shown === 'number' && Number.isFinite(shown) ? shown : now;
    const width = Math.min(MASK_WIDTH, video.videoWidth);
    const height = Math.max(1, Math.round((width * video.videoHeight) / video.videoWidth));
    const id = nextId++;
    busy = { id, timeMs };
    const to = worker;
    createImageBitmap(video, { resizeWidth: width, resizeHeight: height, resizeQuality: 'medium' }).then(
      (image) => {
        if (mine !== generation || worker !== to) {
          image.close();
          busy = null;
          return;
        }
        const request: PersonWorkerRequest = { type: 'segment', id, image, timestampMs: timeMs };
        to.postMessage(request, [image]);
      },
      () => {
        busy = null;
      },
    );
  }

  function schedule(mine: number): void {
    if (!video) return;
    if (video.requestVideoFrameCallback) {
      viaAnimationFrames = false;
      handle = video.requestVideoFrameCallback((now, metadata) => onFrame(mine, now, metadata));
    } else {
      viaAnimationFrames = true;
      handle = requestAnimationFrame((now) => onFrame(mine, now, {}));
    }
  }

  return {
    async start(next) {
      stopFrames();
      const mine = ++generation;
      video = next as FrameVideo;
      busy = null;
      failures = 0;
      report('loading');
      try {
        if (typeof Worker === 'undefined' || typeof createImageBitmap === 'undefined') {
          throw new Error('needs Workers and createImageBitmap');
        }
        await ensureWorker();
      } catch (error) {
        if (mine === generation) report('error', error instanceof Error ? error.message : String(error));
        throw error;
      }
      if (mine !== generation) return;
      report('running');
      done = 0;
      let lastMs = performance.now();
      statusTimer = setInterval(() => {
        const nowMs = performance.now();
        status.fps = (done * 1000) / Math.max(1, nowMs - lastMs);
        done = 0;
        lastMs = nowMs;
        options.onStatus?.({ ...status });
      }, 1000);
      schedule(mine);
    },

    stop() {
      generation++;
      stopFrames();
      busy = null;
      report('off');
    },
  };
}
