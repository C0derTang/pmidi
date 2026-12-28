/**
 * MediaPipe Hand Landmarker, wrapped so that the rest of the hand tracking
 * code never touches MediaPipe: pictures go in, hands come out in the
 * coordinates of the picture that was given.
 *
 * Runs wherever it is created. The page creates it inside a Worker
 * (handWorker.ts) so that inference never blocks the bars.
 *
 * Nothing is fetched from the network at large: the WebAssembly runtime and
 * the model come from this page's own server, where
 * scripts/fetch_hand_model.sh puts them.
 */

import { HandLandmarker, type HandLandmarkerResult } from '@mediapipe/tasks-vision';
import { FINGERTIPS, LANDMARKS_PER_HAND, type Handedness } from './types';

/** Where scripts/fetch_hand_model.sh installs things, relative to the site root. */
export const HAND_MODEL_PATH = 'models/hand_landmarker.task';
export const HAND_WASM_DIR = 'mediapipe/wasm';
/**
 * MediaPipe's runtime comes as a classic script and as an ES module. This is
 * the ES module, the one a module Worker can load.
 */
export const HAND_WASM_LOADER = 'vision_wasm_module_internal.js';
export const HAND_WASM_BINARY = 'vision_wasm_module_internal.wasm';

export type Delegate = 'GPU' | 'CPU';

/** One hand as the model reports it, in the picture it was found in. */
export interface RawHand {
  /** 21 landmarks as x0, y0, x1, y1, ... each 0..1 across the picture given. */
  points: Float32Array;
  handedness: Handedness;
  score: number;
}

export interface DetectJob {
  /** The picture to search: usually a crop of the video frame. */
  image: TexImageSource;
  /**
   * Which landmarker to use. '' is the shared one that treats every picture
   * as unrelated to the last (palm detection every time). Any other name is
   * a landmarker of its own that follows hands from one call to the next,
   * and so must always be given the same part of the video.
   */
  stream: string;
  /** Time of the frame in ms; must increase from call to call on a stream. */
  timestampMs: number;
}

export interface DetectorOptions {
  /** Directory holding the WebAssembly runtime (URL, no trailing slash). */
  wasmBase: string;
  modelUrl: string;
  maxHands: number;
  /** Lowest palm-detector score that counts as a hand. */
  minDetectionConfidence?: number;
  /** Lowest landmark-model "this is a hand" score that is kept. */
  minPresenceConfidence?: number;
  /** Only this delegate; by default GPU is tried first, then CPU. */
  delegate?: Delegate;
}

export interface Detector {
  delegate: Delegate;
  detect(job: DetectJob): RawHand[];
  close(): void;
}

function asHandedness(name: string | undefined): Handedness {
  return name === 'Left' || name === 'Right' ? name : 'Unknown';
}

export function rawHands(result: HandLandmarkerResult): RawHand[] {
  const hands: RawHand[] = [];
  for (let i = 0; i < result.landmarks.length; i++) {
    const landmarks = result.landmarks[i];
    // The category score measures left/right classification, not whether
    // we found a hand. MediaPipe has already applied its presence threshold.
    // Prefer complete crops over clipped fingertips from overlapping tiles.
    if (landmarks.length !== LANDMARKS_PER_HAND ||
        landmarks.some((p) => !Number.isFinite(p.x) || !Number.isFinite(p.y))) continue;
    const visible = FINGERTIPS.filter((index) => {
      const { x, y } = landmarks[index];
      return x >= 0 && x <= 1 && y >= 0 && y <= 1;
    });
    const points = new Float32Array(landmarks.length * 2);
    for (let j = 0; j < landmarks.length; j++) {
      points[j * 2] = landmarks[j].x;
      points[j * 2 + 1] = landmarks[j].y;
    }
    const category = result.handedness[i]?.[0];
    hands.push({
      points,
      handedness: asHandedness(category?.categoryName),
      score: visible.length / FINGERTIPS.length,
    });
  }
  return hands;
}

/**
 * Load the model and the runtime. Rejects with a message that names
 * scripts/fetch_hand_model.sh when either is not there.
 */
export async function createDetector(options: DetectorOptions): Promise<Detector> {
  const loaderUrl = `${options.wasmBase}/${HAND_WASM_LOADER}`;
  const wasm = {
    // Empty: the loader is brought in below, not by MediaPipe.
    wasmLoaderPath: '',
    wasmBinaryPath: `${options.wasmBase}/${HAND_WASM_BINARY}`,
  };
  const model = await fetchAsset(options.modelUrl);
  await Promise.all([checkAsset(loaderUrl, 'javascript'), checkAsset(wasm.wasmBinaryPath, 'wasm')]);

  // MediaPipe would load its runtime with importScripts(), which a module
  // Worker does not have, and what it falls back to works once only: a
  // module is not run again when imported a second time, yet MediaPipe wipes
  // the factory the module left behind. So the module is loaded here, once,
  // and its factory handed over before each landmarker is made.
  const globals = globalThis as { ModuleFactory?: unknown };
  let factory: unknown;
  try {
    const loaded = (await import(/* @vite-ignore */ loaderUrl)) as { default?: unknown };
    factory = loaded.default ?? globals.ModuleFactory;
  } catch {
    factory = undefined;
  }
  if (typeof factory !== 'function') throw new Error(missingAssetsMessage(loaderUrl));

  let delegate: Delegate = options.delegate ?? 'GPU';
  const landmarkers = new Map<string, HandLandmarker>();

  async function make(stream: string, on: Delegate): Promise<HandLandmarker> {
    // Read by createFromOptions before it first awaits anything.
    globals.ModuleFactory = factory;
    return HandLandmarker.createFromOptions(wasm, {
      // A copy each time: MediaPipe may keep or consume the buffer it is given.
      baseOptions: { modelAssetBuffer: model.slice(), delegate: on },
      runningMode: stream === '' ? 'IMAGE' : 'VIDEO',
      numHands: options.maxHands,
      minHandDetectionConfidence: options.minDetectionConfidence ?? 0.5,
      minHandPresenceConfidence: options.minPresenceConfidence ?? 0.5,
      minTrackingConfidence: 0.5,
    });
  }

  // The shared landmarker is made up front, so that a machine with no usable
  // GPU is found out here and not in the middle of a frame.
  try {
    landmarkers.set('', await make('', delegate));
  } catch (error) {
    if (options.delegate || delegate === 'CPU') throw error;
    console.warn('hand tracking: no GPU delegate, using the CPU', error);
    delegate = 'CPU';
    landmarkers.set('', await make('', delegate));
  }
  // A browser without a real GPU may still offer WebGL, drawn in software,
  // and the model then takes a second or two per frame where the CPU
  // delegate takes a few tens of ms. So time it, and take the faster.
  if (!options.delegate && delegate === 'GPU') {
    const gpu = landmarkers.get('')!;
    const gpuMs = warmUp(gpu);
    if (gpuMs > SLOW_GPU_MS) {
      try {
        const cpu = await make('', 'CPU');
        const cpuMs = warmUp(cpu);
        if (cpuMs < gpuMs) {
          console.warn(
            `hand tracking: the GPU delegate is slow here (${gpuMs.toFixed(0)} ms against ` +
              `${cpuMs.toFixed(0)} ms), using the CPU`,
          );
          gpu.close();
          delegate = 'CPU';
          landmarkers.set('', cpu);
        } else {
          cpu.close();
        }
      } catch (error) {
        console.warn('hand tracking: no CPU delegate to compare with', error);
      }
    }
  }

  const pending = new Set<string>();
  const retryAfter = new Map<string, number>();
  let closed = false;
  const clock = createStreamClock();

  const detector: Detector = {
    delegate,
    detect(job) {
      const landmarker = landmarkers.get(job.stream);
      if (!landmarker) {
        // The IMAGE detector remains usable while a VIDEO stream loads
        // or recovers. A missing detector is not evidence of empty keys.
        const stream = job.stream;
        if (!pending.has(stream) && performance.now() >= (retryAfter.get(stream) ?? 0)) {
          pending.add(stream);
          void make(stream, delegate).then(
            (made) => {
              if (closed) made.close();
              else landmarkers.set(stream, made);
              retryAfter.delete(stream);
            },
            (error) => {
              console.warn('hand tracking: could not add a stream', error);
              retryAfter.set(stream, performance.now() + 1000);
            },
          ).finally(() => pending.delete(stream));
        }
        return rawHands(landmarkers.get('')!.detect(job.image));
      }
      if (job.stream === '') return rawHands(landmarker.detect(job.image));
      try {
        return rawHands(
          landmarker.detectForVideo(job.image, clock.next(job.stream, job.timestampMs)),
        );
      } catch (error) {
        // A MediaPipe graph that has failed once fails on every later call:
        // drop this stream so that it is made afresh.
        landmarker.close();
        landmarkers.delete(job.stream);
        pending.delete(job.stream);
        clock.forget(job.stream);
        throw error;
      }
    },
    close() {
      closed = true;
      for (const landmarker of landmarkers.values()) landmarker.close();
      landmarkers.clear();
    },
  };
  return detector;
}

/**
 * Timestamps for VIDEO-mode landmarkers. MediaPipe rejects a frame whose
 * timestamp is not later than the last one on the same stream, and its graph
 * then stays broken. A live camera can hand over two frames that round to
 * the same millisecond, so each stream's times are nudged to be strictly
 * increasing.
 */
export function createStreamClock(): {
  next(stream: string, wantedMs: number): number;
  forget(stream: string): void;
} {
  const last = new Map<string, number>();
  return {
    next(stream, wantedMs) {
      const previous = last.get(stream);
      const ms = previous === undefined ? wantedMs : Math.max(wantedMs, previous + 1);
      last.set(stream, ms);
      return ms;
    },
    forget(stream) {
      last.delete(stream);
    },
  };
}

/** A GPU delegate that takes longer than this over an empty picture is suspect, ms. */
const SLOW_GPU_MS = 40;

/** The quickest of a few runs over an empty picture, ms (the first compiles shaders). */
function warmUp(landmarker: HandLandmarker): number {
  if (typeof ImageData === 'undefined') return 0;
  const blank = new ImageData(256, 256);
  let best = Infinity;
  for (let i = 0; i < 3; i++) {
    const started = performance.now();
    try {
      landmarker.detect(blank);
    } catch {
      return Infinity;
    }
    best = Math.min(best, performance.now() - started);
  }
  return best;
}

export function missingAssetsMessage(what: string): string {
  return `hand tracking files are missing (${what}); run scripts/fetch_hand_model.sh`;
}

/**
 * A development server answers a request for a file that is not there with
 * the page itself, so "200 OK" is not enough: the type has to be right too.
 */
function looksRight(response: Response, expect?: string): boolean {
  if (!response.ok) return false;
  const type = response.headers.get('content-type') ?? '';
  if (type.includes('text/html')) return false;
  return expect === undefined || type.includes(expect);
}

export async function checkAsset(url: string, expect: string): Promise<void> {
  let response: Response;
  try {
    response = await fetch(url, { method: 'HEAD' });
  } catch {
    throw new Error(missingAssetsMessage(url));
  }
  if (!looksRight(response, expect)) throw new Error(missingAssetsMessage(url));
}

export async function fetchAsset(url: string): Promise<Uint8Array> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch {
    throw new Error(missingAssetsMessage(url));
  }
  if (!looksRight(response)) throw new Error(missingAssetsMessage(url));
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.length < 100_000) throw new Error(missingAssetsMessage(url));
  return bytes;
}
