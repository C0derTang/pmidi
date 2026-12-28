/**
 * The Worker that hand detection runs in, so that it never holds up the
 * page's own frames. It is a thin shell around detector.ts: crops of video
 * frames arrive as ImageBitmaps, hands go back.
 */

import { createDetector, type Delegate, type Detector, type RawHand } from './detector';

export interface WorkerInit {
  type: 'init';
  wasmBase: string;
  modelUrl: string;
  maxHands: number;
  minDetectionConfidence?: number;
  minPresenceConfidence?: number;
  delegate?: Delegate;
}

export interface WorkerJob {
  image: ImageBitmap;
  stream: string;
  timestampMs: number;
}

export interface WorkerDetect {
  type: 'detect';
  id: number;
  jobs: WorkerJob[];
}

export type WorkerRequest = WorkerInit | WorkerDetect;

export type WorkerReply =
  | { type: 'ready'; delegate: Delegate }
  | { type: 'failed'; message: string }
  | {
      type: 'result';
      id: number;
      /** Hands per job, in job order. */
      hands: RawHand[][];
      /** Time spent inside the model for all the jobs together, ms. */
      costMs: number;
      /** Set when detection threw; `hands` is then empty lists. */
      error?: string;
    };

const scope = self as unknown as {
  postMessage(message: WorkerReply, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<WorkerRequest>) => void): void;
};

let detector: Detector | null = null;

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function init(request: WorkerInit): Promise<void> {
  try {
    detector?.close();
    detector = await createDetector(request);
    scope.postMessage({ type: 'ready', delegate: detector.delegate });
  } catch (error) {
    scope.postMessage({ type: 'failed', message: message(error) });
  }
}

function detect(request: WorkerDetect): void {
  const hands: RawHand[][] = [];
  const transfer: Transferable[] = [];
  let failure: string | undefined;
  const started = performance.now();
  for (const job of request.jobs) {
    let found: RawHand[] = [];
    if (detector && failure === undefined) {
      try {
        found = detector.detect(job);
      } catch (error) {
        failure = message(error);
      }
    }
    job.image.close();
    hands.push(found);
    for (const hand of found) transfer.push(hand.points.buffer);
  }
  scope.postMessage(
    { type: 'result', id: request.id, hands, costMs: performance.now() - started, error: failure },
    transfer,
  );
}

scope.addEventListener('message', (event) => {
  const request = event.data;
  if (request.type === 'init') void init(request);
  else if (request.type === 'detect') detect(request);
});
