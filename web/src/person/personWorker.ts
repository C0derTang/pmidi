/**
 * The Worker the person segmenter runs in, so that it never holds up the
 * page's own frames. Small pictures of video frames come in, masks go back.
 */

import { createSegmenter, type Segmenter } from './segmenter';

export type PersonWorkerRequest =
  | { type: 'init'; wasmBase: string; modelUrl: string }
  | { type: 'segment'; id: number; image: ImageBitmap; timestampMs: number };

export type PersonWorkerReply =
  | { type: 'ready'; delegate: string }
  | { type: 'failed'; message: string }
  | {
      type: 'mask';
      id: number;
      data: Uint8Array | null;
      width: number;
      height: number;
      costMs: number;
      error?: string;
    };

const scope = self as unknown as {
  postMessage(message: PersonWorkerReply, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<PersonWorkerRequest>) => void): void;
};

let segmenter: Segmenter | null = null;

const text = (error: unknown) => (error instanceof Error ? error.message : String(error));

scope.addEventListener('message', (event) => {
  const request = event.data;
  if (request.type === 'init') {
    segmenter?.close();
    createSegmenter(request).then(
      (made) => {
        segmenter = made;
        scope.postMessage({ type: 'ready', delegate: made.delegate });
      },
      (error) => scope.postMessage({ type: 'failed', message: text(error) }),
    );
    return;
  }
  const started = performance.now();
  try {
    if (!segmenter) throw new Error('the segmenter is not loaded');
    const mask = segmenter.segment(request.image, request.timestampMs);
    scope.postMessage(
      { type: 'mask', id: request.id, ...mask, costMs: performance.now() - started },
      [mask.data.buffer],
    );
  } catch (error) {
    scope.postMessage({
      type: 'mask',
      id: request.id,
      data: null,
      width: 0,
      height: 0,
      costMs: performance.now() - started,
      error: text(error),
    });
  } finally {
    request.image.close();
  }
});
