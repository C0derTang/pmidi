import { afterEach, describe, expect, it, vi } from 'vitest';
import { HandLandmarker, type HandLandmarkerResult } from '@mediapipe/tasks-vision';
import { createDetector, rawHands } from '../src/hands/detector';

function result(score: number): HandLandmarkerResult {
  const points = Array.from({ length: 21 }, (_, i) => ({
    x: 0.1 + 0.03 * i,
    y: 0.5,
    z: 0,
    visibility: 1,
  }));
  return {
    landmarks: [points],
    worldLandmarks: [],
    handedness: [[{ categoryName: 'Right', score, index: 0, displayName: 'Right' }]],
    handednesses: [],
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('hand detector', () => {
  it('uses visible fingertip coverage independently of left/right confidence', () => {
    const complete = result(0.51);
    const clipped = result(0.99);
    clipped.landmarks[0][4].x = -0.1;
    clipped.landmarks[0][8].y = 1.05;
    expect(rawHands(complete)[0]).toMatchObject({ handedness: 'Right', score: 1 });
    expect(rawHands(clipped)[0].score).toBeCloseTo(0.6);
    clipped.landmarks[0][0].x = NaN;
    expect(rawHands(clipped)).toEqual([]);
  });

  it('keeps detecting by image while a video stream loads, fails and retries', async () => {
    vi.stubGlobal('fetch', async (url: string) =>
      new Response(new Uint8Array(100_000), {
        headers: { 'content-type': url.endsWith('.js') ? 'text/javascript' : 'application/wasm' },
      }),
    );
    const image = { detect: vi.fn(() => result(0.9)), close: vi.fn() };
    const video = { detectForVideo: vi.fn(() => result(0.9)), close: vi.fn() };
    const create = vi.spyOn(HandLandmarker, 'createFromOptions')
      .mockResolvedValueOnce(image as unknown as HandLandmarker)
      .mockRejectedValueOnce(new Error('transient'))
      .mockResolvedValueOnce(video as unknown as HandLandmarker);
    const now = vi.spyOn(performance, 'now').mockReturnValue(1);
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('ModuleFactory', undefined);
    const detector = await createDetector({
      delegate: 'CPU',
      maxHands: 2,
      wasmBase: 'data:text/javascript,export default function runtime(){}//',
      modelUrl: 'test-model',
    });
    const job = { stream: 'camera', image: {} as ImageBitmap, timestampMs: 10 };
    expect(detector.detect(job)).toHaveLength(1);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(detector.detect(job)).toHaveLength(1);
    expect(create).toHaveBeenCalledTimes(2);
    now.mockReturnValue(1200);
    expect(detector.detect(job)).toHaveLength(1);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(detector.detect(job)).toHaveLength(1);
    expect(video.detectForVideo).toHaveBeenCalledOnce();
    detector.close();
    expect(image.close).toHaveBeenCalledOnce();
    expect(video.close).toHaveBeenCalledOnce();
  });
});
