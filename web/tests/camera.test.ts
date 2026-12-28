import { afterEach, expect, it, vi } from 'vitest';
import { focusKeyboard, openVideo } from '../src/capture/devices';
import type { Calibration } from '../src/keyboard/homography';

// The oblique view in the Dec 19 take. The middle keys are left of the
// arithmetic mean of the four corners because the bass end is farther away.
const keys: Calibration = {
  videoWidth: 1920,
  videoHeight: 1080,
  quad: [{ x: 475, y: 307 }, { x: 1721, y: 862 }, { x: 1546, y: 977 }, { x: 318, y: 346 }],
  up: { x: 0, y: -1 },
};

function camera(focusMode = ['continuous']) {
  const track = {
    readyState: 'live',
    getCapabilities: () => ({ focusMode }),
    getConstraints: () => ({ width: 1920, height: 1080, frameRate: 29.97 }),
    applyConstraints: vi.fn(async (_constraints: MediaTrackConstraints) => {}),
  };
  const stream = { getVideoTracks: () => [track] } as unknown as MediaStream;
  const getUserMedia = vi.fn(async (_constraints: MediaStreamConstraints) => stream);
  vi.stubGlobal('navigator', {
    mediaDevices: { getUserMedia, getSupportedConstraints: () => ({ pointsOfInterest: true }) },
  });
  return { track, stream, getUserMedia };
}

afterEach(() => vi.unstubAllGlobals());

it('requires only the chosen device, allowing a lower-rate or smaller native feed', async () => {
  const { stream, getUserMedia } = camera();
  expect(await openVideo('selected')).toBe(stream);
  expect(getUserMedia).toHaveBeenCalledWith({
    audio: false,
    video: {
      deviceId: { exact: 'selected' },
      width: { ideal: 1920 },
      height: { ideal: 1080 },
      aspectRatio: { ideal: 16 / 9 },
      frameRate: { ideal: 30 },
      resizeMode: { ideal: 'none' },
      backgroundBlur: { ideal: false },
    },
  });
});

it('meters the projected center of the keyboard without changing size, cadence or zoom', async () => {
  const { stream, track } = camera();
  await focusKeyboard(stream, keys);
  expect(track.applyConstraints).toHaveBeenCalledWith({
    ...track.getConstraints(),
    advanced: [{
      focusMode: 'continuous',
      pointsOfInterest: [{ x: expect.closeTo(0.44284, 5), y: expect.closeTo(0.50163, 5) }],
    }],
  });
});

it('leaves a fixed-focus camera alone and tolerates an advertised control failing', async () => {
  const fixed = camera(['manual']);
  await focusKeyboard(fixed.stream, keys);
  expect(fixed.track.applyConstraints).not.toHaveBeenCalled();
  const { stream, track } = camera();
  track.applyConstraints.mockRejectedValueOnce(new Error('unsupported focus point'));
  await focusKeyboard(stream, keys);
  expect(track.applyConstraints).toHaveBeenCalledOnce();
});
