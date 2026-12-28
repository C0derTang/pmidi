import { describe, expect, it } from 'vitest';
import { CaptureCadence, smoothVideoTimes } from '../src/record/cadence';

describe('camera capture', () => {
  it('takes each distinct picture once despite jitter, a freeze and a restarted clock', () => {
    const clock = new CaptureCadence(1000 / 30);
    const stamps = [0, 0, 33, 67, 67, 67, 100, 100, 100, 100, 100, 100, 200, 200, 0];
    const captured = stamps.filter((stamp, i) => clock.take(i * 1000 / 60, stamp));
    expect(captured).toEqual([0, 33, 67, 100, 200, 0]);
  });

  it('limits a faster source and samples the demo at the configured rate', () => {
    for (const demo of [true, false]) {
      const clock = new CaptureCadence(1000 / 30);
      const ticks = Array.from({ length: 600 }, (_, i) => i);
      const frames = ticks.filter((i) => clock.take(i * 1000 / 60, demo ? undefined : i));
      expect(frames.length).toBeGreaterThanOrEqual(299);
      expect(frames.length).toBeLessThanOrEqual(301);
    }
  });
});

describe('MP4 canvas timestamps', () => {
  it('softens startup jitter without losing real pauses or moving the audio clock', () => {
    // First ten video packet times from the 18:05:23 take, in 0.1 ms ticks.
    const input = [0, 11, 326, 1731, 2194, 2660, 3002, 3326, 3669, 3992];
    const output = smoothVideoTimes(input, 10000 / 30);
    expect(output[0]).toBe(0);
    expect(output[1]).toBeGreaterThan(150);
    expect(output[3] - output[2]).toBeGreaterThan(1000);
    expect(output.at(-1)).toBe(input.at(-1));
    output.forEach((t, i) => {
      if (i) expect(t).toBeGreaterThan(output[i - 1]);
      expect(Math.abs(t - input[i])).toBeLessThanOrEqual(200);
    });
  });

  it('evens out alternating late and early submissions over a long recording', () => {
    const input = Array.from({ length: 9001 }, (_, i) => i * 100 + (i % 2) * 50);
    const output = smoothVideoTimes(input, 100);
    const intervals = output.slice(1).map((v, i) => v - output[i]);
    expect(Math.min(...intervals)).toBeGreaterThanOrEqual(90);
    expect(Math.max(...intervals)).toBeLessThanOrEqual(110);
    expect(output.at(-1)).toBe(900000);
  });
});
