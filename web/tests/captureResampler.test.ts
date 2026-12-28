import { describe, expect, it } from 'vitest';
import { StreamResampler } from '../src/capture/resampler';

function sine(freq: number, rate: number, length: number, amplitude = 0.5): Float32Array {
  return Float32Array.from({ length }, (_, i) => amplitude * Math.sin((2 * Math.PI * freq * i) / rate));
}

function runInChunks(resampler: StreamResampler, input: Float32Array, sizes: number[]): Float32Array {
  const parts: Float32Array[] = [];
  let offset = 0;
  for (let i = 0; offset < input.length; i++) {
    const size = sizes[i % sizes.length];
    parts.push(resampler.process(input.subarray(offset, offset + size)));
    offset += size;
  }
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

function rmsOf(samples: Float32Array): number {
  let sum = 0;
  for (const s of samples) sum += s * s;
  return Math.sqrt(sum / samples.length);
}

describe('StreamResampler', () => {
  for (const inputRate of [48000, 44100, 32000, 8000]) {
    it(`converts a 440 Hz tone from ${inputRate} Hz to 16 kHz with no time shift`, () => {
      const resampler = new StreamResampler(inputRate, 16000);
      const out = runInChunks(resampler, sine(440, inputRate, inputRate), [128]);
      // About one second comes out, short only by the filter's look-ahead.
      expect(out.length).toBeGreaterThan(16000 - 64);
      expect(out.length).toBeLessThanOrEqual(16000);
      // Output sample n is the input signal at time n / 16000: the same sine,
      // in phase. Skip the start, where the filter sees the stream's beginning.
      let worst = 0;
      for (let n = 400; n < out.length; n++) {
        const ideal = 0.5 * Math.sin((2 * Math.PI * 440 * n) / 16000);
        worst = Math.max(worst, Math.abs(out[n] - ideal));
      }
      expect(worst).toBeLessThan(1e-3);
    });
  }

  it('keeps a tone near the top of the piano (4186 Hz) at full level', () => {
    const resampler = new StreamResampler(48000, 16000);
    const out = runInChunks(resampler, sine(4186, 48000, 48000), [512]);
    expect(rmsOf(out.subarray(400))).toBeCloseTo(0.5 / Math.SQRT2, 3);
  });

  it('removes what would alias: 10 kHz at 48 kHz is above the new Nyquist', () => {
    const resampler = new StreamResampler(48000, 16000);
    const out = runInChunks(resampler, sine(10000, 48000, 48000), [512]);
    // Better than 50 dB down from the input's 0.354 RMS.
    expect(rmsOf(out.subarray(400))).toBeLessThan(0.354 * 10 ** (-50 / 20));
  });

  it('passes DC at unity gain', () => {
    const resampler = new StreamResampler(44100, 16000);
    const out = runInChunks(resampler, new Float32Array(44100).fill(0.25), [512]);
    for (let n = 400; n < out.length; n++) expect(out[n]).toBeCloseTo(0.25, 5);
  });

  it('gives identical output however the input is chunked', () => {
    const input = Float32Array.from({ length: 20000 }, (_, i) => Math.sin(i * 0.05) * Math.cos(i * 0.0031));
    const whole = new StreamResampler(44100, 16000).process(input);
    const pieces = runInChunks(new StreamResampler(44100, 16000), input, [128, 1, 511, 37, 1024, 3]);
    expect(pieces.length).toBe(whole.length);
    expect([...pieces]).toEqual([...whole]);
  });

  it('counts output samples so each one can be placed in time', () => {
    const resampler = new StreamResampler(48000, 16000);
    expect(resampler.ratio).toBe(3);
    expect(resampler.produced).toBe(0);
    let total = 0;
    for (let i = 0; i < 10; i++) {
      const before = resampler.produced;
      const out = resampler.process(new Float32Array(512));
      expect(resampler.produced).toBe(before + out.length);
      total += out.length;
    }
    // Position of the next output never runs ahead of the input received.
    expect(total * 3).toBeLessThanOrEqual(5120);
    expect(total * 3).toBeGreaterThan(5120 - resampler.latencySamples - 3);
  });

  it('reset starts a new stream at position 0', () => {
    const resampler = new StreamResampler(48000, 16000);
    const first = resampler.process(sine(440, 48000, 4800));
    resampler.reset();
    expect(resampler.produced).toBe(0);
    const again = resampler.process(sine(440, 48000, 4800));
    expect([...again]).toEqual([...first]);
  });

  it('rejects nonsense rates', () => {
    expect(() => new StreamResampler(0, 16000)).toThrow();
    expect(() => new StreamResampler(48000, NaN)).toThrow();
  });
});
