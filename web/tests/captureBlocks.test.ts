import { describe, expect, it } from 'vitest';
import { BlockAccumulator, rms } from '../src/capture/blocks';

function ramp(length: number, from = 0): Float32Array {
  return Float32Array.from({ length }, (_, i) => from + i);
}

function collect(acc: BlockAccumulator, chunks: [Float32Array, number][]) {
  const out: { samples: number[]; start: number }[] = [];
  for (const [samples, start] of chunks) {
    acc.push(samples, start, (block, startFrame) =>
      out.push({ samples: [...block], start: startFrame }),
    );
  }
  return out;
}

describe('BlockAccumulator', () => {
  it('groups 128-frame quanta into 512-sample blocks stamped with their first frame', () => {
    const acc = new BlockAccumulator(512);
    const chunks: [Float32Array, number][] = [];
    for (let frame = 1000; frame < 1000 + 128 * 9; frame += 128) chunks.push([ramp(128, frame), frame]);
    const blocks = collect(acc, chunks);
    expect(blocks.map((b) => b.start)).toEqual([1000, 1512]);
    expect(blocks[0].samples).toEqual([...ramp(512, 1000)]);
    expect(blocks[1].samples).toEqual([...ramp(512, 1512)]);
    expect(acc.pending).toBe(128);
  });

  it('handles chunk sizes that do not divide the block, losing and repeating nothing', () => {
    const acc = new BlockAccumulator(8);
    const sizes = [3, 5, 1, 13, 2, 7, 9, 8, 8, 4];
    const chunks: [Float32Array, number][] = [];
    let frame = 0;
    for (const size of sizes) {
      chunks.push([ramp(size, frame), frame]);
      frame += size;
    }
    const blocks = collect(acc, chunks);
    expect(blocks).toHaveLength(Math.floor(frame / 8));
    blocks.forEach((block, i) => {
      expect(block.start).toBe(i * 8);
      expect(block.samples).toEqual([...ramp(8, i * 8)]);
    });
    expect(acc.pending).toBe(frame % 8);
  });

  it('passes a whole aligned block through without copying', () => {
    const acc = new BlockAccumulator(4);
    const chunk = ramp(4);
    let seen: Float32Array | null = null;
    acc.push(chunk, 40, (block, start) => {
      seen = block;
      expect(start).toBe(40);
    });
    expect(seen).toBe(chunk);
  });

  it('hands out a fresh buffer per block', () => {
    const acc = new BlockAccumulator(4);
    const kept: Float32Array[] = [];
    acc.push(ramp(2, 0), 0, (b) => kept.push(b));
    acc.push(ramp(6, 2), 2, (b) => kept.push(b));
    acc.push(ramp(4, 8), 8, (b) => kept.push(b));
    expect(kept.map((b) => [...b])).toEqual([
      [0, 1, 2, 3],
      [4, 5, 6, 7],
      [8, 9, 10, 11],
    ]);
    expect(new Set(kept.map((b) => b.buffer)).size).toBe(3);
  });

  it('advances time by framesPerSample for resampled input', () => {
    // 48 kHz clock, 16 kHz samples: each sample is 3 frames.
    const acc = new BlockAccumulator(4, 3);
    const blocks = collect(acc, [
      [ramp(6), 300],
      [ramp(6), 318],
    ]);
    expect(blocks.map((b) => b.start)).toEqual([300, 312, 324]);
  });

  it('takes the block start from the chunk in which the block began', () => {
    const acc = new BlockAccumulator(4);
    // A gap in the clock between the chunks must not move the first block.
    const blocks = collect(acc, [
      [ramp(3), 100],
      [ramp(5), 500],
    ]);
    expect(blocks.map((b) => b.start)).toEqual([100, 501]);
  });

  it('reset drops a partial block', () => {
    const acc = new BlockAccumulator(4);
    const blocks: number[] = [];
    acc.push(ramp(3), 0, (_b, s) => blocks.push(s));
    acc.reset();
    expect(acc.pending).toBe(0);
    acc.push(ramp(4, 10), 10, (_b, s) => blocks.push(s));
    expect(blocks).toEqual([10]);
  });

  it('rejects a bad block size', () => {
    expect(() => new BlockAccumulator(0)).toThrow();
    expect(() => new BlockAccumulator(1.5)).toThrow();
  });
});

describe('rms', () => {
  it('is 0 for silence and for an empty block', () => {
    expect(rms(new Float32Array(512))).toBe(0);
    expect(rms(new Float32Array(0))).toBe(0);
  });

  it('is amplitude / sqrt(2) for a sine', () => {
    const sine = Float32Array.from({ length: 512 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * i) / 32));
    expect(rms(sine)).toBeCloseTo(0.5 / Math.SQRT2, 5);
  });

  it('is clamped to 1 and ignores non-finite samples', () => {
    expect(rms(new Float32Array(16).fill(4))).toBe(1);
    expect(rms(Float32Array.from([NaN, Infinity, 0.5, -0.5]))).toBeCloseTo(Math.sqrt(0.5 / 4), 6);
  });
});
