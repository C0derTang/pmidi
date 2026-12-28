/**
 * Pure helpers for cutting a sample stream into fixed-size blocks.
 * No browser APIs, so they run under vitest in node.
 */

export type BlockSink = (samples: Float32Array, startFrame: number) => void;

/**
 * Regroups arbitrarily sized chunks into blocks of exactly `blockSize`
 * samples, and keeps track of when each block began.
 *
 * Time is measured in "frames" of whatever clock the caller uses. Each sample
 * advances it by `framesPerSample`: 1 when the samples are at the clock's own
 * rate, or inputRate / outputRate when they have been resampled.
 */
export class BlockAccumulator {
  private buffer: Float32Array;
  private fill = 0;
  private startFrame = 0;

  constructor(
    readonly blockSize: number,
    private readonly framesPerSample = 1,
  ) {
    if (!Number.isInteger(blockSize) || blockSize <= 0) {
      throw new Error(`block size must be a positive integer, got ${blockSize}`);
    }
    this.buffer = new Float32Array(blockSize);
  }

  /** Samples waiting for the rest of their block. */
  get pending(): number {
    return this.fill;
  }

  /**
   * Add `samples`, the first of which sits at `startFrame`. `emit` is called
   * once per completed block with a buffer the receiver may keep.
   */
  push(samples: Float32Array, startFrame: number, emit: BlockSink): void {
    if (this.fill === 0 && samples.length === this.blockSize) {
      emit(samples, startFrame);
      return;
    }
    let read = 0;
    while (read < samples.length) {
      if (this.fill === 0) this.startFrame = startFrame + read * this.framesPerSample;
      const count = Math.min(samples.length - read, this.blockSize - this.fill);
      this.buffer.set(samples.subarray(read, read + count), this.fill);
      this.fill += count;
      read += count;
      if (this.fill === this.blockSize) {
        const block = this.buffer;
        this.buffer = new Float32Array(this.blockSize);
        this.fill = 0;
        emit(block, this.startFrame);
      }
    }
  }

  /** Drop a partly filled block, for example after a gap in the input. */
  reset(): void {
    this.fill = 0;
  }
}

/** Root-mean-square level, clamped to 0..1. Non-finite samples count as 0. */
export function rms(samples: Float32Array): number {
  if (samples.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    if (Number.isFinite(s)) sum += s * s;
  }
  return Math.min(1, Math.sqrt(sum / samples.length));
}
