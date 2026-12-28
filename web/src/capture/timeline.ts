/**
 * Timekeeping for audio blocks: which block was captured when.
 * Pure logic, no browser APIs, so it runs under vitest in node.
 */

import { BLOCK_MS } from '../protocol';

/** Median lag of the online_amt decision block's start behind the MIDI
 * strike (116–122 ms on the evaluation clips). A preview has the same
 * nominal block as its confirmation, and late adds use the same clock. */
export const ONLINE_AMT_DELAY_MS = 120;

/**
 * Maps the audio context's sample clock onto `performance.now()`.
 *
 * The worklet stamps every chunk with the context frame number of its first
 * sample, which is exact. What is not known is the constant between that
 * clock and the page clock. We learn it from when chunks reach the main
 * thread: a chunk cannot arrive before its last sample was rendered, so
 * `arrival - contextTimeOfChunkEnd` is the true offset plus a delay that is
 * never negative. The smallest value seen recently is therefore the best
 * estimate, and unlike a single arrival time it does not move when the main
 * thread is busy.
 *
 * The minimum is taken over the last one to two `windowMs`, so slow drift
 * between the two clocks is followed. A sustained jump upwards (the context
 * was suspended and its clock stood still) restarts the estimate.
 */
export class AudioClock {
  private currentMin = Infinity;
  private previousMin = Infinity;
  private bucketStart = -Infinity;
  private offset: number | null = null;
  private lateRun = 0;
  private lastEnd = 0;
  private lastArrival = 0;

  constructor(
    private readonly windowMs = 2000,
    private readonly jumpMs = 60,
    private readonly jumpCount = 3,
  ) {}

  /** A chunk whose last sample ends at context time `endMs` arrived at `arrivalMs`. */
  observe(endMs: number, arrivalMs: number): void {
    const raw = arrivalMs - endMs;
    if (!Number.isFinite(raw)) return;

    if (this.offset !== null && raw > this.offset + this.jumpMs) {
      // A stalled main thread delivers a burst of queued worklet messages.
      // While that backlog is shrinking, preserve the original sample clock.
      // Only re-anchor when messages again arrive at roughly audio speed.
      const catchingUp = arrivalMs - this.lastArrival < (endMs - this.lastEnd) / 2;
      this.lateRun = catchingUp ? 0 : this.lateRun + 1;
      if (this.lateRun >= this.jumpCount) this.reset();
    } else {
      this.lateRun = 0;
    }
    const elapsed = Math.max(0, endMs - this.lastEnd);
    this.lastArrival = arrivalMs;
    this.lastEnd = endMs;

    if (arrivalMs - this.bucketStart >= this.windowMs) {
      this.previousMin = this.currentMin;
      this.currentMin = Infinity;
      this.bucketStart = arrivalMs;
    }
    this.currentMin = Math.min(this.currentMin, raw);
    const windowMin = Math.min(this.currentMin, this.previousMin);

    if (this.offset === null || windowMin <= this.offset) {
      // A tighter bound is simply better: take it at once.
      this.offset = windowMin;
    } else {
      // The old minimum aged out. One extra audio callback of delivery
      // latency must not shift all notes by a callback. Allow 500 ppm for
      // clock drift. Actual suspensions are handled separately above.
      this.offset += Math.min((windowMin - this.offset) * 0.1, elapsed * 0.0005);
    }
  }

  /** `performance.now()` minus context time, in ms. Null before any chunk. */
  get offsetMs(): number | null {
    return this.offset;
  }

  /** The `performance.now()` at which context time `contextMs` was rendered. */
  toPerformance(contextMs: number): number | null {
    return this.offset === null ? null : contextMs + this.offset;
  }

  reset(): void {
    this.currentMin = Infinity;
    this.previousMin = Infinity;
    this.bucketStart = -Infinity;
    this.offset = null;
    this.lateRun = 0;
    this.lastEnd = 0;
    this.lastArrival = 0;
  }
}

export interface BlockTimes {
  /** `performance.now()` at which the block's first sample was captured. */
  startMs: number;
  /** `performance.now()` at which the block was handed to the socket, or null if it was dropped. */
  sentMs: number | null;
}

/** Distance from `from` forward to `to` on the uint32 circle. */
function seqDistance(from: number, to: number): number {
  return (to - from) >>> 0;
}

/**
 * Remembers the times of the most recent `capacity` blocks by sequence
 * number. Older entries are overwritten, so memory use is fixed.
 */
export class SeqTimeline {
  private readonly seqs: Float64Array;
  private readonly starts: Float64Array;
  private readonly sents: Float64Array;
  private newestSeq = -1;

  constructor(readonly capacity = 1024) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new Error(`capacity must be a positive integer, got ${capacity}`);
    }
    this.seqs = new Float64Array(capacity).fill(-1);
    this.starts = new Float64Array(capacity);
    this.sents = new Float64Array(capacity);
  }

  record(seq: number, startMs: number, sentMs: number | null): void {
    const slot = seq % this.capacity;
    this.seqs[slot] = seq;
    this.starts[slot] = startMs;
    this.sents[slot] = sentMs ?? NaN;
    this.newestSeq = seq;
  }

  get(seq: number): BlockTimes | undefined {
    if (!Number.isInteger(seq) || seq < 0) return undefined;
    const slot = seq % this.capacity;
    if (this.seqs[slot] !== seq) return undefined;
    const sent = this.sents[slot];
    return { startMs: this.starts[slot], sentMs: Number.isNaN(sent) ? null : sent };
  }

  /**
   * Capture time of block `seq`, never later than `nowMs`.
   *
   * If the entry has been overwritten, the time is worked out from the newest
   * block, since blocks follow one another without gaps. A `seq` that was
   * never recorded (nothing sent yet, or a number from the future) gets
   * `nowMs`.
   */
  startTime(seq: number, nowMs: number): number {
    const entry = this.get(seq);
    if (entry) return Math.min(entry.startMs, nowMs);
    const newest = this.newestSeq < 0 ? undefined : this.get(this.newestSeq);
    if (!newest || !Number.isInteger(seq) || seq < 0) return nowMs;
    const behind = seqDistance(seq, this.newestSeq);
    if (behind >= 0x80000000) return nowMs;
    return Math.min(newest.startMs - behind * BLOCK_MS, nowMs);
  }

  clear(): void {
    this.seqs.fill(-1);
    this.newestSeq = -1;
  }
}
