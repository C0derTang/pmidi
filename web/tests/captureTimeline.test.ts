import { describe, expect, it } from 'vitest';
import { ActiveNotes } from '../src/capture/activeNotes';
import { AudioClock, SeqTimeline } from '../src/capture/timeline';
import { BLOCK_MS } from '../src/protocol';

/** Deterministic pseudo-random numbers in 0..1. */
function lcg(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

describe('AudioClock', () => {
  it('knows nothing before the first chunk', () => {
    const clock = new AudioClock();
    expect(clock.offsetMs).toBeNull();
    expect(clock.toPerformance(100)).toBeNull();
  });

  it('recovers the clock offset despite late, jittery arrivals', () => {
    const clock = new AudioClock();
    const random = lcg(1);
    const offset = 5000; // performance.now() when context time was 0
    const estimates: number[] = [];
    for (let i = 1; i <= 300; i++) {
      const endMs = i * BLOCK_MS;
      // Mostly 0-20 ms late, as with a busy main thread; never early.
      const delay = 0.2 + random() * 20;
      clock.observe(endMs, offset + endMs + delay);
      estimates.push(clock.offsetMs as number);
    }
    const settled = estimates.slice(30);
    // Within a millisecond or so of the truth, where single arrivals are off by up to 20.
    expect(Math.max(...settled)).toBeLessThan(offset + 1.5);
    expect(Math.min(...settled)).toBeGreaterThanOrEqual(offset + 0.2);
    // And steady: successive timestamps barely move against each other.
    const steps = settled.slice(1).map((v, i) => Math.abs(v - settled[i]));
    expect(Math.max(...steps)).toBeLessThan(1);
    expect(clock.toPerformance(1234)).toBeCloseTo(1234 + (clock.offsetMs as number), 9);
  });

  it('follows slow drift between the two clocks', () => {
    const clock = new AudioClock();
    // Audio clock runs 200 ppm slow: the offset grows 0.2 ms per second.
    for (let i = 1; i <= 2000; i++) {
      const endMs = i * BLOCK_MS;
      clock.observe(endMs, 100 + endMs * 1.0002 + 0.1);
    }
    const truth = 100 + 2000 * BLOCK_MS * 0.0002;
    // The estimate is a minimum over the last 2-4 s, so it trails by under 1 ms.
    expect(clock.offsetMs as number).toBeGreaterThan(truth - 1);
    expect(clock.offsetMs as number).toBeLessThanOrEqual(truth + 0.2);
  });

  it('re-anchors after the context clock stood still', () => {
    const clock = new AudioClock();
    for (let i = 1; i <= 50; i++) clock.observe(i * BLOCK_MS, 1000 + i * BLOCK_MS);
    expect(clock.offsetMs).toBeCloseTo(1000, 6);
    // Suspended for 700 ms: context time did not advance, the page clock did.
    for (let i = 51; i <= 53; i++) clock.observe(i * BLOCK_MS, 1700 + i * BLOCK_MS);
    expect(clock.offsetMs).toBeCloseTo(1700, 6);
  });

  it('is not thrown by one or two very late chunks', () => {
    const clock = new AudioClock();
    for (let i = 1; i <= 50; i++) clock.observe(i * BLOCK_MS, 1000 + i * BLOCK_MS);
    clock.observe(51 * BLOCK_MS, 1000 + 51 * BLOCK_MS + 300);
    clock.observe(52 * BLOCK_MS, 1000 + 52 * BLOCK_MS + 268);
    clock.observe(53 * BLOCK_MS, 1000 + 53 * BLOCK_MS);
    expect(clock.offsetMs).toBeCloseTo(1000, 6);
  });

  it('preserves sample spacing when queued chunks arrive together after a main-thread stall', () => {
    const clock = new AudioClock();
    for (let i = 1; i <= 5; i++) clock.observe(i * BLOCK_MS, 1000 + i * BLOCK_MS);
    for (let i = 6; i <= 15; i++) {
      clock.observe(i * BLOCK_MS, 1000 + 15 * BLOCK_MS);
      expect(clock.toPerformance((i - 1) * BLOCK_MS)).toBe(1000 + (i - 1) * BLOCK_MS);
    }
  });

  it('does not mistake one extra callback of delivery delay for rapid audio clock drift', () => {
    const clock = new AudioClock();
    for (let i = 1; i <= 200; i++) {
      clock.observe(i * BLOCK_MS, 1000 + i * BLOCK_MS + (i >= 4 ? 10 : 0));
    }
    expect(clock.offsetMs).toBeLessThan(1002);
  });

  it('ignores non-finite observations', () => {
    const clock = new AudioClock();
    clock.observe(NaN, 10);
    expect(clock.offsetMs).toBeNull();
  });
});

describe('SeqTimeline', () => {
  it('returns what was recorded', () => {
    const timeline = new SeqTimeline(8);
    timeline.record(0, 100, 140);
    timeline.record(1, 132, null);
    expect(timeline.get(0)).toEqual({ startMs: 100, sentMs: 140 });
    expect(timeline.get(1)).toEqual({ startMs: 132, sentMs: null });
    expect(timeline.get(2)).toBeUndefined();
    expect(timeline.get(-1)).toBeUndefined();
    expect(timeline.get(1.5)).toBeUndefined();
  });

  it('keeps only the newest `capacity` entries', () => {
    const timeline = new SeqTimeline(8);
    for (let seq = 0; seq < 100; seq++) timeline.record(seq, seq * BLOCK_MS, seq * BLOCK_MS + 40);
    expect(timeline.get(91)).toBeUndefined();
    for (let seq = 92; seq < 100; seq++) expect(timeline.get(seq)?.startMs).toBe(seq * BLOCK_MS);
  });

  it('works out the time of an evicted block from the newest one', () => {
    const timeline = new SeqTimeline(8);
    for (let seq = 0; seq < 100; seq++) timeline.record(seq, 1000 + seq * BLOCK_MS, null);
    expect(timeline.startTime(99, 1e9)).toBe(1000 + 99 * BLOCK_MS);
    expect(timeline.startTime(10, 1e9)).toBe(1000 + 10 * BLOCK_MS);
  });

  it('falls back to now for a seq it cannot place', () => {
    const empty = new SeqTimeline(8);
    expect(empty.startTime(3, 777)).toBe(777);
    const timeline = new SeqTimeline(8);
    timeline.record(5, 100, null);
    expect(timeline.startTime(6, 777)).toBe(777); // not sent yet
    expect(timeline.startTime(NaN, 777)).toBe(777);
    expect(timeline.startTime(-4, 777)).toBe(777);
  });

  it('never reports a time later than now', () => {
    const timeline = new SeqTimeline(8);
    timeline.record(0, 500, null);
    expect(timeline.startTime(0, 450)).toBe(450);
  });

  it('survives the uint32 sequence number wrapping', () => {
    const timeline = new SeqTimeline(1024);
    const top = 0xffffffff;
    timeline.record(top - 1, 1000, null);
    timeline.record(top, 1032, null);
    timeline.record(0, 1064, null);
    timeline.record(1, 1096, null);
    expect(timeline.get(top)?.startMs).toBe(1032);
    expect(timeline.get(0)?.startMs).toBe(1064);
    // Evicted, but just before the wrap: 2000 blocks older than seq 1.
    expect(timeline.startTime((1 - 2000) >>> 0, 1e9)).toBe(1096 - 2000 * BLOCK_MS);
  });

  it('clear forgets everything', () => {
    const timeline = new SeqTimeline(8);
    timeline.record(0, 100, 101);
    timeline.clear();
    expect(timeline.get(0)).toBeUndefined();
    expect(timeline.startTime(0, 5)).toBe(5);
  });
});

describe('ActiveNotes', () => {
  it('tracks which notes are on, lowest first', () => {
    const notes = new ActiveNotes();
    expect(notes.apply('on', 67)).toBe(true);
    expect(notes.apply('on', 48)).toBe(true);
    expect(notes.apply('on', 60)).toBe(true);
    expect(notes.apply('off', 60)).toBe(true);
    expect(notes.list()).toEqual([48, 67]);
    expect(notes.has(48)).toBe(true);
    expect(notes.has(60)).toBe(false);
    expect(notes.size).toBe(2);
  });

  it('reports repeats so on and off stay paired', () => {
    const notes = new ActiveNotes();
    expect(notes.apply('off', 60)).toBe(false);
    expect(notes.apply('on', 60)).toBe(true);
    expect(notes.apply('on', 60)).toBe(false);
    expect(notes.apply('off', 60)).toBe(true);
    expect(notes.apply('off', 60)).toBe(false);
  });

  it('drain returns the held notes in order and leaves none', () => {
    const notes = new ActiveNotes();
    for (const midi of [72, 36, 60]) notes.apply('on', midi);
    expect(notes.drain()).toEqual([36, 60, 72]);
    expect(notes.size).toBe(0);
    expect(notes.drain()).toEqual([]);
  });
});
