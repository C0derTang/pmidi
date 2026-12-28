import { describe, expect, it } from 'vitest';
import { createSilenceGate, levelDb } from '../src/capture/silence';

const BLOCK = 32;
const LOUD = 0.05; // -26 dB
const QUIET = 0.0005; // -66 dB: the meter shows -∞

function feed(gate: ReturnType<typeof createSilenceGate>, levels: number[], fromMs = 0): number {
  let t = fromMs;
  for (const level of levels) {
    gate.block(level, t);
    t += BLOCK;
  }
  return t;
}

describe('silence gate', () => {
  it('measures levels the way the meter does', () => {
    expect(levelDb(0)).toBe(-Infinity);
    expect(levelDb(1)).toBe(0);
    expect(levelDb(QUIET)).toBeLessThan(-60);
  });

  it('lets everything through before any audio is known', () => {
    expect(createSilenceGate(-60, 250, BLOCK).allowsOn(1000)).toBe(true);
  });

  it('keeps out a note-on when its block and every later one were silent', () => {
    const gate = createSilenceGate(-60, 250, BLOCK);
    feed(gate, Array(20).fill(QUIET));
    expect(gate.allowsOn(5 * BLOCK)).toBe(false);
  });

  it('passes a note-on with sound in its block or since', () => {
    const gate = createSilenceGate(-60, 250, BLOCK);
    feed(gate, [QUIET, QUIET, QUIET, LOUD, QUIET, QUIET]);
    expect(gate.allowsOn(3 * BLOCK)).toBe(true);
    expect(gate.allowsOn(1 * BLOCK)).toBe(true);
    // Stamped after the sound stopped: only silence from then on.
    expect(gate.allowsOn(4 * BLOCK + 1)).toBe(false);
  });

  it('does not let an unrelated later attack validate an old note dated in silence', () => {
    const gate = createSilenceGate(-60, 250, BLOCK);
    feed(gate, [...Array(20).fill(QUIET), LOUD]);
    expect(gate.allowsOn(10 * BLOCK)).toBe(false);
  });

  it('calls for a release once, after the silence has lasted', () => {
    const gate = createSilenceGate(-60, 250, BLOCK);
    let t = feed(gate, [LOUD, LOUD]);
    t = feed(gate, Array(5).fill(QUIET), t);
    expect(gate.releaseDue()).toBe(false); // 160 ms of silence
    t = feed(gate, Array(4).fill(QUIET), t);
    expect(gate.releaseDue()).toBe(true);
    expect(gate.releaseDue()).toBe(false);
    feed(gate, [LOUD, ...Array(10).fill(QUIET)], t);
    expect(gate.releaseDue()).toBe(true);
  });
});
