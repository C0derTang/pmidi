import { describe, expect, it } from 'vitest';
import { KEYS, NUM_KEYS, NUM_WHITE_KEYS, isBlackKey, keyFor } from '../src/keyboard/layout';

describe('keyboard layout', () => {
  it('has 88 keys: 52 white and 36 black', () => {
    expect(KEYS).toHaveLength(NUM_KEYS);
    expect(NUM_KEYS).toBe(88);
    expect(KEYS.filter((k) => !k.isBlack)).toHaveLength(NUM_WHITE_KEYS);
    expect(KEYS.filter((k) => k.isBlack)).toHaveLength(36);
  });

  it('runs from A0 at u=0 to C8 at u=1', () => {
    expect(KEYS[0].midi).toBe(21);
    expect(KEYS[0].isBlack).toBe(false);
    expect(KEYS[0].u0).toBe(0);
    expect(KEYS[87].midi).toBe(108);
    expect(KEYS[87].isBlack).toBe(false);
    expect(KEYS[87].u1).toBeCloseTo(1, 12);
  });

  it('tiles the white keys edge to edge with equal widths', () => {
    const whites = KEYS.filter((k) => !k.isBlack);
    for (let i = 0; i < whites.length; i++) {
      expect(whites[i].u1 - whites[i].u0).toBeCloseTo(1 / 52, 12);
      if (i > 0) expect(whites[i].u0).toBeCloseTo(whites[i - 1].u1, 12);
    }
  });

  it('centres each black key on the boundary between its white neighbours', () => {
    for (const key of KEYS.filter((k) => k.isBlack)) {
      const below = keyFor(key.midi - 1)!;
      const above = keyFor(key.midi + 1)!;
      expect(below.isBlack).toBe(false);
      expect(above.isBlack).toBe(false);
      expect((key.u0 + key.u1) / 2).toBeCloseTo(below.u1, 12);
      expect(below.u1).toBeCloseTo(above.u0, 12);
      expect(key.u1 - key.u0).toBeLessThan(below.u1 - below.u0);
      expect(key.v1).toBeLessThan(1);
    }
  });

  it('places middle C as the 24th white key', () => {
    const c4 = keyFor(60)!;
    expect(c4.isBlack).toBe(false);
    expect(c4.u0).toBeCloseTo(23 / 52, 12);
  });

  it('knows which pitches are black', () => {
    expect([60, 62, 64, 65, 67, 69, 71].some(isBlackKey)).toBe(false);
    expect([61, 63, 66, 68, 70].every(isBlackKey)).toBe(true);
  });

  it('returns undefined outside the piano range', () => {
    expect(keyFor(20)).toBeUndefined();
    expect(keyFor(109)).toBeUndefined();
  });
});
