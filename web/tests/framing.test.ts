import { describe, expect, it } from 'vitest';
import { endingOpacity, keyboardFraming } from '../src/framing';
import type { Calibration } from '../src/keyboard/homography';

const side: Calibration = {
  videoWidth: 1920, videoHeight: 1080, up: { x: 0, y: -1 },
  quad: [{ x: 475, y: 307 }, { x: 1721, y: 862 }, { x: 1546, y: 977 }, { x: 318, y: 346 }],
};
describe('keyboard framing', () => {
  it('keeps all four corners and space for both hands in a slanted shot', () => {
    const { x, y, span } = keyboardFraming(side)!;
    expect(span).toBeCloseTo(0.82);
    for (const p of side.quad) {
      const u = (p.x / 1920 - x) / span;
      const v = (p.y / 1080 - y) / span;
      expect(u).toBeGreaterThan(0.045);
      expect(u).toBeLessThan(0.955);
      expect(v).toBeGreaterThan(0.15);
      expect(v).toBeLessThan(0.93);
    }
  });
  it('leaves full-width keyboards and rotated rises untouched', () => {
    expect(keyboardFraming({ ...side, videoWidth: 1750, quad: [
      { x: 20, y: 250 }, ...side.quad.slice(1),
    ] as Calibration['quad'] })).toBeNull();
    expect(keyboardFraming({ ...side, up: { x: 1, y: 0 } })).toBeNull();
  });
  it('finishes synced trails without dimming the live performance', () => {
    expect(endingOpacity(1000, 2500)).toBe(1);
    expect(endingOpacity(210, 500)).toBeCloseTo(0.5);
    expect(endingOpacity(40, 500)).toBe(0);
    expect(endingOpacity(0, 0)).toBe(1);
  });
});
