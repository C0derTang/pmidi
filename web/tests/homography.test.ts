import { describe, expect, it } from 'vitest';
import {
  homographyFromQuad,
  invert,
  isValidQuad,
  pixelsPerMetreAt,
  project,
  unproject,
  type Quad,
} from '../src/keyboard/homography';
import { KEYBOARD_WIDTH_M } from '../src/keyboard/layout';

const rect: Quad = [
  { x: 100, y: 200 },
  { x: 1100, y: 200 },
  { x: 1100, y: 320 },
  { x: 100, y: 320 },
];

// A keyboard seen from the left and above: far end smaller.
const perspective: Quad = [
  { x: 220, y: 310 },
  { x: 1010, y: 240 },
  { x: 1180, y: 330 },
  { x: 150, y: 470 },
];

const CORNERS: [number, number][] = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1],
];

describe('homography', () => {
  for (const [name, quad] of [
    ['rectangle', rect],
    ['perspective', perspective],
  ] as const) {
    it(`maps the unit square's corners onto a ${name} quad`, () => {
      const m = homographyFromQuad(quad);
      CORNERS.forEach(([u, v], i) => {
        const p = project(m, u, v);
        expect(p.x).toBeCloseTo(quad[i].x, 6);
        expect(p.y).toBeCloseTo(quad[i].y, 6);
      });
    });

    it(`round-trips points through the inverse for a ${name} quad`, () => {
      const m = homographyFromQuad(quad);
      const inv = invert(m);
      for (const [u, v] of [
        [0.1, 0.2],
        [0.5, 0.5],
        [0.93, 0.04],
        [0.33, 1],
      ]) {
        const back = unproject(inv, project(m, u, v));
        expect(back.u).toBeCloseTo(u, 8);
        expect(back.v).toBeCloseTo(v, 8);
      }
    });
  }

  it('is linear for a rectangle', () => {
    const m = homographyFromQuad(rect);
    const mid = project(m, 0.5, 0.5);
    expect(mid.x).toBeCloseTo(600, 6);
    expect(mid.y).toBeCloseTo(260, 6);
  });

  it('keeps straight lines straight under perspective', () => {
    const m = homographyFromQuad(perspective);
    const a = project(m, 0, 0);
    const b = project(m, 0.37, 0);
    const c = project(m, 1, 0);
    const cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    expect(Math.abs(cross)).toBeLessThan(1e-6);
  });

  it('reports a constant scale for a rectangle', () => {
    const m = homographyFromQuad(rect);
    const expected = 1000 / KEYBOARD_WIDTH_M;
    expect(pixelsPerMetreAt(m, 0.1)).toBeCloseTo(expected, 3);
    expect(pixelsPerMetreAt(m, 0.9)).toBeCloseTo(expected, 3);
  });

  it('reports a larger scale at the nearer end under perspective', () => {
    // Narrower at the right: the right end is farther away.
    const m = homographyFromQuad([
      { x: 100, y: 300 },
      { x: 1000, y: 260 },
      { x: 1000, y: 320 },
      { x: 100, y: 420 },
    ]);
    expect(pixelsPerMetreAt(m, 0.05)).toBeGreaterThan(pixelsPerMetreAt(m, 0.95));
  });

  it('rejects degenerate quads', () => {
    const line: Quad = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 2, y: 0 },
      { x: 3, y: 0 },
    ];
    expect(() => homographyFromQuad(line)).toThrow();
    expect(isValidQuad(line)).toBe(false);
  });

  it('accepts convex quads and rejects bow-ties', () => {
    expect(isValidQuad(rect)).toBe(true);
    expect(isValidQuad(perspective)).toBe(true);
    expect(isValidQuad([rect[0], rect[2], rect[1], rect[3]])).toBe(false);
  });
});
