import { describe, expect, it } from 'vitest';
import {
  KEY_AREA_ASPECT,
  KEY_OUTLINES_UV,
  clampToVideo,
  dragCorner,
  flipQuad,
  pathAttr,
  pointsAttr,
  projectKeyOutlines,
  proposeQuad,
  sameQuad,
  translateQuad,
  unitVector,
} from '../src/calibration/geometry';
import { isValidQuad, type Pt, type Quad } from '../src/keyboard/homography';
import {
  BLACK_KEY_LENGTH_V,
  KEYBOARD_WIDTH_M,
  KEYS,
  WHITE_KEY_LENGTH_M,
} from '../src/keyboard/layout';

const W = 1280;
const H = 720;

const flat: Quad = [
  { x: 100, y: 400 },
  { x: 1100, y: 400 },
  { x: 1100, y: 520 },
  { x: 100, y: 520 },
];

const perspective: Quad = [
  { x: 330, y: 250 },
  { x: 1010, y: 200 },
  { x: 1150, y: 262 },
  { x: 170, y: 640 },
];

function dist(a: Pt, b: Pt): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Twice the signed area; positive when the corners run clockwise on screen. */
function signedArea(quad: Quad): number {
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i];
    const b = quad[(i + 1) % 4];
    sum += a.x * b.y - b.x * a.y;
  }
  return sum;
}

function insidePicture(quad: Quad): boolean {
  return quad.every((p) => p.x >= 0 && p.x <= W && p.y >= 0 && p.y <= H);
}

describe('proposeQuad', () => {
  it('puts the clicks on the front corners and the back edge up-screen', () => {
    const quad = proposeQuad({ x: 100, y: 500 }, { x: 1100, y: 500 }, W, H);
    expect(quad).not.toBeNull();
    const [backLeft, backRight, frontRight, frontLeft] = quad!;
    expect(frontLeft).toEqual({ x: 100, y: 500 });
    expect(frontRight).toEqual({ x: 1100, y: 500 });
    const depth = 1000 * (WHITE_KEY_LENGTH_M / KEYBOARD_WIDTH_M);
    expect(backLeft.x).toBeCloseTo(100, 9);
    expect(backLeft.y).toBeCloseTo(500 - depth, 9);
    expect(backRight.x).toBeCloseTo(1100, 9);
    expect(backRight.y).toBeCloseTo(500 - depth, 9);
    expect(isValidQuad(quad!)).toBe(true);
  });

  it('keeps the real aspect ratio and a right angle on a slanted edge', () => {
    const left = { x: 200, y: 600 };
    const right = { x: 1000, y: 450 };
    const quad = proposeQuad(left, right, W, H)!;
    const front = dist(quad[3], quad[2]);
    expect(dist(quad[0], quad[1])).toBeCloseTo(front, 9);
    expect(dist(quad[0], quad[3])).toBeCloseTo(front * KEY_AREA_ASPECT, 9);
    expect(dist(quad[1], quad[2])).toBeCloseTo(front * KEY_AREA_ASPECT, 9);
    const along = { x: right.x - left.x, y: right.y - left.y };
    const side = { x: quad[0].x - quad[3].x, y: quad[0].y - quad[3].y };
    expect(along.x * side.x + along.y * side.y).toBeCloseTo(0, 6);
    // Up-screen of the front edge.
    expect(quad[0].y).toBeLessThan(quad[3].y);
    expect(quad[1].y).toBeLessThan(quad[2].y);
  });

  it('respects click order: right-to-left clicks give the unmirrored quad, back edge below', () => {
    const quad = proposeQuad({ x: 1100, y: 300 }, { x: 100, y: 300 }, W, H)!;
    expect(quad[3]).toEqual({ x: 1100, y: 300 });
    expect(quad[2]).toEqual({ x: 100, y: 300 });
    expect(quad[0].y).toBeGreaterThan(300);
    expect(quad[1].y).toBeGreaterThan(300);
    // Same winding as the ordinary case: a keyboard turned round, not mirrored.
    const ordinary = proposeQuad({ x: 100, y: 500 }, { x: 1100, y: 500 }, W, H)!;
    expect(Math.sign(signedArea(quad))).toBe(Math.sign(signedArea(ordinary)));
  });

  it('handles a keyboard running up the picture', () => {
    const quad = proposeQuad({ x: 640, y: 700 }, { x: 640, y: 100 }, W, H)!;
    expect(isValidQuad(quad)).toBe(true);
    // Lowest key at the bottom, highest at the top: the fallboard is on the left.
    expect(quad[0].x).toBeLessThan(640);
    expect(quad[0].y).toBeCloseTo(700, 9);
    expect(quad[1].y).toBeCloseTo(100, 9);
  });

  it('gets shallower rather than leave the picture', () => {
    // Ideal depth is 1000 * 0.1227 = 122.7, but only 80 pixels are available.
    const quad = proposeQuad({ x: 100, y: 80 }, { x: 1100, y: 80 }, W, H)!;
    expect(quad[3]).toEqual({ x: 100, y: 80 });
    expect(quad[0].y).toBeCloseTo(0, 9);
    expect(quad[1].y).toBeCloseTo(0, 9);
    expect(isValidQuad(quad)).toBe(true);
  });

  it('slides inwards when there is almost no room behind the front edge', () => {
    const quad = proposeQuad({ x: 100, y: 5 }, { x: 1100, y: 5 }, W, H)!;
    expect(isValidQuad(quad)).toBe(true);
    expect(insidePicture(quad)).toBe(true);
    // Still the right way up, with at least half the ideal depth.
    expect(quad[0].y).toBeCloseTo(0, 9);
    expect(quad[3].y - quad[0].y).toBeGreaterThan(60);
    expect(quad[3].x).toBe(100);
    expect(quad[2].x).toBe(1100);
  });

  it('clamps clicks outside the picture', () => {
    const quad = proposeQuad({ x: -50, y: 500 }, { x: 5000, y: 500 }, W, H)!;
    expect(quad[3]).toEqual({ x: 0, y: 500 });
    expect(quad[2]).toEqual({ x: W, y: 500 });
    expect(insidePicture(quad)).toBe(true);
  });

  it('refuses clicks that are too close together or not finite', () => {
    expect(proposeQuad({ x: 300, y: 300 }, { x: 300, y: 300 }, W, H)).toBeNull();
    expect(proposeQuad({ x: 300, y: 300 }, { x: 310, y: 305 }, W, H)).toBeNull();
    expect(proposeQuad({ x: Number.NaN, y: 300 }, { x: 900, y: 300 }, W, H)).toBeNull();
  });

  it('always answers with a valid quad inside the picture, or null', () => {
    let seed = 12345;
    const random = (): number => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };
    for (let i = 0; i < 500; i++) {
      const a = { x: random() * W, y: random() * H };
      const b = { x: random() * W, y: random() * H };
      const quad = proposeQuad(a, b, W, H);
      if (quad === null) {
        expect(dist(a, b)).toBeLessThan(16);
        continue;
      }
      expect(isValidQuad(quad)).toBe(true);
      expect(insidePicture(quad)).toBe(true);
      expect(signedArea(quad)).toBeGreaterThan(0);
    }
  });
});

describe('dragCorner', () => {
  it('moves only the dragged corner and leaves the input alone', () => {
    const before = JSON.stringify(flat);
    const next = dragCorner(flat, 0, { x: 150, y: 380 }, W, H);
    expect(next).not.toBe(flat);
    expect(next[0]).toEqual({ x: 150, y: 380 });
    expect(next.slice(1)).toEqual(flat.slice(1));
    expect(JSON.stringify(flat)).toBe(before);
  });

  it('keeps the corner inside the video', () => {
    expect(dragCorner(flat, 0, { x: -40, y: -90 }, W, H)[0]).toEqual({ x: 0, y: 0 });
    expect(dragCorner(flat, 2, { x: 9999, y: 9999 }, W, H)[2]).toEqual({ x: W, y: H });
  });

  it('refuses a move that turns the quad inside out', () => {
    // Back-left dragged below the front edge.
    expect(dragCorner(flat, 0, { x: 600, y: 700 }, W, H)).toBe(flat);
    // Back-left dragged past back-right and beyond: a bow-tie.
    expect(dragCorner(flat, 0, { x: 1250, y: 600 }, W, H)).toBe(flat);
  });

  it('refuses a move that makes the quad concave or flat', () => {
    // Into the middle of the quad, past the diagonal.
    expect(dragCorner(flat, 0, { x: 900, y: 500 }, W, H)).toBe(flat);
    // Exactly onto the line through its neighbours' far corner: three in a row.
    expect(dragCorner(flat, 0, { x: 600, y: 460 }, W, H)).toBe(flat);
  });

  it('refuses nonsense', () => {
    expect(dragCorner(flat, 0, { x: Number.NaN, y: 10 }, W, H)).toBe(flat);
    expect(dragCorner(flat, 7, { x: 10, y: 10 }, W, H)).toBe(flat);
    expect(dragCorner(flat, 0, { ...flat[0] }, W, H)).toBe(flat);
  });

  it('never returns an invalid quad', () => {
    let quad = perspective;
    let seed = 99;
    const random = (): number => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };
    for (let i = 0; i < 2000; i++) {
      const target = { x: random() * 1600 - 160, y: random() * 900 - 90 };
      quad = dragCorner(quad, Math.floor(random() * 4), target, W, H);
      expect(isValidQuad(quad)).toBe(true);
      expect(insidePicture(quad)).toBe(true);
    }
  });
});

describe('translateQuad', () => {
  it('moves every corner by the same amount', () => {
    const next = translateQuad(perspective, 25, -40, W, H);
    next.forEach((p, i) => {
      expect(p.x).toBeCloseTo(perspective[i].x + 25, 9);
      expect(p.y).toBeCloseTo(perspective[i].y - 40, 9);
    });
  });

  it('stops at the border without changing the shape', () => {
    const next = translateQuad(flat, 5000, 5000, W, H);
    // Room to the right: 1280 - 1100 = 180. Room below: 720 - 520 = 200.
    next.forEach((p, i) => {
      expect(p.x).toBe(flat[i].x + 180);
      expect(p.y).toBe(flat[i].y + 200);
    });
    const back = translateQuad(flat, -5000, -5000, W, H);
    back.forEach((p, i) => {
      expect(p.x).toBe(flat[i].x - 100);
      expect(p.y).toBe(flat[i].y - 400);
    });
  });

  it('returns the same quad when nothing moves', () => {
    expect(translateQuad(flat, 0, 0, W, H)).toBe(flat);
    const atEdge = translateQuad(flat, 5000, 0, W, H);
    expect(translateQuad(atEdge, 10, 0, W, H)).toBe(atEdge);
    expect(translateQuad(flat, Number.NaN, 0, W, H)).toBe(flat);
  });
});

describe('flipQuad', () => {
  it('mirrors the back edge in the front edge and can be undone', () => {
    const flipped = flipQuad(flat, W, H);
    expect(flipped[2]).toEqual(flat[2]);
    expect(flipped[3]).toEqual(flat[3]);
    expect(flipped[0].x).toBeCloseTo(100, 9);
    expect(flipped[0].y).toBeCloseTo(640, 9);
    expect(flipped[1].y).toBeCloseTo(640, 9);
    expect(Math.sign(signedArea(flipped))).toBe(-Math.sign(signedArea(flat)));
    const again = flipQuad(flipped, W, H);
    again.forEach((p, i) => {
      expect(p.x).toBeCloseTo(flat[i].x, 9);
      expect(p.y).toBeCloseTo(flat[i].y, 9);
    });
  });

  it('refuses when the mirrored edge would leave the picture', () => {
    const low = translateQuad(flat, 0, 180, W, H);
    expect(flipQuad(low, W, H)).toBe(low);
  });
});

describe('small helpers', () => {
  it('clampToVideo', () => {
    expect(clampToVideo({ x: -1, y: 800 }, W, H)).toEqual({ x: 0, y: H });
    expect(clampToVideo({ x: 12.5, y: 7 }, W, H)).toEqual({ x: 12.5, y: 7 });
  });

  it('unitVector', () => {
    expect(unitVector({ x: 3, y: -4 })).toEqual({ x: 0.6, y: -0.8 });
    expect(unitVector({ x: 0, y: 0 })).toBeNull();
    expect(unitVector({ x: Number.NaN, y: 1 })).toBeNull();
  });

  it('sameQuad compares coordinates', () => {
    expect(sameQuad(flat, flat)).toBe(true);
    expect(sameQuad(flat, flat.map((p) => ({ ...p })) as Quad)).toBe(true);
    expect(sameQuad(flat, perspective)).toBe(false);
  });

  it('formats points and paths', () => {
    const pts = [
      { x: 1, y: 2 },
      { x: 3.14159, y: -4.005 },
      { x: 5, y: 6 },
    ];
    expect(pointsAttr(pts)).toBe('1,2 3.14,-4 5,6');
    expect(pathAttr([pts, pts])).toBe('M1,2L3.14,-4L5,6ZM1,2L3.14,-4L5,6Z');
  });
});

describe('wireframe geometry', () => {
  const BLACK_OFFSETS = [1, 4, 6, 9, 11]; // from A: A#, C#, D#, F#, G#

  it('has one outline per key with black keys in groups of two and three', () => {
    expect(KEY_OUTLINES_UV).toHaveLength(88);
    const blackIndices = KEYS.flatMap((key, i) => (key.isBlack ? [i] : []));
    expect(blackIndices).toHaveLength(36);
    // A0, A#0, B0, C1, C#1, D1, D#1, E1, F1, F#1, G1, G#1, A1, A#1, ...
    expect(blackIndices.slice(0, 6)).toEqual([1, 4, 6, 9, 11, 13]);
    expect(blackIndices.every((i) => BLACK_OFFSETS.includes(i % 12))).toBe(true);
  });

  it('draws black keys as rectangles that stop short of the front', () => {
    KEYS.forEach((key, i) => {
      if (!key.isBlack) return;
      expect(KEY_OUTLINES_UV[i]).toEqual([
        [key.u0, 0],
        [key.u1, 0],
        [key.u1, BLACK_KEY_LENGTH_V],
        [key.u0, BLACK_KEY_LENGTH_V],
      ]);
    });
  });

  it('notches white keys where a black key covers them', () => {
    // A0: black key on its right only.
    expect(KEY_OUTLINES_UV[0]).toHaveLength(6);
    // B0 (left only), C1 (right only), D1 (both), E1 (left only).
    expect(KEY_OUTLINES_UV[2]).toHaveLength(6);
    expect(KEY_OUTLINES_UV[3]).toHaveLength(6);
    expect(KEY_OUTLINES_UV[5]).toHaveLength(8);
    expect(KEY_OUTLINES_UV[7]).toHaveLength(6);
    // C8: no black neighbour, a plain rectangle.
    expect(KEY_OUTLINES_UV[87]).toEqual([
      [KEYS[87].u0, 0],
      [KEYS[87].u1, 0],
      [KEYS[87].u1, 1],
      [KEYS[87].u0, 1],
    ]);
    // D1's back edge runs between its two black neighbours.
    const d1 = KEY_OUTLINES_UV[5];
    expect(d1[0]).toEqual([KEYS[4].u1, 0]);
    expect(d1[1]).toEqual([KEYS[6].u0, 0]);
  });

  it('every outline stays within its key and reaches the front edge only if white', () => {
    KEYS.forEach((key, i) => {
      const us = KEY_OUTLINES_UV[i].map(([u]) => u);
      const vs = KEY_OUTLINES_UV[i].map(([, v]) => v);
      expect(Math.min(...us)).toBeGreaterThanOrEqual(key.u0 - 1e-12);
      expect(Math.max(...us)).toBeLessThanOrEqual(key.u1 + 1e-12);
      expect(Math.min(...vs)).toBe(0);
      expect(Math.max(...vs)).toBe(key.isBlack ? BLACK_KEY_LENGTH_V : 1);
    });
  });

  it('the outlines tile the keyboard: their areas add up to the whole', () => {
    const area = (outline: readonly (readonly [number, number])[]): number => {
      let sum = 0;
      outline.forEach(([u, v], i) => {
        const [u2, v2] = outline[(i + 1) % outline.length];
        sum += u * v2 - u2 * v;
      });
      return Math.abs(sum) / 2;
    };
    const total = KEY_OUTLINES_UV.reduce((sum, outline) => sum + area(outline), 0);
    expect(total).toBeCloseTo(1, 9);
  });

  it('projects a flat quad linearly', () => {
    const outlines = projectKeyOutlines(flat);
    expect(outlines).toHaveLength(88);
    // A0's front-left corner is the quad's front-left corner.
    const a0 = outlines[0];
    expect(a0[a0.length - 1].x).toBeCloseTo(100, 6);
    expect(a0[a0.length - 1].y).toBeCloseTo(520, 6);
    expect(a0[0].x).toBeCloseTo(100, 6);
    expect(a0[0].y).toBeCloseTo(400, 6);
    // C8's right side is the quad's right side.
    const c8 = outlines[87];
    expect(c8[1].x).toBeCloseTo(1100, 6);
    expect(c8[1].y).toBeCloseTo(400, 6);
    expect(c8[2].x).toBeCloseTo(1100, 6);
    expect(c8[2].y).toBeCloseTo(520, 6);
    // A#0 ends 63% of the way down.
    const aSharp = outlines[1];
    expect(aSharp[2].y).toBeCloseTo(400 + 120 * BLACK_KEY_LENGTH_V, 6);
    expect(aSharp[0].x).toBeCloseTo(100 + 1000 * KEYS[1].u0, 6);
  });

  it('keeps every vertex inside a perspective quad', () => {
    // Inside a convex quad means on the same side of all four edges.
    const side = (a: Pt, b: Pt, p: Pt): number =>
      (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    const orientation = Math.sign(signedArea(perspective));
    for (const outline of projectKeyOutlines(perspective)) {
      for (const p of outline) {
        for (let i = 0; i < 4; i++) {
          const s = side(perspective[i], perspective[(i + 1) % 4], p);
          expect(s * orientation).toBeGreaterThan(-1e-6);
        }
      }
    }
  });

  it('throws on a degenerate quad', () => {
    const line: Quad = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 2, y: 0 },
      { x: 3, y: 0 },
    ];
    expect(() => projectKeyOutlines(line)).toThrow();
  });
});
