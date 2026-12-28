/**
 * Projective mapping between keyboard coordinates (u, v) in the unit square
 * and video pixels.
 *
 * FROZEN CONTRACT.
 *
 * Video pixel space: origin top-left of the video frame at its intrinsic
 * resolution, x right, y down.
 */

import { KEYBOARD_WIDTH_M } from './layout';

export interface Pt {
  x: number;
  y: number;
}

/**
 * The key area's corners in video pixels, in this order:
 *   [0] back-left   (u=0, v=0)
 *   [1] back-right  (u=1, v=0)
 *   [2] front-right (u=1, v=1)
 *   [3] front-left  (u=0, v=1)
 */
export type Quad = [Pt, Pt, Pt, Pt];

/** Row-major 3x3 matrix. */
export type Mat3 = [number, number, number, number, number, number, number, number, number];

/** Everything the page needs to place keys and bars over the video. */
export interface Calibration {
  quad: Quad;
  /**
   * Unit vector in video pixel space along which bars rise. Default is
   * straight up the screen: { x: 0, y: -1 }.
   */
  up: Pt;
  /** Intrinsic video size the quad was marked on. */
  videoWidth: number;
  videoHeight: number;
}

export const DEFAULT_UP: Pt = Object.freeze({ x: 0, y: -1 });

/**
 * Homography taking the unit square to `quad`. Throws when the quad is
 * degenerate (three corners in a line, or zero area).
 */
export function homographyFromQuad(quad: Quad): Mat3 {
  const [p0, p1, p2, p3] = quad;
  const dx1 = p1.x - p2.x;
  const dx2 = p3.x - p2.x;
  const dy1 = p1.y - p2.y;
  const dy2 = p3.y - p2.y;
  const sx = p0.x - p1.x + p2.x - p3.x;
  const sy = p0.y - p1.y + p2.y - p3.y;
  const den = dx1 * dy2 - dx2 * dy1;
  if (!Number.isFinite(den) || Math.abs(den) < 1e-9) {
    throw new Error('degenerate quad');
  }
  const g = (sx * dy2 - dx2 * sy) / den;
  const h = (dx1 * sy - sx * dy1) / den;
  return [
    p1.x - p0.x + g * p1.x,
    p3.x - p0.x + h * p3.x,
    p0.x,
    p1.y - p0.y + g * p1.y,
    p3.y - p0.y + h * p3.y,
    p0.y,
    g,
    h,
    1,
  ];
}

/** Keyboard (u, v) -> video pixels. */
export function project(m: Mat3, u: number, v: number): Pt {
  const w = m[6] * u + m[7] * v + m[8];
  return {
    x: (m[0] * u + m[1] * v + m[2]) / w,
    y: (m[3] * u + m[4] * v + m[5]) / w,
  };
}

/** Matrix inverse. Throws when singular. */
export function invert(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
    throw new Error('singular matrix');
  }
  return [
    A / det,
    -(b * i - c * h) / det,
    (b * f - c * e) / det,
    B / det,
    (a * i - c * g) / det,
    -(a * f - c * d) / det,
    C / det,
    -(a * h - b * g) / det,
    (a * e - b * d) / det,
  ];
}

/** Video pixels -> keyboard (u, v), given the INVERSE homography. */
export function unproject(inverse: Mat3, p: Pt): { u: number; v: number } {
  const q = project(inverse, p.x, p.y);
  return { u: q.x, v: q.y };
}

/**
 * Video pixels per real-world metre along the keyboard's back edge at `u`.
 * Lets speeds and heights given in metres be drawn consistently for near and
 * far keys.
 */
export function pixelsPerMetreAt(m: Mat3, u: number): number {
  const du = 1e-3;
  const a = project(m, u - du / 2, 0);
  const b = project(m, u + du / 2, 0);
  return Math.hypot(b.x - a.x, b.y - a.y) / (du * KEYBOARD_WIDTH_M);
}

/** True when the quad is usable: finite, non-degenerate and convex. */
export function isValidQuad(quad: Quad): boolean {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i];
    const b = quad[(i + 1) % 4];
    const c = quad[(i + 2) % 4];
    if (![a.x, a.y].every(Number.isFinite)) return false;
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(cross) < 1e-6) return false;
    const s = Math.sign(cross);
    if (sign === 0) sign = s;
    else if (s !== sign) return false;
  }
  return true;
}
