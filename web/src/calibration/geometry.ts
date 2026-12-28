/**
 * Calibration geometry with no DOM in it: proposing a quad from two clicks,
 * constraining drags, and the wireframe's key outlines. Everything is in
 * video pixels unless it says (u, v).
 */

import {
  homographyFromQuad,
  isValidQuad,
  project,
  type Pt,
  type Quad,
} from '../keyboard/homography';
import { KEYBOARD_WIDTH_M, KEYS, WHITE_KEY_LENGTH_M } from '../keyboard/layout';

/** Depth of the key area as a fraction of its width, for a camera looking straight down. */
export const KEY_AREA_ASPECT = WHITE_KEY_LENGTH_M / KEYBOARD_WIDTH_M;

/** Two clicks closer together than this (video pixels) do not make a keyboard. */
export const MIN_FRONT_EDGE_PX = 16;

/** How much of the ideal depth a proposal keeps when it has to shrink to fit the picture. */
const MIN_DEPTH_FRACTION = 0.5;

export function clampToVideo(p: Pt, videoWidth: number, videoHeight: number): Pt {
  return {
    x: Math.min(Math.max(p.x, 0), videoWidth),
    y: Math.min(Math.max(p.y, 0), videoHeight),
  };
}

function isInside(p: Pt, videoWidth: number, videoHeight: number): boolean {
  return p.x >= 0 && p.x <= videoWidth && p.y >= 0 && p.y <= videoHeight;
}

/** `v` scaled to length 1, or null when it is too short to have a direction. */
export function unitVector(v: Pt): Pt | null {
  const length = Math.hypot(v.x, v.y);
  if (!Number.isFinite(length) || length < 1e-9) return null;
  return { x: v.x / length, y: v.y / length };
}

export function cloneQuad(quad: Quad): Quad {
  return [{ ...quad[0] }, { ...quad[1] }, { ...quad[2] }, { ...quad[3] }];
}

export function sameQuad(a: Quad, b: Quad): boolean {
  return a === b || a.every((p, i) => p.x === b[i].x && p.y === b[i].y);
}

/**
 * Largest t in 0..1 for which `p + t * v` is still inside the picture, given
 * that `p` itself is inside.
 */
export function reachInside(p: Pt, v: Pt, videoWidth: number, videoHeight: number): number {
  let t = 1;
  if (v.x > 0) t = Math.min(t, (videoWidth - p.x) / v.x);
  if (v.x < 0) t = Math.min(t, p.x / -v.x);
  if (v.y > 0) t = Math.min(t, (videoHeight - p.y) / v.y);
  if (v.y < 0) t = Math.min(t, p.y / -v.y);
  return Math.max(t, 0);
}

/**
 * A first guess at the key area from its two FRONT corners (the ends of the
 * edge nearest the player), in the order the user clicked them: lowest key
 * first, highest key second.
 *
 * The back edge is placed perpendicular to the front edge at the real aspect
 * ratio of a keyboard, on the side where the fallboard is in an unmirrored
 * picture. With the lowest key on the left of the image that is up-screen.
 * With the clicks the other way round (camera on the far side of the piano)
 * it is down-screen, which is where the fallboard then is; the up-screen
 * choice would be a mirror image of the keyboard, and since dragging corners
 * can never turn a quad inside out, it could not be corrected by hand.
 *
 * Near the border of the picture the proposal first gets shallower, then
 * slides inwards, so that every corner stays inside the video.
 *
 * Returns null when the clicks are too close together to define an edge.
 */
export function proposeQuad(
  frontLeft: Pt,
  frontRight: Pt,
  videoWidth: number,
  videoHeight: number,
): Quad | null {
  const left = clampToVideo(frontLeft, videoWidth, videoHeight);
  const right = clampToVideo(frontRight, videoWidth, videoHeight);
  const dx = right.x - left.x;
  const dy = right.y - left.y;
  const length = Math.hypot(dx, dy);
  if (!Number.isFinite(length) || length < MIN_FRONT_EDGE_PX) return null;

  // Front edge direction turned a quarter turn anticlockwise as seen on screen
  // (y points down): for a left-to-right edge this is straight up.
  const depth = length * KEY_AREA_ASPECT;
  const toBack = { x: (dy / length) * depth, y: (-dx / length) * depth };

  const fits = Math.min(
    reachInside(left, toBack, videoWidth, videoHeight),
    reachInside(right, toBack, videoWidth, videoHeight),
  );
  const scale = Math.max(fits, MIN_DEPTH_FRACTION);
  const back = { x: toBack.x * scale, y: toBack.y * scale };
  const quad: Quad = [
    { x: left.x + back.x, y: left.y + back.y },
    { x: right.x + back.x, y: right.y + back.y },
    right,
    left,
  ];
  const slid = fits >= scale ? quad : translateQuad(quad, 0, 0, videoWidth, videoHeight);
  // Rounding can leave a corner a hair outside; pin it to the border.
  const fitted = slid.map((p) => clampToVideo(p, videoWidth, videoHeight)) as Quad;
  return isValidQuad(fitted) ? fitted : null;
}

/**
 * Move one corner to `target`, kept inside the video. Returns the new quad,
 * or `quad` itself (same reference) when the move is refused because the
 * result would not be a usable quad, or when nothing would change.
 */
export function dragCorner(
  quad: Quad,
  index: number,
  target: Pt,
  videoWidth: number,
  videoHeight: number,
): Quad {
  if (!Number.isInteger(index) || index < 0 || index > 3) return quad;
  if (!Number.isFinite(target.x) || !Number.isFinite(target.y)) return quad;
  const moved = clampToVideo(target, videoWidth, videoHeight);
  if (moved.x === quad[index].x && moved.y === quad[index].y) return quad;
  const next = cloneQuad(quad);
  next[index] = moved;
  return isValidQuad(next) ? next : quad;
}

/**
 * Move the whole quad by (dx, dy) without changing its shape. The move is
 * shortened as needed to keep every corner inside the video; a quad that is
 * partly outside is brought back in. Returns `quad` itself when nothing
 * would change.
 */
export function translateQuad(
  quad: Quad,
  dx: number,
  dy: number,
  videoWidth: number,
  videoHeight: number,
): Quad {
  if (!Number.isFinite(dx) || !Number.isFinite(dy)) return quad;
  const xs = quad.map((p) => p.x);
  const ys = quad.map((p) => p.y);
  // When the quad is larger than the picture the lower bound wins.
  const moveX = Math.max(Math.min(dx, videoWidth - Math.max(...xs)), -Math.min(...xs));
  const moveY = Math.max(Math.min(dy, videoHeight - Math.max(...ys)), -Math.min(...ys));
  if (moveX === 0 && moveY === 0) return quad;
  return quad.map((p) => ({ x: p.x + moveX, y: p.y + moveY })) as Quad;
}

/**
 * Put the back edge on the other side of the front edge (mirror the two back
 * corners in the front edge's line). For a mirrored picture, or a quad that
 * ended up back to front. Returns `quad` itself when the result would not be
 * a usable quad inside the video.
 */
export function flipQuad(quad: Quad, videoWidth: number, videoHeight: number): Quad {
  const [backLeft, backRight, frontRight, frontLeft] = quad;
  const along = unitVector({ x: frontRight.x - frontLeft.x, y: frontRight.y - frontLeft.y });
  if (!along) return quad;
  const mirror = (p: Pt): Pt => {
    const rx = p.x - frontLeft.x;
    const ry = p.y - frontLeft.y;
    const t = rx * along.x + ry * along.y;
    return { x: frontLeft.x + 2 * t * along.x - rx, y: frontLeft.y + 2 * t * along.y - ry };
  };
  const next: Quad = [mirror(backLeft), mirror(backRight), { ...frontRight }, { ...frontLeft }];
  const inside = next.every((p) => isInside(p, videoWidth, videoHeight));
  return inside && isValidQuad(next) ? next : quad;
}

/** A point in keyboard coordinates. */
export type UV = readonly [u: number, v: number];

/**
 * The outline of each key as it is seen from above, in keyboard coordinates,
 * index 0 = A0. A black key is its rectangle. A white key is its rectangle
 * with a notch cut out of each back corner that a black key covers, so the
 * wireframe shows no line running under the black keys.
 */
export const KEY_OUTLINES_UV: readonly (readonly UV[])[] = KEYS.map((key, index) => {
  if (key.isBlack) {
    return [
      [key.u0, key.v0],
      [key.u1, key.v0],
      [key.u1, key.v1],
      [key.u0, key.v1],
    ];
  }
  const before = KEYS[index - 1];
  const after = KEYS[index + 1];
  const outline: UV[] = [];
  outline.push([before?.isBlack ? before.u1 : key.u0, key.v0]);
  if (after?.isBlack) {
    outline.push([after.u0, key.v0], [after.u0, after.v1], [key.u1, after.v1]);
  } else {
    outline.push([key.u1, key.v0]);
  }
  outline.push([key.u1, key.v1], [key.u0, key.v1]);
  if (before?.isBlack) {
    outline.push([key.u0, before.v1], [before.u1, before.v1]);
  }
  return outline;
});

/**
 * The 88 key outlines in video pixels for a quad, index 0 = A0. Straight
 * lines stay straight under a homography, so projecting the vertices is exact.
 * Throws when the quad is degenerate.
 */
export function projectKeyOutlines(quad: Quad): Pt[][] {
  const m = homographyFromQuad(quad);
  return KEY_OUTLINES_UV.map((outline) => outline.map(([u, v]) => project(m, u, v)));
}

function fmt(n: number): string {
  // Hundredths of a video pixel are far below what can be seen.
  return String(Math.round(n * 100) / 100);
}

/** Value for an SVG `points` attribute. */
export function pointsAttr(points: readonly Pt[]): string {
  return points.map((p) => `${fmt(p.x)},${fmt(p.y)}`).join(' ');
}

/** Value for an SVG path `d` attribute drawing every polygon closed. */
export function pathAttr(polygons: readonly (readonly Pt[])[]): string {
  return polygons
    .map((points) => `M${points.map((p) => `${fmt(p.x)},${fmt(p.y)}`).join('L')}Z`)
    .join('');
}
