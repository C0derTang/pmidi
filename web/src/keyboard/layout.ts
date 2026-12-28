/**
 * Geometry of an 88-key piano keyboard in normalised keyboard coordinates.
 *
 * FROZEN CONTRACT.
 *
 * Keyboard coordinates (u, v):
 *   u: 0 at the left edge of A0, 1 at the right edge of C8.
 *   v: 0 at the BACK edge of the keys (where they meet the fallboard),
 *      1 at the FRONT edge (the player's side).
 *
 * Bars rise from the back edge (v = 0).
 */

import { MAX_MIDI, MIN_MIDI } from '../protocol';

/** Real-world size of the key area, used to convert metres to pixels. */
export const KEYBOARD_WIDTH_M = 1.2225; // 52 white keys x 23.5 mm
export const WHITE_KEY_LENGTH_M = 0.15;

export const NUM_KEYS = MAX_MIDI - MIN_MIDI + 1; // 88
export const NUM_WHITE_KEYS = 52;

/** Black key width as a fraction of a white key's width. */
export const BLACK_KEY_WIDTH_RATIO = 0.6;
/** How far a black key extends from the back edge, as a fraction of v. */
export const BLACK_KEY_LENGTH_V = 0.63;

export interface KeyGeom {
  midi: number;
  isBlack: boolean;
  /** Left and right edges in u. */
  u0: number;
  u1: number;
  /** Extent in v: white keys span 0..1, black keys 0..BLACK_KEY_LENGTH_V. */
  v0: number;
  v1: number;
}

const BLACK_PITCH_CLASSES = new Set([1, 3, 6, 8, 10]);

export function isBlackKey(midi: number): boolean {
  return BLACK_PITCH_CLASSES.has(midi % 12);
}

function build(): KeyGeom[] {
  const keys: KeyGeom[] = [];
  const whiteWidth = 1 / NUM_WHITE_KEYS;
  const blackWidth = whiteWidth * BLACK_KEY_WIDTH_RATIO;
  let whiteIndex = 0;
  for (let midi = MIN_MIDI; midi <= MAX_MIDI; midi++) {
    if (isBlackKey(midi)) {
      // Centred on the boundary between the white key just placed and the next.
      const centre = whiteIndex * whiteWidth;
      keys.push({
        midi,
        isBlack: true,
        u0: centre - blackWidth / 2,
        u1: centre + blackWidth / 2,
        v0: 0,
        v1: BLACK_KEY_LENGTH_V,
      });
    } else {
      keys.push({
        midi,
        isBlack: false,
        u0: whiteIndex * whiteWidth,
        u1: (whiteIndex + 1) * whiteWidth,
        v0: 0,
        v1: 1,
      });
      whiteIndex++;
    }
  }
  return keys;
}

/** All 88 keys, index 0 = A0 (MIDI 21). Treat as read-only. */
export const KEYS: readonly KeyGeom[] = Object.freeze(build());

/** Geometry for one MIDI note, or undefined when outside A0..C8. */
export function keyFor(midi: number): KeyGeom | undefined {
  return KEYS[midi - MIN_MIDI];
}
