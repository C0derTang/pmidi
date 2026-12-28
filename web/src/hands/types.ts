/**
 * What the hand tracker reports. FROZEN CONTRACT between the tracker, the
 * fusion logic and main.ts.
 */

import type { Pt } from '../keyboard/homography';

export type Handedness = 'Left' | 'Right' | 'Unknown';

/** Indices into `HandObservation.landmarks`: thumb, index, middle, ring, little. */
export const FINGERTIPS = [4, 8, 12, 16, 20] as const;
export const WRIST = 0;
export const LANDMARKS_PER_HAND = 21;

export interface HandObservation {
  /**
   * The 21 hand landmarks in video pixels (origin top-left, y down), in
   * MediaPipe order: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring,
   * 17-20 little finger; the last of each group is the fingertip.
   */
  landmarks: Pt[];
  handedness: Handedness;
  /** Fraction of fingertips visible inside the model crop, 0..1. */
  score: number;
}

export interface HandFrame {
  /**
   * `performance.now()` time, in ms, of the video frame these hands were
   * found in: as near as can be told, when that frame was shown. This is the
   * clock note events are on once `config.barOffsetMs` has been added.
   */
  timeMs: number;
  /** Every hand found in the frame; empty when none was. */
  hands: HandObservation[];
}
