/**
 * The life of note bars and where they sit in the picture, with no drawing.
 *
 * Pure: no three.js, no DOM, no clock. Time only ever enters as the `nowMs`
 * and `timeMs` arguments, so tests can drive it deterministically.
 *
 * A bar is two times: when its note started and when it ended (infinity
 * while held). With t in seconds and s = riseSpeedMps, measured in metres
 * above the key's back edge:
 *
 *   held      bottom = 0             top = s * (now - on)
 *   released  bottom = s * (now - off)   top = bottom + s * (off - on)
 *
 * A bar exists from its on time (it is "pending" before that) until its
 * bottom has climbed past `fadeHeightM`.
 *
 * `notePlayback.ts` commits the intervals each output actually draws.
 * The model also supports retrospective queries (retention and retracts)
 * for diagnostics. Screen and recording each advance their own model.
 *
 * Geometry is worked out once per calibration, per key, in a "bar frame":
 * origin at the middle of the key's back edge, x along the screen direction
 * perpendicular to `up`, y along `up`, both in video pixels. `y'` below means
 * y measured from the back-edge line (y' = y - slope * x), so the bar is an
 * axis-aligned box in (x, y') even when the back edge is not perpendicular
 * to `up`.
 */

import {
  DEFAULT_UP,
  homographyFromQuad,
  pixelsPerMetreAt,
  project,
  type Calibration,
  type Mat3,
} from '../keyboard/homography';
import { KEYS, NUM_KEYS, NUM_WHITE_KEYS, WHITE_KEY_LENGTH_M } from '../keyboard/layout';
import { MAX_MIDI, MIN_MIDI } from '../protocol';

export interface BarModelConfig {
  /** How fast bars rise, metres per second. */
  riseSpeedMps: number;
  /** Height above the keys at which a bar has fully faded, metres. */
  fadeHeightM: number;
  /** Thickness of the 2.5D slab, metres. */
  barDepthM: number;
  /** Multiplier on the calibrated width of each key. */
  barWidth?: number;
}

/**
 * Black keys lie half a white key away from each neighbour. Leave room for
 * the slab's side and antialiasing even when all three keys sound together.
 * Keeping the widths fixed avoids a jump when another key joins the chord.
 */
export const BAR_SIDE_INSET = 0.285;
export const WHITE_BAR_WIDTH = 1 - 2 * BAR_SIDE_INSET;
export const BLACK_BAR_WIDTH = 0.31;

/** How long a key stays lit after its note ends, ms. */
export const KEY_LIGHT_FADE_MS = 350;

/** How long a retracted bar takes to fade away in the live picture, ms. */
export const RETRACT_FADE_MS = 150;
/**
 * A note that reaches the page more than this long after its onset is late
 * (a correction, not the live detector's usual delay), ms. Live, such a note
 * fires no particles (particles.ts).
 */
export const LATE_NOTE_MS = 300;

/** Where one key's bars go, in video pixels. */
export interface KeyFrame {
  /** Middle of the bar's base on the key's back edge. */
  cx: number;
  cy: number;
  /** Half the bar's width, measured perpendicular to `up`. */
  halfWidth: number;
  /** Rise of the back-edge line along `up` per pixel across. */
  slope: number;
  /** Video pixels per real-world metre at this key. */
  pxPerM: number;
  /**
   * Offset from the front face of the slab to its far face: `barDepthM`
   * towards the back of the keyboard, in the bar frame (x, y').
   */
  depthX: number;
  depthY: number;
}

/** The back edge of the keyboard (v = 0), the line bars rise from, in video pixels. */
export interface BackEdge {
  /** The low end (A0 side). */
  ax: number;
  ay: number;
  /** The high end (C8 side). */
  bx: number;
  by: number;
  /** Video pixels per real-world metre at each end. */
  pxPerMA: number;
  pxPerMB: number;
}

/** Floats written per bar by `pack`. */
export const FLOATS_PER_BAR = 13;
/**
 * Layout of one packed bar:
 *   [0] cx  [1] cy  [2] halfWidth  [3] slope
 *   [4] bottomPx  [5] topPx  [6] fadePx  [7] pxPerM
 *   [8] depthX  [9] depthY  [10] key, 0 (A0) .. 1 (C8), for colouring
 *   [11] alpha, 0..1: below 1 while a retracted bar fades out
 *   [12] 1 if a new strike touches this tail, 0 otherwise
 * All heights are measured from the back edge. The top starts there at
 * note-on and the bottom follows at note-off, both at the same speed.
 */

/** One bar as tests and debugging see it. */
export interface BarSnapshot {
  midi: number;
  /** Still being held (no note-off yet, or its note-off time not reached). */
  held: boolean;
  /** Heights above the key's back edge. */
  bottomM: number;
  topM: number;
  bottomPx: number;
  topPx: number;
  /** 1, or less while a retracted bar fades out. */
  alpha: number;
}

export interface BarModel {
  /** Set or clear the calibration. Clearing (or an unusable quad) removes all bars. */
  setCalibration(calibration: Calibration | null): void;
  hasCalibration(): boolean;
  /** Unit vector bars rise along, in video pixels. */
  up(): { x: number; y: number };
  /** Geometry for one key, or undefined with no calibration or a bad midi. */
  keyFrame(midi: number): KeyFrame | undefined;
  /** Where the back of the keyboard is, or null with no calibration. */
  backEdge(): BackEdge | null;
  noteOn(midi: number, timeMs: number): void;
  noteOff(midi: number, timeMs: number): void;
  /**
   * The note on `midi` that started at exactly `timeMs` never happened: it
   * fades away from `nowMs` in the live picture and is absent from the
   * corrected one. Nothing happens if there is no such bar.
   */
  retract(midi: number, timeMs: number, nowMs: number): void;
  /** Move to `nowMs`, dropping bars that have fully faded. */
  advance(nowMs: number): void;
  /** Bars alive: pending, held or still fading. */
  count(): number;
  /**
   * Keep bars for this long after they have faded, so that `pack` and
   * `snapshot` can still be asked about a moment up to `ms` before the last
   * `advance`. 0 (the default) keeps nothing.
   */
  setRetainMs(ms: number): void;
  /** Bars held in memory: `count()` plus the faded ones being retained. */
  stored(): number;
  clear(): void;
  /** Change how bars rise, fade or how thick they are; applies to bars already shown too. */
  setConfig(next: Partial<BarModelConfig>): void;
  /**
   * How lit each key is at `nowMs`, into `out` (NUM_KEYS long, index 0 =
   * A0): 1 while its note sounds, easing to 0 over KEY_LIGHT_FADE_MS after.
   * `corrected` as for `pack`.
   */
  keyLight(nowMs: number, out: Float32Array, corrected?: boolean): void;
  /**
   * Write every bar visible at `nowMs` into `out` (FLOATS_PER_BAR each, which
   * must have room for `stored()` bars). Returns how many were written.
   * `corrected` draws the notes as finally known (no retracted bars), for a
   * view of the past; otherwise as live (retracted bars fading out).
   */
  pack(nowMs: number, out: Float32Array, corrected?: boolean): number;
  /** The bars visible at `nowMs`. Allocates; not for the render loop. */
  snapshot(nowMs: number, corrected?: boolean): BarSnapshot[];
}

interface Bar {
  midi: number;
  onMs: number;
  /** Infinity while the note is held. */
  offMs: number;
  /** When the note was retracted, or NaN. */
  retractedMs: number;
}

/**
 * How strongly a note's bar (or anything else of it) shows at `nowMs`, 0..1,
 * given when it was retracted (NaN: never). Live, a retracted note fades out
 * over RETRACT_FADE_MS; in the corrected picture it is not there at all.
 */
export function retractAlpha(retractedMs: number, nowMs: number, corrected: boolean): number {
  if (Number.isNaN(retractedMs)) return 1;
  if (corrected) return 0;
  return Math.min(1, Math.max(0, 1 - (nowMs - retractedMs) / RETRACT_FADE_MS));
}

/** The back edge for a calibration, or null when it cannot be used. */
export function computeBackEdge(calibration: Calibration): BackEdge | null {
  let m: Mat3;
  try {
    m = homographyFromQuad(calibration.quad);
  } catch {
    return null;
  }
  const a = project(m, 0, 0);
  const b = project(m, 1, 0);
  const edge: BackEdge = {
    ax: a.x,
    ay: a.y,
    bx: b.x,
    by: b.y,
    pxPerMA: pixelsPerMetreAt(m, 0),
    pxPerMB: pixelsPerMetreAt(m, 1),
  };
  for (const value of Object.values(edge)) {
    if (!Number.isFinite(value)) return null;
  }
  return edge;
}

/**
 * Per-key bar geometry for a calibration, index 0 = A0. Returns null when
 * the calibration cannot be used (degenerate quad, non-finite numbers).
 */
export function computeKeyFrames(calibration: Calibration, barDepthM: number): KeyFrame[] | null {
  let m: Mat3;
  try {
    m = homographyFromQuad(calibration.quad);
  } catch {
    return null;
  }
  const up = normalisedUp(calibration);
  const rightX = -up.y;
  const rightY = up.x;
  const depthV = barDepthM / WHITE_KEY_LENGTH_M;
  const eps = 1e-3;

  const frames: KeyFrame[] = [];
  for (const key of KEYS) {
    const uc = (key.u0 + key.u1) / 2;
    const halfU = (key.isBlack ? BLACK_BAR_WIDTH : WHITE_BAR_WIDTH) / (2 * NUM_WHITE_KEYS);
    const a = project(m, uc - halfU, 0);
    const b = project(m, uc + halfU, 0);
    const cx = (a.x + b.x) / 2;
    const cy = (a.y + b.y) / 2;
    const ex = b.x - a.x;
    const ey = b.y - a.y;
    const across = ex * rightX + ey * rightY;
    const along = ex * up.x + ey * up.y;
    // A back edge that runs along `up` gives a bar with no width; keep it a
    // hairline rather than dividing by zero.
    const flat = Math.abs(across) < 1e-6;
    const slope = flat ? 0 : along / across;
    const halfWidth = Math.max(Math.abs(across) / 2, 0.25);

    // How the picture moves per unit of v at the back edge, scaled to the
    // slab's thickness and pointed from the front of the keyboard to the back.
    const base = project(m, uc, 0);
    const fwd = project(m, uc, eps);
    const dx = (-(fwd.x - base.x) / eps) * depthV;
    const dy = (-(fwd.y - base.y) / eps) * depthV;
    const depthX = dx * rightX + dy * rightY;
    const depthY = dx * up.x + dy * up.y - slope * depthX;

    const frame: KeyFrame = {
      cx,
      cy,
      halfWidth,
      slope,
      pxPerM: pixelsPerMetreAt(m, uc),
      depthX,
      depthY,
    };
    for (const value of Object.values(frame)) {
      if (!Number.isFinite(value)) return null;
    }
    frames.push(frame);
  }
  return frames;
}

function normalisedUp(calibration: Calibration): { x: number; y: number } {
  const { x, y } = calibration.up ?? DEFAULT_UP;
  const length = Math.hypot(x, y);
  if (!Number.isFinite(length) || length < 1e-9) return { x: DEFAULT_UP.x, y: DEFAULT_UP.y };
  return { x: x / length, y: y / length };
}

export function createBarModel(config: BarModelConfig): BarModel {
  const settings: BarModelConfig = { ...config };
  let speedMPerMs = settings.riseSpeedMps / 1000;
  let fadeM = settings.fadeHeightM;
  let calibrationNow: Calibration | null = null;

  /** Oldest first, which is also the order they are drawn in. */
  const bars: Bar[] = [];
  /** Bars that have faded but may still show in a view of the past. */
  const faded: Bar[] = [];
  let retainMs = 0;
  /** The bar a note-off would end, per key. */
  const held: (Bar | undefined)[] = new Array<Bar | undefined>(NUM_KEYS).fill(undefined);
  const previousOffset = new Int32Array(NUM_KEYS);
  let frames: KeyFrame[] | null = null;
  let backEdge: BackEdge | null = null;
  let up = { x: DEFAULT_UP.x, y: DEFAULT_UP.y };

  function clear(): void {
    bars.length = 0;
    faded.length = 0;
    held.fill(undefined);
  }

  function keyIndex(midi: number): number {
    if (!Number.isInteger(midi) || midi < MIN_MIDI || midi > MAX_MIDI) return -1;
    return midi - MIN_MIDI;
  }

  function drop(bar: Bar): void {
    const i = bars.indexOf(bar);
    if (i >= 0) bars.splice(i, 1);
  }

  /** End the held bar on a key. A bar that never got any length vanishes. */
  function release(index: number, timeMs: number): void {
    const bar = held[index];
    if (!bar) return;
    held[index] = undefined;
    if (timeMs <= bar.onMs) drop(bar);
    else bar.offMs = timeMs;
  }

  function bottomM(bar: Bar, nowMs: number): number {
    return nowMs > bar.offMs ? (nowMs - bar.offMs) * speedMPerMs : 0;
  }

  function topM(bar: Bar, nowMs: number): number {
    return (nowMs - bar.onMs) * speedMPerMs;
  }

  function visible(bar: Bar, nowMs: number): boolean {
    return nowMs >= bar.onMs && bottomM(bar, nowMs) < fadeM;
  }

  function alphaOf(bar: Bar, nowMs: number, corrected: boolean): number {
    return retractAlpha(bar.retractedMs, nowMs, corrected);
  }

  /** A retracted bar whose live fade has run its course. */
  function retractDone(bar: Bar, nowMs: number): boolean {
    return nowMs - bar.retractedMs >= RETRACT_FADE_MS;
  }

  return {
    setCalibration(calibration) {
      calibrationNow = calibration;
      const next = calibration ? computeKeyFrames(calibration, settings.barDepthM) : null;
      frames = next;
      backEdge = next && calibration ? computeBackEdge(calibration) : null;
      if (next && calibration) up = normalisedUp(calibration);
      else clear();
    },

    setConfig(next) {
      const depthChanged = next.barDepthM !== undefined && next.barDepthM !== settings.barDepthM;
      Object.assign(settings, next);
      speedMPerMs = settings.riseSpeedMps / 1000;
      fadeM = settings.fadeHeightM;
      if (depthChanged && calibrationNow) {
        frames = computeKeyFrames(calibrationNow, settings.barDepthM) ?? frames;
      }
    },

    keyLight(nowMs, out, corrected = false) {
      out.fill(0);
      const light = (bar: Bar) => {
        if (nowMs < bar.onMs) return;
        const alpha = alphaOf(bar, nowMs, corrected);
        if (alpha <= 0) return;
        const after = nowMs - bar.offMs;
        const level = (after <= 0 ? 1 : 1 - after / KEY_LIGHT_FADE_MS) * alpha;
        const index = bar.midi - MIN_MIDI;
        if (level > out[index]) out[index] = level;
      };
      // Faded bars are long gone for now, but a view of the past may ask about them.
      faded.forEach(light);
      bars.forEach(light);
    },

    hasCalibration: () => frames !== null,
    up: () => up,

    keyFrame(midi) {
      const index = keyIndex(midi);
      return index < 0 ? undefined : frames?.[index];
    },

    backEdge: () => backEdge,

    noteOn(midi, timeMs) {
      const index = keyIndex(midi);
      if (index < 0 || !Number.isFinite(timeMs) || !frames) return;
      release(index, timeMs);
      // A refiner can replace an ended interval with a shorter one. Do not
      // blend the discarded copy over its replacement during the live fade.
      // The provisional timestamp can drift by a few milliseconds before
      // the measured block arrives. Stay well below a single 32 ms block.
      for (const list of [bars, faded]) {
        const old = list.findIndex((b) =>
          b.midi === midi && Math.abs(b.onMs - timeMs) < 10 && Number.isFinite(b.retractedMs),
        );
        if (old >= 0) list.splice(old, 1);
      }
      const bar: Bar = { midi, onMs: timeMs, offMs: Infinity, retractedMs: NaN };
      bars.push(bar);
      held[index] = bar;
    },

    retract(midi, timeMs, nowMs) {
      const index = keyIndex(midi);
      if (index < 0) return;
      for (const list of [bars, faded]) {
        for (const bar of list) {
          if (bar.midi !== midi || bar.onMs !== timeMs || !Number.isNaN(bar.retractedMs)) continue;
          bar.retractedMs = nowMs;
          if (held[index] === bar) held[index] = undefined;
          return;
        }
      }
    },

    noteOff(midi, timeMs) {
      const index = keyIndex(midi);
      if (index < 0 || !Number.isFinite(timeMs)) return;
      release(index, timeMs);
    },

    advance(nowMs) {
      if (faded.length > 0) {
        const thenMs = nowMs - retainMs;
        let keptFaded = 0;
        for (let i = 0; i < faded.length; i++) {
          const bar = faded[i];
          if (bottomM(bar, thenMs) >= fadeM || retractDone(bar, nowMs)) continue;
          faded[keptFaded++] = bar;
        }
        faded.length = keptFaded;
      }
      let kept = 0;
      for (let i = 0; i < bars.length; i++) {
        const bar = bars[i];
        // A retracted bar is not drawn in the past either: once its live
        // fade is over it can go.
        if (retractDone(bar, nowMs)) continue;
        if (bottomM(bar, nowMs) >= fadeM) {
          if (retainMs > 0) faded.push(bar);
          continue;
        }
        bars[kept++] = bar;
      }
      bars.length = kept;
    },

    count: () => bars.length,

    setRetainMs(ms) {
      retainMs = Number.isFinite(ms) && ms > 0 ? ms : 0;
      if (retainMs === 0) faded.length = 0;
    },

    stored: () => bars.length + faded.length,
    clear,

    pack(nowMs, out, corrected = false) {
      if (!frames) return 0;
      let n = 0;
      previousOffset.fill(-1);
      const total = faded.length + bars.length;
      for (let i = 0; i < total; i++) {
        const bar = i < faded.length ? faded[i] : bars[i - faded.length];
        if (!visible(bar, nowMs)) continue;
        const alpha = alphaOf(bar, nowMs, corrected);
        if (alpha <= 0) continue;
        const key = bar.midi - MIN_MIDI;
        const frame = frames[key];
        const o = n * FLOATS_PER_BAR;
        if (o + FLOATS_PER_BAR > out.length) break;
        const ppm = frame.pxPerM;
        out[o] = frame.cx;
        out[o + 1] = frame.cy;
        out[o + 2] = frame.halfWidth * (settings.barWidth ?? 1);
        out[o + 3] = frame.slope;
        out[o + 4] = bottomM(bar, nowMs) * ppm;
        out[o + 5] = Math.min(topM(bar, nowMs), fadeM) * ppm;
        out[o + 6] = fadeM * ppm;
        out[o + 7] = ppm;
        out[o + 8] = frame.depthX;
        out[o + 9] = frame.depthY;
        out[o + 10] = (bar.midi - MIN_MIDI) / (MAX_MIDI - MIN_MIDI);
        out[o + 11] = alpha;
        out[o + 12] = 0;
        // When a retrigger releases the previous note in the same frame,
        // mark the shared edge for shading without shifting either bar.
        const previous = previousOffset[key];
        if (previous >= 0 && out[previous + 4] === out[o + 5]) out[previous + 12] = 1;
        previousOffset[key] = o;
        n++;
      }
      return n;
    },

    snapshot(nowMs, corrected = false) {
      const out: BarSnapshot[] = [];
      if (!frames) return out;
      for (const bar of [...faded, ...bars]) {
        if (!visible(bar, nowMs)) continue;
        const alpha = alphaOf(bar, nowMs, corrected);
        if (alpha <= 0) continue;
        const ppm = frames[bar.midi - MIN_MIDI].pxPerM;
        const bottom = bottomM(bar, nowMs);
        const top = topM(bar, nowMs);
        out.push({
          midi: bar.midi,
          held: nowMs <= bar.offMs,
          bottomM: bottom,
          topM: top,
          bottomPx: bottom * ppm,
          topPx: top * ppm,
          alpha,
        });
      }
      return out;
    },
  };
}
