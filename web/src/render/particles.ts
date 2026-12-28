/**
 * Particles that burst from a key when its note starts: sparkles that rise
 * and twinkle, petals that are tossed up and drift down, or motes that float.
 *
 * Pure, like barModel.ts: a particle's place is a function of its note's
 * start time, its index and the moment asked about, so the same particles
 * can be drawn for now or for a moment in the recent past (recordings do).
 * Nothing is simulated step by step and nothing depends on the frame rate.
 *
 * Corrections, as for the bars (barModel.ts): live, a late note (one the page
 * learned of more than LATE_NOTE_MS after its onset) fires no particles, its
 * burst being long over, and a retracted note's particles fade out over
 * RETRACT_FADE_MS. The corrected picture of the past has the late note's
 * burst and none from a retracted note.
 */

import { LATE_NOTE_MS, RETRACT_FADE_MS, retractAlpha, type KeyFrame } from './barModel';
import type { ParticleStyle } from './effects';
import { MAX_MIDI, MIN_MIDI } from '../protocol';

/** Floats per particle written by `pack`: x, y (video px), size (px), alpha, angle (rad), key (0..1). */
export const FLOATS_PER_PARTICLE = 6;
/** Particles from one note at full amount. */
export const MAX_PER_NOTE = 18;
/** No particle lives longer than this, ms. */
export const MAX_LIFE_MS = 3200;
/** Most notes whose particles are kept at once; the oldest go first. */
const MAX_EMITTERS = 400;

export interface ParticleSettings {
  /** 0..1 of MAX_PER_NOTE. */
  amount: number;
  style: ParticleStyle;
}

interface Emitter {
  midi: number;
  onMs: number;
  seed: number;
  /** When the page learned of the note. */
  knownMs: number;
  /** When the note was retracted, or NaN. */
  retractedMs: number;
}

export interface ParticleField {
  /** A note started at `timeMs`; the page learned of it at `knownMs` (default `timeMs`). */
  emit(midi: number, timeMs: number, knownMs?: number): void;
  /** The note on `midi` that started at exactly `timeMs` never happened. */
  retract(midi: number, timeMs: number, nowMs: number): void;
  /** Drop what can no longer be seen at `nowMs`, or at `retainMs` before it. */
  advance(nowMs: number, retainMs: number): void;
  /** Most particles `pack` can write. */
  capacity(): number;
  /**
   * Write the particles alive at `nowMs` into `out`. `frame(midi)` gives the
   * key's geometry and `up` the direction bars rise. Returns how many.
   * `corrected`: the notes as finally known, for a view of the past.
   */
  pack(
    nowMs: number,
    out: Float32Array,
    frame: (midi: number) => KeyFrame | undefined,
    up: { x: number; y: number },
    corrected?: boolean,
  ): number;
  /** Notes with particles possibly still alive. */
  count(): number;
  clear(): void;
}

/** A repeatable random number in [0, 1) for (seed, i, j). */
export function hash(seed: number, i: number, j: number): number {
  let h = (seed ^ Math.imul(i + 1, 0x9e3779b1) ^ Math.imul(j + 1, 0x85ebca6b)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x7feb352d) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x846ca68b) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296;
}

/** Where one particle is, in metres in the bar frame (x across, y up), and how it looks. */
export interface ParticleState {
  x: number;
  y: number;
  sizeM: number;
  alpha: number;
  angle: number;
}

/** Particle `i` of a note `ageS` seconds after it started, or null when not alive. */
export function particleAt(
  style: ParticleStyle,
  seed: number,
  i: number,
  ageS: number,
  halfWidthM: number,
): ParticleState | null {
  const r = (j: number) => hash(seed, i, j);
  const age = ageS - r(1) * 0.12;
  const life = (style === 'petal' ? 1.8 : style === 'mote' ? 1.6 : 1.1) + r(0) * 1.3;
  if (age < 0 || age > life) return null;
  const phase = r(6) * Math.PI * 2;
  let x = (r(2) * 2 - 1) * halfWidthM;
  let y = r(3) * 0.008;
  let sizeM: number;
  let angle = 0;
  let twinkle = 1;
  if (style === 'petal') {
    const vy = 0.12 + 0.16 * r(4);
    const vx = (r(5) * 2 - 1) * 0.09;
    y += vy * age - 0.5 * 0.2 * age * age;
    x += vx * age + 0.02 * Math.sin(age * 2.2 + phase);
    sizeM = 0.006 + 0.006 * r(7);
    angle = r(8) * Math.PI * 2 + age * (r(9) * 2 - 1) * 3;
  } else if (style === 'mote') {
    y += (0.03 + 0.09 * r(4)) * age;
    x += (r(5) * 2 - 1) * 0.04 * age + 0.015 * Math.sin(age * 1.7 + phase);
    sizeM = 0.003 + 0.005 * r(7);
    twinkle = 0.75 + 0.25 * Math.sin(age * 4 + phase);
  } else {
    const vy = 0.08 + 0.24 * r(4);
    y += vy * age * (1 - (0.35 * age) / life);
    x += (r(5) * 2 - 1) * 0.05 * age + 0.008 * Math.sin(age * 3 + phase);
    sizeM = 0.004 + 0.006 * r(7);
    angle = r(8) * Math.PI;
    twinkle = 0.55 + 0.45 * Math.sin(age * 16 + phase);
  }
  const fadeIn = Math.min(1, age / 0.08);
  const fadeOut = Math.min(1, (life - age) / (0.4 * life));
  return { x, y, sizeM, alpha: fadeIn * fadeOut * twinkle, angle };
}

export function createParticleField(settings: ParticleSettings): ParticleField {
  let emitters: Emitter[] = [];
  let nextSeed = 1;

  function perNote(): number {
    return Math.round(Math.min(1, Math.max(0, settings.amount)) * MAX_PER_NOTE);
  }

  return {
    emit(midi, timeMs, knownMs = timeMs) {
      if (perNote() === 0 || !Number.isFinite(timeMs)) return;
      if (!Number.isInteger(midi) || midi < MIN_MIDI || midi > MAX_MIDI) return;
      emitters.push({
        midi,
        onMs: timeMs,
        seed: Math.imul(nextSeed++, 0x2545f491) >>> 0,
        knownMs: Number.isFinite(knownMs) ? knownMs : timeMs,
        retractedMs: NaN,
      });
      if (emitters.length > MAX_EMITTERS) emitters = emitters.slice(-MAX_EMITTERS);
    },

    retract(midi, timeMs, nowMs) {
      for (const e of emitters) {
        if (e.midi === midi && e.onMs === timeMs && Number.isNaN(e.retractedMs)) {
          e.retractedMs = nowMs;
          return;
        }
      }
    },

    advance(nowMs, retainMs) {
      const oldest = nowMs - Math.max(0, retainMs) - MAX_LIFE_MS;
      const gone = (e: Emitter) => e.onMs < oldest || nowMs - e.retractedMs >= RETRACT_FADE_MS;
      if (emitters.some(gone)) emitters = emitters.filter((e) => !gone(e));
    },

    capacity: () => emitters.length * MAX_PER_NOTE,

    pack(nowMs, out, frame, up, corrected = false) {
      const n = perNote();
      if (n === 0) return 0;
      const rightX = -up.y;
      const rightY = up.x;
      let written = 0;
      for (const e of emitters) {
        const ageS = (nowMs - e.onMs) / 1000;
        if (ageS < 0 || ageS * 1000 > MAX_LIFE_MS) continue;
        // Live, a late note's burst would start halfway through.
        if (!corrected && e.knownMs - e.onMs > LATE_NOTE_MS) continue;
        const fade = retractAlpha(e.retractedMs, nowMs, corrected);
        if (fade <= 0) continue;
        const key = frame(e.midi);
        if (!key) continue;
        const ppm = key.pxPerM;
        const halfWidthM = key.halfWidth / ppm;
        for (let i = 0; i < n; i++) {
          const p = particleAt(settings.style, e.seed, i, ageS, halfWidthM);
          if (!p || p.alpha * fade <= 0.003) continue;
          const o = written * FLOATS_PER_PARTICLE;
          if (o + FLOATS_PER_PARTICLE > out.length) return written;
          const across = p.x * ppm;
          const along = p.y * ppm + key.slope * across;
          out[o] = key.cx + rightX * across + up.x * along;
          out[o + 1] = key.cy + rightY * across + up.y * along;
          out[o + 2] = p.sizeM * ppm;
          out[o + 3] = p.alpha * fade;
          out[o + 4] = p.angle;
          out[o + 5] = (e.midi - MIN_MIDI) / (MAX_MIDI - MIN_MIDI);
          written++;
        }
      }
      return written;
    },

    count: () => emitters.length,

    clear() {
      emitters = [];
    },
  };
}
