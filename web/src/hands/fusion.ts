/**
 * Audio drives the bars. Use the calibrated picture to reject implausible
 * pitches only with a clear view of the keyboard and both hands. A missing
 * hand, a skipped frame or a strongly oblique camera leaves the audio alone.
 *
 * Release and sustain are different observations: a pitch that keeps sounding
 * after a visible departure can suggest pedal use. The optional release gate
 * needs positive evidence of pedal-up. A stationary fingertip can briefly
 * protect an audio note at release, but can never start one.
 *
 * All times are on the video clock. A late correction goes through the same
 * gate using the hands around its original onset. A retract is forwarded
 * only if that exact onset was forwarded.
 */

import {
  homographyFromQuad,
  invert,
  unproject,
  type Calibration,
  type Mat3,
} from '../keyboard/homography';
import { keyFor, NUM_WHITE_KEYS } from '../keyboard/layout';
import type { NoteEvent, PedalEvent } from '../protocol';
import { FINGERTIPS, type HandFrame, type HandObservation } from './types';

/** All numbers, so each can be set from the URL as `?fusion.<name>=<value>`. */
export type FusionSettings = {
  /** 1 drops note-ons that no hand is near; 0 leaves onsets alone. */
  gate: number;
  /** Minimum visible hands for a visual veto, normally both. */
  gateMinHands: number;
  /** Maximum extension of an audio off under uninterrupted fingertip contact, ms. */
  contactHoldMs: number;
  /** Use visibly released, still sounding notes as early sustain evidence. */
  inferSustain: number;
  /** Allow time for pedal changes before an opt-in hand cut, ms. */
  pedalGuardMs: number;
  /**
   * How far beyond a hand's outermost finger or knuckle a key may be and
   * still count as under that hand, in white-key widths.
   */
  gateMarginKeys: number;
  /**
   * 1 also asks for a fingertip over or beside the key: a note-on with no
   * fingertip within `fingerMarginKeys` of its key is dropped, even between
   * the fingers of a spread hand. 0 asks only for a hand.
   */
  fingerGate: number;
  /** How far from the nearest fingertip a key may be, in white-key widths. */
  fingerMarginKeys: number;
  /**
   * Added to both margins for keys in the lowest and highest octaves, where
   * perspective and lens distortion put hands and keys furthest out of line.
   */
  edgeExtraKeys: number;
  /**
   * A hand whose extent comes within this many white keys of either end of
   * the keyboard is taken to reach that end: hands at the ends are often
   * partly out of the picture or of the tracker's search region.
   */
  edgeReachKeys: number;
  /** Additional delay still present after mapping audio to the video clock, ms. */
  noteDelayMs: number;
  /**
   * Hands are compared with a note over this long before and after the
   * moment its key was struck, ms. Covers the audio and the video being out
   * of step by up to 150 ms, and `noteDelayMs` being only typical. Longer
   * after than before: a hand that leaps to a key gets there just in time
   * and then stays.
   */
  windowBeforeMs: number;
  windowAfterMs: number;
  /**
   * Sightings of a hand further apart than this, ms, mean the tracker lost
   * it in between (or has lost it, if there is no later sighting).
   */
  maxGapMs: number;
  /**
   * How fast a hand that is not being seen may be moving, in white keys per
   * second: what it could have reached grows at this rate.
   */
  handSpeedKeysPerS: number;
  /** A hand not seen for this long, ms, is taken to have left the keyboard. */
  lostHandMs: number;
  /**
   * The gate acts only when at least this many hand frames in the note's
   * window show a hand scoring `minHandScore` or better.
   */
  minHandFrames: number;
  /**
   * Hands scoring below this still protect the notes near them, but do not
   * count as evidence that the tracker is seeing the hands.
   */
  minHandScore: number;
  /**
   * A dropped note is brought back, from its original time, when within
   * this long of its onset a hand turns up that could have played it (one
   * the tracker had not found yet, or had lost). 0 never brings notes back.
   */
  rescueMs: number;
  /**
   * Safety valve. Real ghosts are a small share of the notes; when at least
   * `breakerMinDropped` of the note-ons checked in the last
   * `breakerWindowMs`, and at least the fraction `breakerRatio` of them,
   * were dropped, the hands are not being seen right (a hand the tracker
   * cannot find, a wrong calibration), and every note passes for the next
   * `breakerHoldMs`. `breakerRatio` above 1 disables this.
   */
  breakerWindowMs: number;
  breakerMinDropped: number;
  breakerRatio: number;
  breakerHoldMs: number;
  /**
   * 1 ends a note once both hands have been in sight and no fingertip has
   * been by its key for `releaseHoldMs` with the sustain pedal up; 0 (the
   * default) leaves note ends to the audio. Works only once a pedal event
   * has arrived: without pedal information a pedalled note with no hand
   * near it cannot be told from one that hangs. For the same reason it is
   * only as good as the pedal events: a press the pedal detector misses
   * lets this end notes the pedal is holding.
   */
  release: number;
  /** How far from a fingertip a key must be before that finger counts as off it, white keys. */
  releaseMarginKeys: number;
  /**
   * 1 follows the fingers that were on the key when it was struck, and ends
   * the note once all of those have moved off it. 0 keeps the note for as
   * long as any fingertip at all is near its key, which is right also when
   * the player changes fingers on a held key.
   */
  releaseFingers: number;
  /** How long the hands must have been away and the pedal up, ms. */
  releaseHoldMs: number;
  /**
   * Hands that must be in sight for hand release to act. 2 is safest (a
   * hand out of sight may be holding a key); 1 lets it work from a camera
   * that often sees only one hand. A hand lost for under `lostHandMs` still
   * protects the keys it could have reached.
   */
  releaseMinHands: number;
  /**
   * 1: while the tracker is running and finds no hand around a note's time,
   * the note is dropped (and brought back if a hand turns up within
   * `rescueMs`). 0: with no hands found, the hands say nothing and notes pass.
   */
  requireHands: number;
  /**
   * How much hand history is kept, ms. Has to reach back past the oldest
   * note-on that can still arrive: late notes from the server's second-pass
   * detector are dated up to two and a half seconds back.
   */
  historyMs: number;
};

export const DEFAULT_FUSION_SETTINGS: FusionSettings = {
  gate: 1,
  gateMinHands: 2,
  contactHoldMs: 350,
  inferSustain: 1,
  pedalGuardMs: 550,
  gateMarginKeys: 2,
  fingerGate: 1,
  fingerMarginKeys: 1.5,
  edgeExtraKeys: 1,
  edgeReachKeys: 2,
  noteDelayMs: 0,
  windowBeforeMs: 200,
  windowAfterMs: 250,
  maxGapMs: 150,
  handSpeedKeysPerS: 80,
  lostHandMs: 1000,
  minHandFrames: 2,
  minHandScore: 0.6,
  rescueMs: 500,
  breakerWindowMs: 4000,
  breakerMinDropped: 4,
  breakerRatio: 0.34,
  breakerHoldMs: 4000,
  release: 0,
  releaseMarginKeys: 1,
  releaseFingers: 0,
  releaseHoldMs: 200,
  releaseMinHands: 2,
  requireHands: 0,
  historyMs: 5000,
};

export interface FusionStats {
  /** Note-ons passed on to be drawn. */
  passed: number;
  /** Note-ons dropped because no hand was near the key. */
  suppressed: number;
  /** Notes ended early because the hands had left the key. */
  endedByHands: number;
  /** Of `passed`: note-ons the hands had nothing to say about (no usable evidence). */
  unchecked: number;
  /** Of `passed`: note-ons first dropped, then brought back when a hand turned up. */
  rescued: number;
  /** Times the safety valve opened because too many notes were being dropped. */
  breakerTrips: number;
  /** Of `passed`: notes the server later retracted (passed on as 'retract'). */
  retracted: number;
}

export interface FusionOptions {
  /**
   * Receives the notes to draw. Same guarantees as the detector's: 'on' is
   * never sent for a note that is already on, 'off' only for a note that is
   * on, and every 'on' is eventually followed by its 'off' or a 'retract'.
   * A 'retract' (with the `timeMs` of its 'on') only ever follows an 'on'
   * that was passed on, and nothing follows it for that note.
   */
  onNote(event: NoteEvent): void;
  /** Changes in combined sustain state, for display. Never feed these back as audio. */
  onSustain?(event: PedalEvent): void;
  settings?: Partial<FusionSettings>;
}

export interface Fusion {
  /** Where the keyboard is. With null, or before any call, notes pass straight through. */
  setCalibration(calibration: Calibration | null): void;
  /** False makes this a plain pass-through whatever the hands are doing. */
  setEnabled(on: boolean): void;
  handFrame(frame: HandFrame): void;
  /** A note event from the audio detector: 'on', 'off' or 'retract'. */
  note(event: NoteEvent): void;
  /** The detector connects or goes away. Availability alone does not mean pedal-up. */
  setPedalAvailable(available: boolean): void;
  pedal(event: PedalEvent): void;
  /** Call every animation frame with `performance.now()`. */
  tick(nowMs: number): void;
  /** Forget everything, first sending 'off' for every note passed on as on. */
  reset(): void;
  stats(): FusionStats;
}

/** Landmarks that say where along the keyboard a hand is: fingertips, knuckles, thumb joints. */
const EXTENT_LANDMARKS = [2, 3, 4, 5, 8, 9, 12, 13, 16, 17, 20] as const;

/** How long after its onset a passed note can still be retracted, ms. */
const RETRACT_MEMORY_MS = 10_000;
/** Most passed note-ons remembered for that. */
const MAX_PASSED_ONS = 4000;

/** A pianist's hands. Hand release wants to see them all. */
const BOTH_HANDS = 2;

/** White keys in an octave: the "lowest and highest octaves" of `edgeExtraKeys`. */
const OCTAVE_KEYS = 7;

/** A hand's place along the keyboard, in u (0 = left edge of A0, 1 = right edge of C8). */
export interface HandExtent {
  /** From its leftmost to its rightmost fingertip, knuckle or thumb joint. */
  u0: number;
  u1: number;
  /** Its fingertips, thumb first; NaN for one that was not reported. */
  tips: number[];
  /** Position from back to front of each fingertip in the key plane. */
  depths: number[];
}

/**
 * Where along the keyboard a hand is, or null when it has no usable
 * landmarks. `inverse` is the inverted calibration homography.
 */
export function handExtent(inverse: Mat3, hand: HandObservation): HandExtent | null {
  let u0 = Infinity;
  let u1 = -Infinity;
  const tips: number[] = FINGERTIPS.map(() => NaN);
  const depths: number[] = FINGERTIPS.map(() => NaN);
  for (const index of EXTENT_LANDMARKS) {
    const point = hand.landmarks[index];
    if (!point) continue;
    const { u, v } = unproject(inverse, point);
    // Allow modest perspective error and overhang. A hand resting in the
    // player's lap at the right horizontal position is not touching a key.
    if (!(u >= -0.1 && u <= 1.1 && v >= -0.2 && v <= 1.2)) continue;
    if (u < u0) u0 = u;
    if (u > u1) u1 = u;
    const finger = (FINGERTIPS as readonly number[]).indexOf(index);
    if (finger >= 0) {
      tips[finger] = u;
      depths[finger] = v;
    }
  }
  return tips.some(Number.isFinite) ? { u0, u1, tips, depths } : null;
}

/** One sighting of one hand. */
interface Sighting extends HandExtent {
  confident: boolean;
  timeMs: number;
  /** Near enough to an end of the keyboard to be taken to reach it. */
  reachesLow: boolean;
  reachesHigh: boolean;
}

/** What of a hand a key is measured against. */
type Against = 'hand' | 'fingertips';

/** One hand followed from frame to frame; sightings in time order. */
interface Track {
  sightings: Sighting[];
}

interface FrameNote {
  timeMs: number;
  /** Hands in it scoring `minHandScore` or better. */
  hands: number;
}

interface Dropped {
  /** The note-on as it arrived. */
  event: NoteEvent;
  /** When its key would have been struck. */
  struckMs: number;
}

/** One finger of one hand. */
interface Finger {
  track: Track;
  /** Index into a sighting's `tips`. */
  finger: number;
}

interface Sounding {
  /** The note-on's own time, by which a retract finds it. */
  onMs: number;
  /** When its key was struck. */
  struckMs: number;
  /**
   * The fingers that were on its key when it was struck, one of which is
   * holding it down; null until the frames from around the strike are in.
   */
  holders: Finger[] | null;
  /** Hand-frame time since which no finger has been on its key, or null. */
  awaySinceMs: number | null;
  /** Saw a fingertip near the pitch before the observed departure. */
  contact: boolean;
  /** Audio ended but the finger present at the attack is still on this key. */
  held?: { event: NoteEvent; finger: Finger; anchor: Sighting };
}

/**
 * A homography describes the surface of the keys. With the camera looking
 * along them the same projection of a raised hand can miss by many notes.
 * Check both foreshortening (different apparent key depths at either end)
 * and shear (the key depth projects mostly along the row of keys).
 */
function projectionMargin({ quad: [a, b, c, d] }: Calibration): number | null {
  const width = Math.hypot(b.x - a.x, b.y - a.y);
  const depths = [Math.hypot(d.x - a.x, d.y - a.y), Math.hypot(c.x - b.x, c.y - b.y)];
  if (Math.max(...depths) > 1.8 * Math.min(...depths)) return null;
  const dx = d.x - a.x + c.x - b.x;
  const dy = d.y - a.y + c.y - b.y;
  const along = Math.abs(dx * (b.x - a.x) + dy * (b.y - a.y)) / width;
  if (!(along < 0.8 * Math.hypot(dx, dy))) return null;
  // A finger above the key plane can project several notes sideways in
  // a diagonal view. Allow one key depth's projected displacement for a
  // veto, never for positive evidence of contact.
  return (along / 2 / width) * NUM_WHITE_KEYS;
}

// The pitch must still be present after the normal audio processing delay
// plus a short decay interval. Never sustain indefinitely on a stuck pitch.
const RINGING_MS = 240;
// Limit intervention to unusually early cuts (up to three audio blocks).
// Fingers often rest above keys after a perfectly valid longer release.
const EARLY_OFF_MS = 96;
const ESTIMATE_TIMEOUT_MS = 1500;

export function createFusion(options: FusionOptions): Fusion {
  const settings: FusionSettings = { ...DEFAULT_FUSION_SETTINGS, ...options.settings };
  const stats: FusionStats = {
    passed: 0,
    suppressed: 0,
    endedByHands: 0,
    unchecked: 0,
    rescued: 0,
    breakerTrips: 0,
    retracted: 0,
  };

  let enabled = true;
  let inverse: Mat3 | null = null;
  let projectionKeys = 0;

  /** Notes passed on as on. */
  const sounding = new Map<number, Sounding>();
  /** Notes the detector has on that were not passed on. */
  const dropped = new Map<number, Dropped>();
  /**
   * Every note-on passed on lately, as "midi@timeMs", oldest first: a
   * retract can come for a note that has already ended.
   */
  const passedOns = new Map<string, number>();
  let newestOnMs = -Infinity;

  let tracks: Track[] = [];
  let frames: FrameNote[] = [];
  let lastFrameMs = -Infinity;

  /** Recent gate decisions, for the safety valve. */
  let decisions: { timeMs: number; dropped: boolean }[] = [];
  let breakerOpenUntilMs = -Infinity;

  let pedalAvailable = false;
  let pedalKnown = false;
  let displayDown = false;
  let lastDisplayMs = -Infinity;
  let pedalDown = false;
  let pedalUpSinceMs = Infinity;

  const keys = (n: number): number => n / NUM_WHITE_KEYS;

  function displaySustain(down: boolean, timeMs: number): void {
    if (displayDown === down) return;
    displayDown = down;
    // A newly arrived backdated pedal event can predate a visual estimate.
    lastDisplayMs = Math.max(lastDisplayMs, timeMs);
    options.onSustain?.({ kind: down ? 'on' : 'off', timeMs: lastDisplayMs });
  }

  function forgetHands(): void {
    if (Number.isFinite(lastFrameMs)) displaySustain(pedalDown, lastFrameMs);
    for (const [midi, note] of sounding) {
      if (note.held) endHold(midi, note.held, lastFrameMs);
    }
    tracks = [];
    frames = [];
    lastFrameMs = -Infinity;
    for (const note of sounding.values()) {
      note.awaySinceMs = null;
      note.holders = [];
      note.contact = false;
    }
  }

  /**
   * Distance in u from a key to a hand: to its extent, or to the nearest of
   * its fingertips. 0 when they overlap. A hand at an end of the keyboard
   * reaches everything from there to the end.
   */
  function distance(u0: number, u1: number, hand: Sighting, against: Against): number {
    const low = hand.reachesLow ? -Infinity : hand.u0;
    const high = hand.reachesHigh ? Infinity : hand.u1;
    if (against === 'hand') return Math.max(0, u0 - high, low - u1);
    let nearest = Infinity;
    for (const tip of hand.tips) {
      if (!Number.isNaN(tip)) nearest = Math.min(nearest, Math.max(0, u0 - tip, tip - u1));
    }
    if (hand.reachesLow) nearest = Math.min(nearest, Math.max(0, u0 - hand.u0));
    if (hand.reachesHigh) nearest = Math.min(nearest, Math.max(0, hand.u1 - u1));
    return nearest;
  }

  /**
   * Could this hand have been within `margin` (in u) of the key at `timeMs`?
   * While the hand is being seen, that is asked of where it was seen from
   * `beforeMs` before that time to `afterMs` after it. Across a gap in its
   * sightings, or past the last of them, it is asked of everywhere it could
   * have got to.
   */
  function reaches(
    track: Track,
    u0: number,
    u1: number,
    timeMs: number,
    margin: number,
    beforeMs: number,
    afterMs: number,
    against: Against,
  ): boolean {
    let before: Sighting | undefined;
    let after: Sighting | undefined;
    for (const sighting of track.sightings) {
      if (
        sighting.timeMs >= timeMs - beforeMs &&
        sighting.timeMs <= timeMs + afterMs &&
        distance(u0, u1, sighting, against) <= margin
      ) {
        return true;
      }
      if (sighting.timeMs <= timeMs) before = sighting;
      else if (!after) after = sighting;
    }
    // Seen on both sides of the moment with no gap: it was where it was seen.
    if (before && after && after.timeMs - before.timeMs <= settings.maxGapMs) return false;
    for (const sighting of [before, after]) {
      if (!sighting) continue;
      const unseenMs = Math.abs(sighting.timeMs - timeMs);
      if (unseenMs > settings.lostHandMs) continue;
      const moved =
        (keys(settings.handSpeedKeysPerS) * Math.max(0, unseenMs - settings.maxGapMs / 2)) / 1000;
      // Across a long gap, extrapolating at maximum speed can otherwise
      // "reach" all 88 keys from a single stale frame.
      if (distance(u0, u1, sighting, against) <= margin + Math.min(keys(2 * OCTAVE_KEYS), moved)) return true;
    }
    return false;
  }

  /**
   * Could any hand (or fingertip) have been within `marginKeys` of the key
   * at `timeMs`, give or take the audio and video being out of step
   * (`windowed`), or at that very moment (not)?
   */
  function anyHandReaches(
    midi: number,
    timeMs: number,
    marginKeys: number,
    windowed: boolean,
    against: Against,
  ): boolean {
    const key = keyFor(midi);
    if (!key) return true;
    const outer = key.u0 < keys(OCTAVE_KEYS) || key.u1 > 1 - keys(OCTAVE_KEYS);
    const margin = keys(marginKeys + (windowed ? projectionKeys : 0) + (outer ? settings.edgeExtraKeys : 0));
    const beforeMs = windowed ? settings.windowBeforeMs : 0;
    const afterMs = windowed ? settings.windowAfterMs : 0;
    return tracks.some((track) =>
      reaches(track, key.u0, key.u1, timeMs, margin, beforeMs, afterMs, against),
    );
  }

  /** Could a hand have struck this key at `struckMs`, as far as the hands were seen? */
  function played(midi: number, struckMs: number): boolean {
    if (!anyHandReaches(midi, struckMs, settings.gateMarginKeys, true, 'hand')) return false;
    return (
      settings.fingerGate === 0 ||
      anyHandReaches(midi, struckMs, settings.fingerMarginKeys, true, 'fingertips')
    );
  }

  /** Were hands being found around `timeMs`? Without that, the hands say nothing. */
  function hasEvidence(timeMs: number): boolean {
    let count = 0;
    const minimum = Math.max(1, Math.min(BOTH_HANDS, settings.gateMinHands));
    let closest: FrameNote | undefined;
    for (const frame of frames) {
      if (!closest || Math.abs(frame.timeMs - timeMs) < Math.abs(closest.timeMs - timeMs)) {
        closest = frame;
      }
      if (
        frame.hands >= minimum &&
        frame.timeMs >= timeMs - settings.windowBeforeMs &&
        frame.timeMs <= timeMs + settings.windowAfterMs
      ) {
        count++;
      }
    }
    if (
      minimum === BOTH_HANDS &&
      (!closest || closest.hands < minimum || Math.abs(closest.timeMs - timeMs) > settings.maxGapMs)
    ) return false;
    return count >= Math.max(1, settings.minHandFrames);
  }

  /** Were hand frames (with hands or without) arriving around `timeMs`? */
  function trackerRunning(timeMs: number): boolean {
    let count = 0;
    for (const frame of frames) {
      if (frame.timeMs >= timeMs - settings.windowBeforeMs && frame.timeMs <= timeMs + settings.windowAfterMs) {
        count++;
      }
    }
    return count >= Math.max(1, settings.minHandFrames);
  }

  function active(): boolean {
    return enabled && inverse !== null;
  }

  const onKey = (midi: number, timeMs: number) => `${midi}@${timeMs}`;

  function pass(event: NoteEvent): void {
    passedOns.set(onKey(event.midi, event.timeMs), event.timeMs);
    newestOnMs = Math.max(newestOnMs, event.timeMs);
    for (const [key, timeMs] of passedOns) {
      if (timeMs >= newestOnMs - RETRACT_MEMORY_MS && passedOns.size <= MAX_PASSED_ONS) break;
      passedOns.delete(key);
    }
    const struckMs = event.timeMs - settings.noteDelayMs;
    sounding.set(event.midi, {
      onMs: event.timeMs,
      struckMs,
      holders: null,
      awaySinceMs: null,
      // Very short strikes may have ended before the audio model reports
      // them. Use the actual observations from that strike, never an
      // extrapolated position or a finger passing the key much later.
      contact: !!settings.inferSustain && active() &&
        lastFrameMs - struckMs <= settings.windowAfterMs &&
        frames.some((frame) =>
          frame.hands >= BOTH_HANDS && Math.abs(frame.timeMs - struckMs) <= 75 &&
          touching(event.midi, frame.timeMs)
        ),
    });
    stats.passed++;
    options.onNote(event);
  }

  function recordDecision(timeMs: number, wasDropped: boolean): void {
    decisions.push({ timeMs, dropped: wasDropped });
    decisions = decisions.filter((d) => d.timeMs > timeMs - settings.breakerWindowMs);
    if (!wasDropped || settings.breakerRatio > 1) return;
    const count = decisions.filter((d) => d.dropped).length;
    if (count >= settings.breakerMinDropped && count >= settings.breakerRatio * decisions.length) {
      breakerOpenUntilMs = timeMs + settings.breakerHoldMs;
      decisions = [];
      stats.breakerTrips++;
      // What was just dropped was most likely real: bring back what still sounds.
      for (const note of [...dropped.values()]) {
        if (note.struckMs > timeMs - settings.breakerWindowMs) rescue(note);
      }
    }
  }

  function rescue(note: Dropped): void {
    dropped.delete(note.event.midi);
    stats.suppressed--;
    stats.rescued++;
    pass(note.event);
  }

  function noteOn(event: NoteEvent): void {
    const current = sounding.get(event.midi);
    if (current?.held) endHold(event.midi, current.held, event.timeMs);
    else if (current) return;
    // The detector never sends 'on' twice; if it did, the later one counts.
    dropped.delete(event.midi);

    if (!active() || !settings.gate) {
      pass(event);
      return;
    }
    const struckMs = event.timeMs - settings.noteDelayMs;
    const evidence = hasEvidence(struckMs);
    if (struckMs >= breakerOpenUntilMs && settings.requireHands && trackerRunning(struckMs)) {
      if (!evidence && !played(event.midi, struckMs)) {
        stats.suppressed++;
        dropped.set(event.midi, { event, struckMs });
        recordDecision(struckMs, true);
        return;
      }
    }
    if (struckMs < breakerOpenUntilMs || !evidence) {
      stats.unchecked++;
      pass(event);
      return;
    }
    if (played(event.midi, struckMs)) {
      recordDecision(struckMs, false);
      pass(event);
      return;
    }
    stats.suppressed++;
    dropped.set(event.midi, { event, struckMs });
    recordDecision(struckMs, true);
  }

  // Require the same observed finger throughout, not just a hand nearby
  // or an extrapolated track. A gap, weak detection or lift breaks contact.
  function onSurface(midi: number, hand: Sighting, finger: number, anchor: Sighting): boolean {
    const key = keyFor(midi);
    if (!key || !hand.confident) return false;
    const u = hand.tips[finger];
    const v = hand.depths[finger];
    return u > key.u0 + keys(0.1) && u < key.u1 - keys(0.1) && v >= 0 && v <= key.v1 &&
      Math.abs(anchor.tips[finger] - u) < keys(0.25) && Math.abs(anchor.depths[finger] - v) < 0.08;
  }

  function continuousFinger(midi: number, struckMs: number): Finger | undefined {
    const first = frames.findIndex(frame => frame.timeMs >= struckMs);
    if (first < 0 || frames[first].timeMs - struckMs > settings.maxGapMs ||
        frames.length - first < 3 || lastFrameMs - frames[first].timeMs < 90) return;
    for (const track of tracks) {
      const start = track.sightings.length - (frames.length - first);
      if (start < 0 || track.sightings[start].timeMs !== frames[first].timeMs) continue;
      const anchor = track.sightings.at(-1)!;
      for (let finger = 0; finger < FINGERTIPS.length; finger++) {
        let i = start;
        for (; i < track.sightings.length; i++) {
          const frame = track.sightings[i];
          if (!onSurface(midi, frame, finger, anchor) ||
              (i > start && frame.timeMs - track.sightings[i - 1].timeMs > settings.maxGapMs)) break;
        }
        if (i === track.sightings.length) return { track, finger };
      }
    }
  }

  function endHold(midi: number, held: NonNullable<Sounding['held']>, now: number): void {
    const off = held.event.timeMs;
    sounding.delete(midi);
    options.onNote({ ...held.event, timeMs: Math.max(off, Math.min(now, off + settings.contactHoldMs)) });
  }

  function checkHolds(now: number, gap = false): void {
    for (const [midi, { held }] of sounding) {
      if (!held) continue;
      const { track, finger } = held.finger;
      const last = track.sightings.at(-1);
      if (gap || !last || last.timeMs !== lastFrameMs || !onSurface(midi, last, finger, held.anchor) ||
          now - lastFrameMs > settings.maxGapMs || now >= held.event.timeMs + settings.contactHoldMs) {
        endHold(midi, held, now);
      }
    }
  }

  function noteOff(event: NoteEvent): void {
    const note = sounding.get(event.midi);
    if (note?.held) return;
    if (note && active() && settings.contactHoldMs > 0 && event.timeMs - note.onMs <= EARLY_OFF_MS &&
        Math.abs(lastFrameMs - event.timeMs) <= settings.maxGapMs) {
      const finger = continuousFinger(event.midi, note.struckMs);
      if (finger) {
        note.held = { event, finger, anchor: finger.track.sightings.at(-1)! };
        return;
      }
    }
    if (sounding.delete(event.midi)) {
      options.onNote(event);
      if (!sounding.size) displaySustain(pedalDown, event.timeMs);
    } else dropped.delete(event.midi);
  }

  /** The detector takes back a note-on: forget it, and pass that on if the note was. */
  function retract(event: NoteEvent): void {
    const { midi, timeMs } = event;
    const wasSounding = sounding.get(midi)?.onMs === timeMs;
    if (wasSounding) {
      sounding.delete(midi);
      if (!sounding.size) displaySustain(pedalDown, Math.max(timeMs, lastFrameMs));
    }
    if (dropped.get(midi)?.event.timeMs === timeMs) dropped.delete(midi);
    // A note still sounding was passed on, however long ago.
    if (!passedOns.delete(onKey(midi, timeMs)) && !wasSounding) return;
    stats.retracted++;
    options.onNote(event);
  }

  /** Give dropped notes a second look now that more is known about the hands. */
  function reconsider(frameMs: number): void {
    if (settings.rescueMs <= 0 || !active()) return;
    for (const note of [...dropped.values()]) {
      if (frameMs > note.struckMs + settings.rescueMs + settings.windowAfterMs) continue;
      if (played(note.event.midi, note.struckMs)) rescue(note);
    }
  }

  /** The fingers within the release margin of a key around the time it was struck. */
  function fingersOn(midi: number, struckMs: number): Finger[] {
    const key = keyFor(midi);
    if (!key) return [];
    const margin = keys(settings.releaseMarginKeys);
    const found: Finger[] = [];
    for (const track of tracks) {
      for (let finger = 0; finger < FINGERTIPS.length; finger++) {
        const on = track.sightings.some((sighting) => {
          const tip = sighting.tips[finger];
          return (
            sighting.timeMs >= struckMs - settings.windowBeforeMs &&
            sighting.timeMs <= struckMs + settings.windowAfterMs &&
            Math.max(0, key.u0 - tip, tip - key.u1) <= margin
          );
        });
        if (on) found.push({ track, finger });
      }
    }
    return found;
  }

  /**
   * Has the key of this sounding note been let go, as far as this frame
   * shows? A key is held down by a fingertip, so it is fingertips that
   * count. With `releaseFingers` it is the fingers that were on the key
   * when it was struck: once they have all moved off it, the key is up,
   * whatever other fingers are passing over it. Without, or when those
   * fingers are not known, any fingertip near the key keeps the note.
   */
  function left(midi: number, note: Sounding, frameMs: number): boolean {
    const anyNear = anyHandReaches(midi, frameMs, settings.releaseMarginKeys, false, 'fingertips');
    if (!anyNear) return true;
    if (settings.releaseFingers === 0) return false;
    if (note.holders === null) {
      // Wait for the frames from just after the strike before naming the fingers.
      if (frameMs < note.struckMs + settings.windowAfterMs) return false;
      note.holders = fingersOn(midi, note.struckMs);
    }
    if (note.holders.length === 0) return false;
    const key = keyFor(midi);
    if (!key) return false;
    const margin = keys(settings.releaseMarginKeys);
    return note.holders.every(({ track, finger }) => {
      const last = track.sightings[track.sightings.length - 1];
      // A hand not in this frame may still be holding the key.
      if (!last || last.timeMs !== frameMs) return false;
      if ((last.reachesLow && key.u1 <= last.u1) || (last.reachesHigh && key.u0 >= last.u0)) {
        return false;
      }
      const tip = last.tips[finger];
      return Math.max(0, key.u0 - tip, tip - key.u1) > margin;
    });
  }

  /** Require a real fingertip sighting, not a predicted hand position. */
  function touching(midi: number, frameMs: number): boolean {
    const key = keyFor(midi);
    if (!key) return false;
    return tracks.some((track) => {
      const hand = track.sightings.find((s) => s.timeMs === frameMs);
      return hand?.tips.some((tip, index) =>
        tip >= key.u0 - keys(0.3) && tip <= key.u1 + keys(0.3) &&
        hand.depths[index] >= -0.05 && hand.depths[index] <= key.v1 + 0.05
      );
    });
  }

  function releaseLeft(frame: FrameNote, previousFrameMs: number): void {
    const now = frame.timeMs;
    const continuous = active() && now - previousFrameMs <= settings.maxGapMs;
    const canInfer = settings.inferSustain && continuous && frame.hands >= BOTH_HANDS;
    const canCut = settings.release && continuous && pedalKnown && !pedalDown &&
      frame.hands >= Math.max(1, Math.min(BOTH_HANDS, settings.releaseMinHands));
    const ringing: number[] = [];
    const cut: number[] = [];
    for (const [midi, note] of sounding) {
      if (note.held) continue;
      if ((!canInfer && !canCut) || now <= note.onMs) {
        note.awaySinceMs = null;
        note.contact = false;
        continue;
      }
      // A newly seen hand far away cannot establish that this key was
      // released. Look for a departure after seeing the finger on the key.
      if (!canInfer) note.contact = false;
      else if (!note.contact && now - note.struckMs <= settings.windowAfterMs) {
        note.contact = touching(midi, now);
      }
      if (!left(midi, note, now)) {
        note.awaySinceMs = null;
        continue;
      }
      note.awaySinceMs ??= now;
      const awayMs = now - note.awaySinceMs;
      if (
        canInfer && note.contact && awayMs >= RINGING_MS &&
        awayMs < (pedalAvailable ? settings.pedalGuardMs : ESTIMATE_TIMEOUT_MS) &&
        (!pedalKnown || note.awaySinceMs > pedalUpSinceMs)
      ) ringing.push(midi);

      if (canCut && now - Math.max(note.awaySinceMs, pedalUpSinceMs) >=
          Math.max(settings.releaseHoldMs, settings.pedalGuardMs)) {
        cut.push(midi);
      }
    }

    // Two distinct pitches reduce false sustain from lingering harmonics,
    // a single stuck note or one finger covering neighbouring keys.
    const inferred = ringing.some((a) =>
      ringing.some((b) => {
        const delta = b - a;
        return delta > 2 && delta % 12 !== 0 && delta !== 19;
      }),
    );
    displaySustain(pedalDown || inferred, now);
    if (!displayDown) {
      for (const midi of cut) {
        sounding.delete(midi);
        stats.endedByHands++;
        options.onNote({ kind: 'off', midi, timeMs: now });
      }
    }
  }

  function addFrame(frame: HandFrame): void {
    if (!enabled || !inverse || !Number.isFinite(frame.timeMs) || frame.timeMs <= lastFrameMs) return;
    const previousFrameMs = lastFrameMs;
    lastFrameMs = frame.timeMs;

    let confident = 0;
    const taken = new Set<Track>();
    const seen = [...frame.hands].sort((a, b) => b.score - a.score);
    for (const hand of seen) {
      const extent = handExtent(inverse, hand);
      if (!extent) continue;
      // A badly cropped or partially off-keyboard hand can protect a
      // neighbouring note but cannot veto another key.
      const reliable = hand.score >= settings.minHandScore && extent.tips.filter(Number.isFinite).length >= 3;
      if (reliable) confident++;
      // A hand close enough to an end of the keyboard covers that end.
      const sighting: Sighting = {
        ...extent,
        confident: reliable,
        timeMs: frame.timeMs,
        reachesLow: extent.u0 < keys(settings.edgeReachKeys),
        reachesHigh: extent.u1 > 1 - keys(settings.edgeReachKeys),
      };
      // Carry on the track of the nearest hand that could have got here.
      const centre = (extent.u0 + extent.u1) / 2;
      let best: Track | null = null;
      let bestDistance = Infinity;
      for (const track of tracks) {
        if (taken.has(track)) continue;
        const last = track.sightings[track.sightings.length - 1];
        const unseenMs = frame.timeMs - last.timeMs;
        if (unseenMs > settings.lostHandMs) continue;
        const lastCentre = (last.u0 + last.u1) / 2;
        const d = Math.abs(centre - lastCentre);
        const reach = keys(OCTAVE_KEYS + (settings.handSpeedKeysPerS * unseenMs) / 1000);
        if (d <= reach && d < bestDistance) {
          best = track;
          bestDistance = d;
        }
      }
      if (best) {
        best.sightings.push(sighting);
        taken.add(best);
      } else {
        const track: Track = { sightings: [sighting] };
        tracks.push(track);
        taken.add(track);
      }
    }

    const note: FrameNote = { timeMs: frame.timeMs, hands: confident };
    frames.push(note);
    const oldest = frame.timeMs - settings.historyMs;
    if (frames[0].timeMs < oldest) {
      frames = frames.filter((f) => f.timeMs >= oldest);
      for (const track of tracks) {
        if (track.sightings[0].timeMs < oldest) {
          track.sightings = track.sightings.filter((s) => s.timeMs >= oldest);
        }
      }
      tracks = tracks.filter((track) => track.sightings.length > 0);
    }

    checkHolds(frame.timeMs, frame.timeMs - previousFrameMs > settings.maxGapMs);
    reconsider(frame.timeMs);
    releaseLeft(note, previousFrameMs);
  }

  return {
    setCalibration(calibration) {
      let next: Mat3 | null = null;
      const margin = calibration && projectionMargin(calibration);
      projectionKeys = margin ?? 0;
      if (calibration && margin !== null) {
        try {
          next = invert(homographyFromQuad(calibration.quad));
        } catch {
          next = null;
        }
      }
      inverse = next;
      // Sightings are in keyboard coordinates, which have just changed.
      forgetHands();
    },

    setEnabled(on) {
      enabled = on;
      if (!on) forgetHands();
    },

    handFrame(frame) {
      addFrame(frame);
    },

    note(event) {
      if (event.kind === 'on') noteOn(event);
      else if (event.kind === 'off') noteOff(event);
      else retract(event);
    },

    setPedalAvailable(available) {
      pedalAvailable = available;
      pedalKnown = false;
      pedalDown = false;
      pedalUpSinceMs = Infinity;
      displaySustain(false, performance.now());
      for (const note of sounding.values()) {
        note.awaySinceMs = null;
        note.contact = false;
      }
    },

    pedal(event) {
      pedalAvailable = true;
      pedalKnown = true;
      pedalDown = event.kind === 'on';
      pedalUpSinceMs = pedalDown ? Infinity : event.timeMs;
      displaySustain(pedalDown, event.timeMs);
    },

    tick(nowMs) {
      checkHolds(nowMs);
      if (nowMs - lastFrameMs > settings.maxGapMs * 2) displaySustain(pedalDown, nowMs);
    },

    reset() {
      const timeMs = performance.now();
      for (const [midi, note] of sounding) {
        options.onNote({ kind: 'off', midi, timeMs: Math.max(timeMs, note.onMs) });
      }
      sounding.clear();
      dropped.clear();
      passedOns.clear();
      newestOnMs = -Infinity;
      pedalAvailable = false;
      pedalDown = false;
      displaySustain(false, timeMs);
      lastDisplayMs = -Infinity;
      forgetHands();
      decisions = [];
      breakerOpenUntilMs = -Infinity;
      pedalKnown = false;
      pedalUpSinceMs = Infinity;
    },

    stats: () => ({ ...stats }),
  };
}
