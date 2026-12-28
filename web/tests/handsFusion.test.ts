import { describe, expect, it } from 'vitest';
import {
  createFusion,
  DEFAULT_FUSION_SETTINGS,
  handExtent,
  type Fusion,
  type FusionSettings,
} from '../src/hands/fusion';
import { homographyFromQuad, invert, type Calibration } from '../src/keyboard/homography';
import { keyFor, NUM_WHITE_KEYS } from '../src/keyboard/layout';
import type { NoteEvent } from '../src/protocol';
import { FINGERTIPS, LANDMARKS_PER_HAND, type HandObservation } from '../src/hands/types';

/** A keyboard 520 px wide: one white key is 10 px, and u = x / 520. */
const KEY_PX = 10;
const WIDTH = NUM_WHITE_KEYS * KEY_PX;
const CALIBRATION: Calibration = {
  quad: [
    { x: 0, y: 100 },
    { x: WIDTH, y: 100 },
    { x: WIDTH, y: 200 },
    { x: 0, y: 200 },
  ],
  up: { x: 0, y: -1 },
  videoWidth: WIDTH,
  videoHeight: 300,
};

const C4 = 60;
const C7 = 96;
const FRAME_MS = 33;

/** Centre of a key in pixels. */
function keyX(midi: number): number {
  const key = keyFor(midi)!;
  return ((key.u0 + key.u1) / 2) * WIDTH;
}

/** A hand whose fingers and knuckles span x0..x1. */
function hand(x0: number, x1: number, score = 0.95): HandObservation {
  const landmarks = [];
  for (let i = 0; i < LANDMARKS_PER_HAND; i++) {
    landmarks.push({ x: x0 + ((x1 - x0) * i) / (LANDMARKS_PER_HAND - 1), y: 180 });
  }
  // The wrist hangs well off to one side; it must not count.
  landmarks[0] = { x: x0 - 300, y: 280 };
  landmarks[1] = { x: x0 - 200, y: 260 };
  return { landmarks, handedness: 'Right', score };
}

/** A hand of five white keys with its thumb on `midi`. */
function handOn(midi: number, score = 0.95): HandObservation {
  const x = keyX(midi);
  return hand(x - KEY_PX / 2, x + 4.5 * KEY_PX, score);
}

/**
 * A hand with its five fingertips, thumb first, over the centres of the
 * given keys, and everything else over the middle one.
 */
function fingers(keys: number[], score = 0.95): HandObservation {
  const middle = keyX(keys[2]);
  const landmarks = Array.from({ length: LANDMARKS_PER_HAND }, () => ({ x: middle, y: 180 }));
  FINGERTIPS.forEach((index, finger) => {
    landmarks[index] = { x: keyX(keys[finger]), y: 150 };
  });
  return { landmarks, handedness: 'Right', score };
}

/** Unless a test says otherwise, notes are stamped with the moment of the strike. */
const PERMISSIVE: Partial<FusionSettings> = {
  gateMinHands: 1,
  pedalGuardMs: 0,
  fingerGate: 0,
  release: 0,
  releaseMinHands: 2,
  requireHands: 0,
};

/** A fusion with the settings it ships with. */
function shipped(settings: Partial<FusionSettings> = {}) {
  const out: NoteEvent[] = [];
  const fusion = createFusion({ onNote: (event) => out.push(event), settings: { noteDelayMs: 0, ...settings } });
  fusion.setCalibration(CALIBRATION);
  return { fusion, out };
}

function harness(settings: Partial<FusionSettings> = {}, calibrated = true) {
  const out: NoteEvent[] = [];
  const fusion = createFusion({
    onNote: (event) => out.push(event),
    // These tests exercise the optional single-hand gate and immediate pedal input.
    settings: { ...PERMISSIVE, noteDelayMs: 0, ...settings },
  });
  if (calibrated) fusion.setCalibration(CALIBRATION);
  return { fusion, out };
}

/** Hand frames every 33 ms from `fromMs` to `toMs` inclusive. */
function watch(
  fusion: Fusion,
  fromMs: number,
  toMs: number,
  hands: (timeMs: number) => HandObservation[],
): void {
  for (let t = fromMs; t <= toMs; t += FRAME_MS) fusion.handFrame({ timeMs: t, hands: hands(t) });
}

/**
 * Where a hand that travels from key `from` to key `to` between `t0` and
 * `t1` has its thumb at `timeMs`, as a (fractional) white-key-sized step.
 */
function glide(from: number, to: number, t0: number, t1: number, timeMs: number): HandObservation {
  const f = Math.min(1, Math.max(0, (timeMs - t0) / (t1 - t0)));
  const x = keyX(from) + (keyX(to) - keyX(from)) * f;
  return hand(x - KEY_PX / 2, x + 4.5 * KEY_PX);
}

const on = (midi: number, timeMs: number): NoteEvent => ({ kind: 'on', midi, timeMs });
const off = (midi: number, timeMs: number): NoteEvent => ({ kind: 'off', midi, timeMs });

/** The promises made to whatever draws the notes. */
function expectPaired(events: NoteEvent[], allEnded: boolean): void {
  const sounding = new Set<number>();
  for (const event of events) {
    if (event.kind === 'on') {
      expect(sounding.has(event.midi), `on for ${event.midi}, which is already on`).toBe(false);
      sounding.add(event.midi);
    } else {
      expect(sounding.has(event.midi), `off for ${event.midi}, which is not on`).toBe(true);
      sounding.delete(event.midi);
    }
  }
  if (allEnded) expect([...sounding]).toEqual([]);
}

describe('settings', () => {
  it('are all numbers, so that each can be set from the URL', () => {
    for (const value of Object.values(DEFAULT_FUSION_SETTINGS)) {
      expect(typeof value).toBe('number');
      expect(Number.isFinite(value)).toBe(true);
    }
  });

  it('preserves detected durations and uses a fingertip gate only with coverage', () => {
    expect(DEFAULT_FUSION_SETTINGS.release).toBe(0);
    expect(DEFAULT_FUSION_SETTINGS.gateMinHands).toBe(2);
    expect(DEFAULT_FUSION_SETTINGS.requireHands).toBe(0);
    expect(DEFAULT_FUSION_SETTINGS.fingerGate).toBe(1);
    expect(DEFAULT_FUSION_SETTINGS.historyMs).toBeGreaterThanOrEqual(1000);
    expect(DEFAULT_FUSION_SETTINGS.windowBeforeMs).toBeGreaterThanOrEqual(100);
    expect(DEFAULT_FUSION_SETTINGS.windowAfterMs).toBeGreaterThanOrEqual(100);
  });
});

describe('handExtent', () => {
  const inverse = invert(homographyFromQuad(CALIBRATION.quad));

  it('spans the fingers and knuckles in keyboard coordinates, not the wrist', () => {
    const extent = handExtent(inverse, hand(100, 180))!;
    // Landmark 2 is the leftmost counted one: two steps of 4 px in from x0.
    expect(extent.u0).toBeCloseTo(108 / WIDTH, 6);
    expect(extent.u1).toBeCloseTo(180 / WIDTH, 6);
  });

  it('is null for a hand with no landmarks', () => {
    expect(handExtent(inverse, { landmarks: [], handedness: 'Unknown', score: 1 })).toBeNull();
  });
});

describe('pass-through when the hands say nothing', () => {
  it('passes everything before any calibration', () => {
    const { fusion, out } = harness({}, false);
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C7, 800));
    fusion.note(off(C7, 900));
    expect(out).toEqual([on(C7, 800), off(C7, 900)]);
    expect(fusion.stats()).toMatchObject({ passed: 1, suppressed: 0 });
  });

  it('passes everything once the calibration is taken away', () => {
    const { fusion, out } = harness();
    fusion.setCalibration(null);
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C7, 800));
    expect(out).toEqual([on(C7, 800)]);
  });

  it('passes everything when disabled', () => {
    const { fusion, out } = harness();
    fusion.setEnabled(false);
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C7, 800));
    fusion.note(off(C7, 900));
    expect(out).toEqual([on(C7, 800), off(C7, 900)]);
  });

  it('passes everything with the gate switched off', () => {
    const { fusion, out } = harness({ gate: 0 });
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C7, 800));
    expect(out).toEqual([on(C7, 800)]);
  });

  it('passes a note when the tracker has sent no frames', () => {
    const { fusion, out } = harness();
    fusion.note(on(C7, 800));
    expect(out).toEqual([on(C7, 800)]);
    expect(fusion.stats()).toMatchObject({ passed: 1, unchecked: 1, suppressed: 0 });
  });

  it('passes a note when the tracker is running but finding no hands', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => []);
    fusion.note(on(C7, 800));
    expect(out).toEqual([on(C7, 800)]);
    expect(fusion.stats().unchecked).toBe(1);
  });

  it('passes a note when the hand frames are too old', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    // The tracker stalled at 1000 ms; this note is from well after.
    fusion.note(on(C7, 1400));
    expect(out).toEqual([on(C7, 1400)]);
    expect(fusion.stats().unchecked).toBe(1);
  });

  it('passes a note when only one frame near it shows a hand', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, (t) => (t === 792 ? [handOn(C4)] : []));
    fusion.note(on(C7, 800));
    expect(out).toEqual([on(C7, 800)]);
  });

  it('does not take a low-scoring hand as evidence, yet lets it protect notes', () => {
    const far = harness();
    watch(far.fusion, 0, 1000, () => [handOn(C4, 0.3)]);
    far.fusion.note(on(C7, 800));
    expect(far.out).toEqual([on(C7, 800)]);
    expect(far.fusion.stats().unchecked).toBe(1);

    // A confident hand far away and an unconvincing one right on the key.
    const near = harness();
    watch(near.fusion, 0, 1000, () => [handOn(C4), handOn(C7 - 4, 0.3)]);
    near.fusion.note(on(C7, 800));
    expect(near.out).toEqual([on(C7, 800)]);
    expect(near.fusion.stats()).toMatchObject({ unchecked: 0, suppressed: 0 });
  });
});

describe('onset gate', () => {
  it('drops a note far from every hand and swallows its off', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4 - 12), handOn(C4)]);
    fusion.note(on(C7, 800));
    watch(fusion, 1033, 1500, () => [handOn(C4 - 12), handOn(C4)]);
    fusion.note(off(C7, 1300));
    expect(out).toEqual([]);
    expect(fusion.stats()).toMatchObject({ passed: 0, suppressed: 1 });
  });

  it('keeps a note under a hand', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C4 + 4, 800));
    fusion.note(off(C4 + 4, 950));
    expect(out).toEqual([on(C4 + 4, 800), off(C4 + 4, 950)]);
    expect(fusion.stats()).toMatchObject({ passed: 1, suppressed: 0, unchecked: 0 });
  });

  it('keeps a note within the margin of a hand and drops one beyond it', () => {
    // The hand covers C4..G4. A4 and B4 are 1 and 2 white keys beyond; F5 is 6.
    const { fusion, out } = harness({ gateMarginKeys: 3 });
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(69, 800)); // A4
    fusion.note(on(71, 800)); // B4
    fusion.note(on(77, 800)); // F5
    fusion.note(on(55, 800)); // G3, 3 white keys below C4
    fusion.note(on(48, 800)); // C3, 7 below
    expect(out.map((e) => e.midi)).toEqual([69, 71, 55]);
    expect(fusion.stats().suppressed).toBe(2);
  });

  it('asks only for a hand, not for a fingertip, unless told to', () => {
    // An octave C4..C5 with the fingers on C4, D4, E4, B4 and C5: G4 lies
    // under the hand, two white keys from the nearest fingertip.
    const spread = fingers([60, 62, 64, 71, 72]);
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [spread]);
    fusion.note(on(67, 800));
    expect(out).toEqual([on(67, 800)]);
  });

  it('with the fingertip gate, drops a note under a hand that has no fingertip by it', () => {
    const spread = fingers([60, 62, 64, 71, 72]);
    const { fusion, out } = harness({ fingerGate: 1, fingerMarginKeys: 1 });
    watch(fusion, 0, 1000, () => [spread]);
    fusion.note(on(67, 800)); // G4: fingertips on E4 and B4, two keys either side
    fusion.note(on(65, 800)); // F4: next to the fingertip on E4
    fusion.note(on(71, 800)); // B4: under a fingertip
    fusion.note(off(67, 900));
    expect(out.map((e) => e.midi)).toEqual([65, 71]);
    expect(fusion.stats().suppressed).toBe(1);
    expectPaired(out, false);
  });

  it('with the fingertip gate, still drops what is far from the whole hand', () => {
    const { fusion, out } = harness({ fingerGate: 1, fingerMarginKeys: 6 });
    watch(fusion, 0, 1000, () => [fingers([60, 62, 64, 65, 67])]);
    fusion.note(on(72, 800)); // C5: 3 white keys beyond the hand, within 6 of a fingertip
    expect(out).toEqual([]);
  });

  it('honours a margin set from outside', () => {
    const { fusion, out } = harness({ gateMarginKeys: 8 });
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(77, 800));
    expect(out).toEqual([on(77, 800)]);
  });

  it('compares with the hands at the note\'s own time, not now', () => {
    // The hand was on C4 until 500 ms and has been on C6 since 700 ms.
    const { fusion, out } = harness();
    watch(fusion, 0, 1500, (t) => [glide(C4, C4 + 24, 500, 700, t)]);
    fusion.note(on(C4 + 2, 300)); // back when the hand was there
    fusion.note(on(C4 + 4, 1200)); // long after it left
    fusion.note(on(C4 + 26, 1200)); // where it is now
    fusion.note(on(C4 + 28, 300)); // where it was yet to go
    expect(out).toEqual([on(C4 + 2, 300), on(C4 + 26, 1200)]);
  });

  it('looks at the hands as they were when the key was struck', () => {
    // The detector stamps the note 120 ms after the strike. The hand struck
    // at 1000 ms and was gone by 1120 ms.
    const where = (t: number) => [glide(C4, C4 + 24, 1020, 1100, t)];
    const delayed = harness({ noteDelayMs: 120, windowBeforeMs: 40, windowAfterMs: 40 });
    watch(delayed.fusion, 0, 1300, where);
    delayed.fusion.note(on(C4 + 2, 1120));
    expect(delayed.out).toEqual([on(C4 + 2, 1120)]);

    const naive = harness({ noteDelayMs: 0, windowBeforeMs: 40, windowAfterMs: 40 });
    watch(naive.fusion, 0, 1300, where);
    naive.fusion.note(on(C4 + 2, 1120));
    expect(naive.out).toEqual([]);
  });

  it('tolerates audio and video being 150 ms out of step', () => {
    // The hand arrives on C6 at 1000 ms; the note is stamped 140 ms early.
    const early = harness();
    watch(early.fusion, 0, 1300, (t) => [glide(C4, C4 + 24, 800, 1000, t)]);
    early.fusion.note(on(C4 + 26, 860));
    expect(early.out).toEqual([on(C4 + 26, 860)]);

    // The hand leaves C4 after 1000 ms; the note is stamped 140 ms late.
    const late = harness();
    watch(late.fusion, 0, 1300, (t) => [glide(C4, C4 + 24, 1000, 1200, t)]);
    late.fusion.note(on(C4 + 2, 1140));
    expect(late.out).toEqual([on(C4 + 2, 1140)]);
  });

  it('takes a hand at the end of the keyboard to reach the end', () => {
    // Fingers seen from 1.6 white keys in; A0 itself is at the picture's edge.
    const frames = () => [hand(KEY_PX, 7 * KEY_PX), handOn(C4)];
    const reaching = harness({ gateMarginKeys: 0.5, edgeExtraKeys: 0, edgeReachKeys: 2 });
    watch(reaching.fusion, 0, 1000, frames);
    reaching.fusion.note(on(21, 800)); // A0
    expect(reaching.out).toEqual([on(21, 800)]);

    const literal = harness({ gateMarginKeys: 0.5, edgeExtraKeys: 0, edgeReachKeys: 0 });
    watch(literal.fusion, 0, 1000, frames);
    literal.fusion.note(on(21, 800));
    expect(literal.out).toEqual([]);
  });

  it('gives the outer octaves a wider margin', () => {
    // Hand over white keys 4..9 from the left; A0 is 4 white keys beyond it.
    const frames = () => [hand(4 * KEY_PX + 1, 9 * KEY_PX), handOn(C4)];
    const plain = harness({ gateMarginKeys: 3, edgeExtraKeys: 0, edgeReachKeys: 0 });
    watch(plain.fusion, 0, 1000, frames);
    plain.fusion.note(on(21, 800));
    expect(plain.out).toEqual([]);

    const wider = harness({ gateMarginKeys: 3, edgeExtraKeys: 1.5, edgeReachKeys: 0 });
    watch(wider.fusion, 0, 1000, frames);
    wider.fusion.note(on(21, 800));
    expect(wider.out).toEqual([on(21, 800)]);
  });

  it('ignores a second on and an off for a note that is not on', () => {
    const { fusion, out } = harness();
    fusion.note(off(C4, 10));
    fusion.note(on(C4, 100));
    fusion.note(on(C4, 150));
    fusion.note(off(C4, 300));
    fusion.note(off(C4, 350));
    expect(out).toEqual([on(C4, 100), off(C4, 300)]);
  });
});

describe('tracker dropouts', () => {
  it('lets a lost hand be wherever it could have moved to', () => {
    // Both hands seen until 600 ms; then the right hand is lost while the
    // left carries on. A note two octaves above where the right hand was.
    const { fusion, out } = harness();
    watch(fusion, 0, 1500, (t) => (t <= 600 ? [handOn(C4 - 24), handOn(C4)] : [handOn(C4 - 24)]));
    fusion.note(on(C4 + 24, 1000));
    expect(out).toEqual([on(C4 + 24, 1000)]);
    expect(fusion.stats().suppressed).toBe(0);
  });

  it('does not stretch a hand that is being seen', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1500, () => [handOn(C4 - 24), handOn(C4)]);
    fusion.note(on(C4 + 24, 1000));
    expect(out).toEqual([]);
  });

  it('takes a hand lost for long to have left the keyboard', () => {
    const { fusion, out } = harness({ lostHandMs: 1000 });
    watch(fusion, 0, 3000, (t) => (t <= 600 ? [handOn(C4 - 24), handOn(C4)] : [handOn(C4 - 24)]));
    fusion.note(on(C4 + 24, 2500));
    expect(out).toEqual([]);
    expect(fusion.stats().suppressed).toBe(1);
  });

  it('keeps a note through a dropout in the middle of it', () => {
    const { fusion, out } = harness({ release: 1 });
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 1000, () => [handOn(C4 - 24), handOn(C4)]);
    fusion.note(on(C4 + 2, 800));
    // The tracker loses the hand, then stops sending frames altogether.
    watch(fusion, 1033, 2500, () => []);
    fusion.tick(4000);
    expect(out).toEqual([on(C4 + 2, 800)]);
    fusion.note(off(C4 + 2, 4100));
    expect(out).toEqual([on(C4 + 2, 800), off(C4 + 2, 4100)]);
    expect(fusion.stats().endedByHands).toBe(0);
  });

  it('brings a dropped note back when the hand that played it is found late', () => {
    // Only the left hand is tracked when the note sounds; the right hand is
    // first found 200 ms later, right on the key.
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4 - 24)]);
    fusion.note(on(C4 + 12, 1000));
    expect(out).toEqual([]);
    watch(fusion, 1033, 1200, () => [handOn(C4 - 24)]);
    expect(out).toEqual([]);
    watch(fusion, 1233, 1400, () => [handOn(C4 - 24), handOn(C4 + 10)]);
    expect(out).toEqual([on(C4 + 12, 1000)]);
    expect(fusion.stats()).toMatchObject({ passed: 1, suppressed: 0, rescued: 1 });
    fusion.note(off(C4 + 12, 1500));
    expect(out).toEqual([on(C4 + 12, 1000), off(C4 + 12, 1500)]);
  });

  it('does not bring a note back for a hand that merely moves there later', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C4 + 24, 1000));
    // The same hand, seen all the while, travels up to the key by 2000 ms.
    watch(fusion, 1033, 2400, (t) => [handOn(C4 + Math.min(24, Math.round((t - 1000) / 40)))]);
    expect(out).toEqual([]);
    expect(fusion.stats().suppressed).toBe(1);
  });

  it('does not bring back a note that has already ended', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4 - 24)]);
    fusion.note(on(C4 + 12, 1000));
    fusion.note(off(C4 + 12, 1100));
    watch(fusion, 1033, 1400, () => [handOn(C4 - 24), handOn(C4 + 10)]);
    expect(out).toEqual([]);
  });

  it('judges a note that arrives before its hand frames once they come', () => {
    // The tracker is 200 ms behind: at the note's arrival the newest frame is
    // from before the hand landed on the key.
    const { fusion, out } = harness();
    const where = (t: number) => [glide(C4, C4 + 24, 850, 1000, t)];
    watch(fusion, 0, 900, where);
    fusion.note(on(C4 + 26, 1000));
    expect(out).toEqual([]);
    watch(fusion, 924, 1100, where);
    expect(out).toEqual([on(C4 + 26, 1000)]);
    expect(fusion.stats().rescued).toBe(1);
  });
});

describe('safety valve', () => {
  const tight: Partial<FusionSettings> = {
    breakerWindowMs: 4000,
    breakerMinDropped: 3,
    breakerRatio: 0.5,
    breakerHoldMs: 2000,
    rescueMs: 0,
  };

  it('stops dropping when too many notes are being dropped', () => {
    // A hand the tracker never finds is playing two octaves up.
    const { fusion, out } = harness(tight);
    watch(fusion, 0, 1800, () => [handOn(C4)]);
    fusion.note(on(84, 1000));
    fusion.note(off(84, 1100));
    fusion.note(on(86, 1200));
    expect(out).toEqual([]);
    fusion.note(on(88, 1400)); // third drop of three: the valve opens
    // What still sounds comes back, and what follows passes.
    expect(out).toEqual([on(86, 1200), on(88, 1400)]);
    fusion.note(on(89, 1600));
    expect(out.map((e) => e.midi)).toEqual([86, 88, 89]);
    expect(fusion.stats()).toMatchObject({ breakerTrips: 1, suppressed: 1, passed: 3, unchecked: 1 });
    // And it closes again.
    watch(fusion, 1833, 3700, () => [handOn(C4)]);
    fusion.note(on(91, 3500));
    expect(out.map((e) => e.midi)).toEqual([86, 88, 89]);
  });

  it('stays shut while drops are a small share of the notes', () => {
    const { fusion, out } = harness(tight);
    watch(fusion, 0, 2500, () => [handOn(C4)]);
    let t = 1000;
    for (let i = 0; i < 12; i++) {
      fusion.note(on(C4 + (i % 5), t));
      fusion.note(off(C4 + (i % 5), t + 80));
      if (i % 4 === 3) {
        fusion.note(on(96, t + 10));
        fusion.note(off(96, t + 90));
      }
      t += 100;
    }
    expect(fusion.stats()).toMatchObject({ suppressed: 3, passed: 12, breakerTrips: 0 });
    expectPaired(out, true);
  });

  it('can be disabled', () => {
    const { fusion, out } = harness({ ...tight, breakerRatio: 2 });
    watch(fusion, 0, 2000, () => [handOn(C4)]);
    for (let i = 0; i < 8; i++) fusion.note(on(84 + i, 1000 + i * 100));
    expect(out).toEqual([]);
  });
});

describe('hand release', () => {
  const settings: Partial<FusionSettings> = { release: 1, releaseHoldMs: 400, releaseMarginKeys: 4 };
  /** The other hand, in sight throughout, two octaves down. */
  const LEFT = handOn(C4 - 24);

  it('is off by default', () => {
    const { fusion, out } = harness();
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 700, () => [LEFT, handOn(C4)]);
    fusion.note(on(C4, 500));
    watch(fusion, 726, 4000, (t) => [LEFT, glide(C4, C4 + 24, 1000, 1200, t)]);
    expect(out).toEqual([on(C4, 500)]);
  });

  it('ends a note once the hands have been away with the pedal up', () => {
    const { fusion, out } = harness(settings);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 700, () => [LEFT, handOn(C4)]);
    fusion.note(on(C4, 500));
    // The hand leaves at 1000 ms and is 14 white keys away by 1200 ms: it is
    // more than 4 keys from C4 from about 1060 ms on.
    watch(fusion, 726, 3000, (t) => [LEFT, glide(C4, C4 + 24, 1000, 1200, t)]);
    expect(out.length).toBe(2);
    expect(out[1]).toMatchObject({ kind: 'off', midi: C4 });
    expect(out[1].timeMs).toBeGreaterThanOrEqual(1400);
    expect(out[1].timeMs).toBeLessThan(1560);
    expect(fusion.stats().endedByHands).toBe(1);
    // The detector's own off, when it comes, is not passed on twice.
    fusion.note(off(C4, 3500));
    expect(out.length).toBe(2);
    expectPaired(out, true);
  });

  it('keeps a note for as long as any fingertip is by its key', () => {
    const { fusion, out } = harness({ release: 1, releaseHoldMs: 200, releaseMarginKeys: 1 });
    fusion.pedal({ kind: 'off', timeMs: 0 });
    // The thumb plays C4; then the hand shifts down so that the index finger
    // is over C4 instead. From above, that finger may be holding the key.
    watch(fusion, 0, 1000, () => [LEFT, fingers([60, 62, 64, 65, 67])]);
    fusion.note(on(C4, 500));
    watch(fusion, 1033, 3000, () => [LEFT, fingers([59, 60, 62, 64, 65])]);
    expect(out).toEqual([on(C4, 500)]);
  });

  it('ends a note once every fingertip is more than the margin from its key', () => {
    const { fusion, out } = harness({ release: 1, releaseHoldMs: 200, releaseMarginKeys: 1 });
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 1000, () => [LEFT, fingers([60, 62, 64, 65, 67])]);
    fusion.note(on(C4, 500));
    // The whole hand is still next to the key, but its nearest fingertip (on
    // E4) is two white keys away.
    watch(fusion, 1033, 3000, () => [LEFT, fingers([64, 65, 67, 69, 71])]);
    expect(out.length).toBe(2);
    expect(out[1]).toMatchObject({ kind: 'off', midi: C4 });
    expect(out[1].timeMs).toBeGreaterThanOrEqual(1233);
    expect(out[1].timeMs).toBeLessThan(1300);
  });

  it('can follow the fingers that struck the key instead', () => {
    const settings = { release: 1, releaseHoldMs: 200, releaseMarginKeys: 1, releaseFingers: 1 };
    const { fusion, out } = harness(settings);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    // The thumb plays C4 with the index finger on D4 beside it. Then the hand
    // shifts down: the thumb and index finger are now on G3 and A3, and the
    // middle finger hovers over C4.
    watch(fusion, 0, 1000, () => [LEFT, fingers([60, 62, 65, 67, 69])]);
    fusion.note(on(C4, 500));
    watch(fusion, 1033, 3000, () => [LEFT, fingers([55, 57, 60, 62, 64])]);
    expect(out.length).toBe(2);
    expect(out[1]).toMatchObject({ kind: 'off', midi: C4 });
    expect(fusion.stats().endedByHands).toBe(1);
  });

  it('following fingers, keeps the note while one of them stays on the key', () => {
    const settings = { release: 1, releaseHoldMs: 200, releaseMarginKeys: 1, releaseFingers: 1 };
    const { fusion, out } = harness(settings);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 1000, () => [LEFT, fingers([60, 62, 65, 67, 69])]);
    fusion.note(on(C4, 500));
    // The other fingers stretch away; the thumb stays.
    watch(fusion, 1033, 3000, () => [LEFT, fingers([60, 65, 69, 71, 72])]);
    expect(out).toEqual([on(C4, 500)]);
  });

  it('following fingers, keeps the note when the hand that struck it is out of sight', () => {
    const settings = { release: 1, releaseHoldMs: 200, releaseMarginKeys: 1, releaseFingers: 1 };
    const { fusion, out } = harness(settings);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 1000, () => [LEFT, fingers([60, 62, 65, 67, 69])]);
    fusion.note(on(C4, 500));
    // The right hand is lost; a third hand shows up two octaves higher, with
    // the left hand still there: two hands in sight, neither the one that played.
    watch(fusion, 1033, 1500, () => [LEFT, fingers([84, 86, 88, 89, 91])]);
    expect(out).toEqual([on(C4, 500)]);
  });

  it('never fires without pedal information', () => {
    const { fusion, out } = harness(settings);
    watch(fusion, 0, 700, () => [LEFT, handOn(C4)]);
    fusion.note(on(C4, 500));
    watch(fusion, 726, 5000, (t) => [LEFT, glide(C4, C4 + 24, 1000, 1200, t)]);
    expect(out).toEqual([on(C4, 500)]);
  });

  it('is blocked while the pedal is down, and counts the hold from when it comes up', () => {
    const { fusion, out } = harness(settings);
    fusion.pedal({ kind: 'on', timeMs: 400 });
    watch(fusion, 0, 700, () => [LEFT, handOn(C4)]);
    fusion.note(on(C4, 500));
    watch(fusion, 726, 3000, (t) => [LEFT, glide(C4, C4 + 24, 1000, 1200, t)]);
    expect(out).toEqual([on(C4, 500)]);

    fusion.pedal({ kind: 'off', timeMs: 3000 });
    watch(fusion, 3033, 3300, () => [LEFT, handOn(C4 + 24)]);
    expect(out).toEqual([on(C4, 500)]);
    watch(fusion, 3333, 3600, () => [LEFT, handOn(C4 + 24)]);
    expect(out.length).toBe(2);
    expect(out[1]).toMatchObject({ kind: 'off', midi: C4 });
    expect(out[1].timeMs).toBeGreaterThanOrEqual(3400);
  });

  it('holds off while a hand stays near the key', () => {
    const { fusion, out } = harness(settings);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 700, () => [LEFT, handOn(C4)]);
    fusion.note(on(C4, 500));
    // The thumb moves 3 white keys up: the key is still within 4 of the hand.
    watch(fusion, 726, 5000, (t) => [LEFT, glide(C4, C4 + 5, 1000, 1100, t)]);
    expect(out).toEqual([on(C4, 500)]);
  });

  it('holds off unless both hands are in sight', () => {
    const { fusion, out } = harness(settings);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 1000, () => [LEFT, handOn(C4)]);
    fusion.note(on(C4, 500));
    // The right hand drops out of the tracker; it may still be holding the
    // key, however long it stays out of sight.
    watch(fusion, 1033, 4000, () => [LEFT]);
    expect(out).toEqual([on(C4, 500)]);
    // No hands found at all.
    watch(fusion, 4033, 6000, () => []);
    expect(out).toEqual([on(C4, 500)]);
    // Seen again, and not near the key: now it can be ended.
    watch(fusion, 6033, 7000, () => [LEFT, handOn(C4 + 24)]);
    expect(out.length).toBe(2);
    expect(out[1].timeMs).toBeGreaterThanOrEqual(6400);
  });

  it('starts the hold again after a break in the frames', () => {
    const { fusion, out } = harness(settings);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 700, () => [LEFT, handOn(C4)]);
    fusion.note(on(C4, 500));
    watch(fusion, 726, 1300, (t) => [LEFT, glide(C4, C4 + 24, 1000, 1200, t)]);
    // The tracker stalls for a second.
    watch(fusion, 2300, 2500, () => [LEFT, handOn(C4 + 24)]);
    expect(out).toEqual([on(C4, 500)]);
    watch(fusion, 2533, 2800, () => [LEFT, handOn(C4 + 24)]);
    expect(out.length).toBe(2);
  });
});

describe('reset', () => {
  it('ends every note passed on and forgets the rest', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C4, 700));
    fusion.note(on(C4 + 4, 750));
    fusion.note(on(C7, 800)); // dropped
    expect(out.length).toBe(2);

    fusion.reset();
    expect(out.slice(2).map((e) => [e.kind, e.midi])).toEqual([
      ['off', C4],
      ['off', C4 + 4],
    ]);
    expectPaired(out, true);

    // Offs for what was on before the reset mean nothing now.
    fusion.note(off(C4, 1200));
    fusion.note(off(C7, 1200));
    expect(out.length).toBe(4);

    // The hands are forgotten too: with no evidence, a far note passes.
    fusion.note(on(C7, 900));
    expect(out[4]).toEqual(on(C7, 900));
    // The calibration is not: once hands are seen again, the gate works.
    watch(fusion, 2000, 3000, () => [handOn(C4)]);
    fusion.note(on(C7 + 2, 2800));
    expect(out.length).toBe(5);
  });

  it('forgets the pedal', () => {
    const { fusion, out } = harness({ release: 1 });
    fusion.pedal({ kind: 'off', timeMs: 0 });
    fusion.reset();
    watch(fusion, 0, 700, () => [handOn(C4 - 24), handOn(C4)]);
    fusion.note(on(C4, 500));
    watch(fusion, 726, 4000, (t) => [handOn(C4 - 24), glide(C4, C4 + 24, 1000, 1200, t)]);
    expect(out).toEqual([on(C4, 500)]);
  });
});

describe('calibration changes', () => {
  it('forgets hands seen under the old calibration', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.setCalibration({ ...CALIBRATION });
    fusion.note(on(C7, 800));
    expect(out).toEqual([on(C7, 800)]);
  });

  it('treats a degenerate calibration as none', () => {
    const { fusion, out } = harness();
    const p = { x: 5, y: 5 };
    fusion.setCalibration({ ...CALIBRATION, quad: [p, p, p, p] });
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C7, 800));
    expect(out).toEqual([on(C7, 800)]);
  });
});

describe('pairing', () => {
  /** Deterministic pseudo-random numbers. */
  function random(seed: number): () => number {
    let state = seed >>> 0;
    return () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 2 ** 32;
    };
  }

  it('is never broken, whatever arrives in whatever order', () => {
    for (let seed = 1; seed <= 40; seed++) {
      const next = random(seed);
      /** What has been passed on as on; checked as each event comes out. */
      const shown = new Set<number>();
      const broken: string[] = [];
      let ons = 0;
      const fusion = createFusion({
        onNote: (event) => {
          if (event.kind === 'on') {
            if (shown.has(event.midi)) broken.push(`seed ${seed}: on for ${event.midi}, already on`);
            shown.add(event.midi);
            ons++;
          } else if (!shown.delete(event.midi)) {
            broken.push(`seed ${seed}: off for ${event.midi}, not on`);
          }
        },
        settings: {
          release: seed % 2,
          releaseHoldMs: 200,
          breakerMinDropped: 3,
          breakerRatio: seed % 3 === 0 ? 2 : 0.4,
        },
      });
      fusion.setCalibration(CALIBRATION);
      /** What the detector has on: it keeps its own promises. */
      const detectorOn = new Set<number>();
      /** Two hands wandering about, each sometimes lost. */
      const at = [40, 70];
      let t = 0;
      for (let step = 0; step < 1500; step++) {
        t += next() * 30;
        const roll = next();
        if (roll < 0.45) {
          const hands: HandObservation[] = [];
          for (let i = 0; i < at.length; i++) {
            at[i] = Math.min(100, Math.max(24, at[i] + Math.round((next() - 0.5) * 6)));
            if (next() < 0.8) hands.push(handOn(at[i], 0.3 + next() * 0.7));
          }
          // Now and then a frame is late or repeated.
          fusion.handFrame({ timeMs: next() < 0.05 ? t - 100 : t, hands });
        } else if (roll < 0.9) {
          // Mostly near a hand, sometimes anywhere.
          const midi =
            next() < 0.7
              ? Math.min(108, at[next() < 0.5 ? 0 : 1] + Math.floor(next() * 8))
              : 21 + Math.floor(next() * 88);
          if (detectorOn.has(midi)) {
            detectorOn.delete(midi);
            fusion.note(off(midi, t - 160));
          } else {
            detectorOn.add(midi);
            fusion.note(on(midi, t - 160));
          }
        } else if (roll < 0.95) {
          fusion.pedal({ kind: next() < 0.5 ? 'on' : 'off', timeMs: t - 160 });
        } else if (roll < 0.97) {
          fusion.setEnabled(next() < 0.7);
        } else if (roll < 0.985) {
          fusion.setCalibration(next() < 0.8 ? CALIBRATION : null);
        } else if (roll < 0.99) {
          fusion.reset();
          detectorOn.clear();
          expect([...shown], `seed ${seed}: left on by reset`).toEqual([]);
        } else {
          fusion.tick(t);
        }
      }
      // The detector ends everything it has on; then nothing may be left.
      for (const midi of detectorOn) fusion.note(off(midi, t));
      expect([...shown], `seed ${seed}: left on at the end`).toEqual([]);
      expect(broken).toEqual([]);
      const stats = fusion.stats();
      expect(stats.passed).toBe(ons);
      // The run must have exercised the gate, not just passed everything.
      if (seed === 1) {
        expect(stats.suppressed).toBeGreaterThan(0);
        expect(stats.passed - stats.unchecked).toBeGreaterThan(0);
      }
    }
  });
});

const strict = { requireHands: 1, gateMinHands: 1, release: 1, releaseMinHands: 1 };

describe('optional strict mode', () => {
  it('drops a note when the tracker is running but finding no hands', () => {
    const { fusion, out } = shipped(strict);
    watch(fusion, 0, 1000, () => []);
    fusion.note(on(C7, 800));
    expect(out).toEqual([]);
    expect(fusion.stats().suppressed).toBe(1);
  });

  it('brings that note back when a hand turns up by its key', () => {
    const { fusion, out } = shipped(strict);
    watch(fusion, 0, 1000, () => []);
    fusion.note(on(C4, 800));
    watch(fusion, 1033, 1200, () => [handOn(C4)]);
    expect(out).toEqual([on(C4, 800)]);
  });

  it('still passes notes when the tracker is not running at all', () => {
    const { fusion, out } = shipped(strict);
    fusion.note(on(C7, 800));
    expect(out).toEqual([on(C7, 800)]);
  });

  it('ends a note once its finger is off the key with the pedal up, one hand in sight', () => {
    const { fusion, out } = shipped(strict);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 700, () => [handOn(C4)]);
    fusion.note(on(C4, 500));
    watch(fusion, 733, 3000, (t) => [glide(C4, C4 + 24, 1000, 1200, t)]);
    expect(out.length).toBe(2);
    expect(out[1]).toMatchObject({ kind: 'off', midi: C4 });
  });

  it('keeps the note while the pedal is down', () => {
    const { fusion, out } = shipped(strict);
    fusion.pedal({ kind: 'on', timeMs: 0 });
    watch(fusion, 0, 700, () => [handOn(C4)]);
    fusion.note(on(C4, 500));
    watch(fusion, 733, 3000, (t) => [glide(C4, C4 + 24, 1000, 1200, t)]);
    expect(out).toEqual([on(C4, 500)]);
  });
});

describe('corrections from the second-pass detector', () => {
  const retract = (midi: number, timeMs: number): NoteEvent => ({ kind: 'retract', midi, timeMs });
  /** How late a correction typically comes, ms. */
  const LATE = 1800;

  it('keeps enough hand history to judge a note-on that comes that late', () => {
    const reach = 2500 + DEFAULT_FUSION_SETTINGS.windowBeforeMs + DEFAULT_FUSION_SETTINGS.noteDelayMs;
    expect(DEFAULT_FUSION_SETTINGS.historyMs).toBeGreaterThanOrEqual(reach);
  });

  it('passes on the retract of a note still sounding, and nothing for it after', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C4 + 2, 800));
    fusion.note(retract(C4 + 2, 800));
    fusion.note(off(C4 + 2, 1000));
    expect(out).toEqual([on(C4 + 2, 800), retract(C4 + 2, 800)]);
    expect(fusion.stats()).toMatchObject({ passed: 1, retracted: 1 });
    // The key is free again.
    fusion.note(on(C4 + 2, 1100));
    expect(out[2]).toEqual(on(C4 + 2, 1100));
  });

  it('passes on the retract of a note that has already ended', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C4 + 2, 800));
    fusion.note(off(C4 + 2, 900));
    fusion.note(retract(C4 + 2, 800));
    expect(out).toEqual([on(C4 + 2, 800), off(C4 + 2, 900), retract(C4 + 2, 800)]);
  });

  it('passes on the retract of a note the hands ended', () => {
    const { fusion, out } = shipped(strict);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 700, () => [handOn(C4)]);
    fusion.note(on(C4, 500));
    watch(fusion, 733, 3000, (t) => [glide(C4, C4 + 24, 1000, 1200, t)]);
    expect(out[1]).toMatchObject({ kind: 'off', midi: C4 });
    fusion.note(retract(C4, 500));
    expect(out[2]).toEqual(retract(C4, 500));
  });

  it('only forgets a note the gate dropped, and its off is not waited for', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C7, 800));
    fusion.note(retract(C7, 800));
    // A hand turning up by the key does not bring the retracted note back.
    watch(fusion, 1033, 1300, () => [handOn(C4), handOn(C7 - 2)]);
    expect(out).toEqual([]);
    expect(fusion.stats()).toMatchObject({ passed: 0, retracted: 0 });
    // The next note on that key is judged on its own.
    fusion.note(on(C7, 1250));
    expect(out).toEqual([on(C7, 1250)]);
  });

  it('passes on the retract of a note sounding for longer than it remembers notes', () => {
    const { fusion, out } = harness();
    fusion.note(on(C4, 0));
    for (let i = 1; i <= 50; i++) {
      fusion.note(on(C4 + 1, i * 1000));
      fusion.note(off(C4 + 1, i * 1000 + 500));
    }
    fusion.note(retract(C4, 0));
    expect(out[out.length - 1]).toEqual(retract(C4, 0));
  });

  it('takes an on after its retract, at the same time, as a new note (a split)', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 3000, () => [handOn(C4)]);
    const events = [on(C4, 1000), off(C4, 2280), retract(C4, 1000), on(C4, 1000), off(C4, 1800), on(C4, 1800), off(C4, 2312)];
    for (const event of events) fusion.note(event);
    expect(out).toEqual(events);
    fusion.note(retract(C4, 1800));
    expect(out[out.length - 1]).toEqual(retract(C4, 1800));
  });

  it('ignores a retract for a note it never had, or with another time', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4)]);
    fusion.note(on(C4, 800));
    fusion.note(retract(C4, 700));
    fusion.note(retract(C4 + 1, 800));
    fusion.note(off(C4, 900));
    expect(out).toEqual([on(C4, 800), off(C4, 900)]);
    expect(fusion.stats().retracted).toBe(0);
  });

  it('a retract after a note was brought back takes the drawn note', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 1000, () => [handOn(C4 - 24)]);
    fusion.note(on(C4 + 12, 1000));
    watch(fusion, 1033, 1400, () => [handOn(C4 - 24), handOn(C4 + 10)]);
    expect(out).toEqual([on(C4 + 12, 1000)]);
    fusion.note(retract(C4 + 12, 1000));
    expect(out).toEqual([on(C4 + 12, 1000), retract(C4 + 12, 1000)]);
  });

  it('judges a late note-on by the hands at its own time, not now', () => {
    // A hand sat on C4 until 1300 ms, then moved two octaves up.
    const where = (t: number) => [glide(C4, C4 + 24, 1300, 1600, t)];
    const { fusion, out } = harness();
    watch(fusion, 0, 800 + LATE, where);
    // Notes from 800 ms, reported 1.8 s late: one under where the hand was then,
    // one under where it is now.
    fusion.note(on(C4 + 2, 800));
    fusion.note(on(C4 + 26, 800));
    expect(out).toEqual([on(C4 + 2, 800)]);
    // Its off comes, dated in the past too.
    fusion.note(off(C4 + 2, 950));
    fusion.note(off(C4 + 26, 950));
    expect(out).toEqual([on(C4 + 2, 800), off(C4 + 2, 950)]);
  });

  it('ends a live note at an off dated in the past', () => {
    const { fusion, out } = harness();
    watch(fusion, 0, 3000, () => [handOn(C4)]);
    fusion.note(on(C4, 800));
    fusion.note(off(C4, 1200));
    expect(out).toEqual([on(C4, 800), off(C4, 1200)]);
  });

  it('keeps pairing unbroken with retracts mixed in', () => {
    let state = 3;
    const next = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 2 ** 32;
    };
    const shown = new Map<number, number>();
    const drawn = new Set<string>();
    const broken: string[] = [];
    const fusion = createFusion({
      onNote: (event) => {
        const key = `${event.midi}@${event.timeMs}`;
        if (event.kind === 'on') {
          if (shown.has(event.midi)) broken.push(`on for ${event.midi}, already on`);
          shown.set(event.midi, event.timeMs);
          drawn.add(key);
        } else if (event.kind === 'off') {
          if (!shown.delete(event.midi)) broken.push(`off for ${event.midi}, not on`);
        } else {
          if (!drawn.delete(key)) broken.push(`retract for ${key}, never drawn`);
          if (shown.get(event.midi) === event.timeMs) shown.delete(event.midi);
        }
      },
      settings: { release: 1, releaseHoldMs: 200 },
    });
    fusion.setCalibration(CALIBRATION);
    fusion.pedal({ kind: 'off', timeMs: 0 });
    const detectorOn = new Map<number, number>();
    const sent: { midi: number; timeMs: number }[] = [];
    const at = [40, 70];
    let t = 0;
    for (let step = 0; step < 3000; step++) {
      t += next() * 30;
      const roll = next();
      if (roll < 0.45) {
        const hands: HandObservation[] = [];
        for (let i = 0; i < at.length; i++) {
          at[i] = Math.min(100, Math.max(24, at[i] + Math.round((next() - 0.5) * 6)));
          if (next() < 0.8) hands.push(handOn(at[i]));
        }
        fusion.handFrame({ timeMs: t, hands });
      } else if (roll < 0.85) {
        const midi = Math.min(108, at[next() < 0.5 ? 0 : 1] + Math.floor(next() * 10));
        const timeMs = t - (next() < 0.2 ? LATE : 160);
        if (detectorOn.has(midi)) {
          detectorOn.delete(midi);
          fusion.note(off(midi, Math.max(timeMs, detectorOn.get(midi) ?? -Infinity)));
        } else {
          detectorOn.set(midi, timeMs);
          sent.push({ midi, timeMs });
          fusion.note(on(midi, timeMs));
        }
      } else if (sent.length > 0) {
        const pick = sent.splice(Math.floor(next() * sent.length), 1)[0];
        if (detectorOn.get(pick.midi) === pick.timeMs) detectorOn.delete(pick.midi);
        fusion.note(retract(pick.midi, pick.timeMs));
      }
    }
    for (const midi of detectorOn.keys()) fusion.note(off(midi, t));
    expect(broken).toEqual([]);
    expect([...shown.keys()]).toEqual([]);
    expect(fusion.stats().retracted).toBeGreaterThan(0);
  });
});

describe('audio-first defaults', () => {
  const twoHands = () => [handOn(48), handOn(C4)];

  it('immediately passes short strikes through dropouts and partially hidden hands', () => {
    for (const hands of [[], [handOn(48)], [handOn(48), handOn(60, 0.2)]]) {
      const { fusion, out } = shipped();
      watch(fusion, 0, 850, twoHands);
      watch(fusion, 870, 1000, () => hands);
      fusion.note(on(C7, 950));
      expect(out).toEqual([on(C7, 950)]);
      fusion.note(off(C7, 1014));
      watch(fusion, 1030, 1300, () => [handOn(C7)]);
      expect(out).toEqual([on(C7, 950), off(C7, 1014)]);
    }
  });

  it('rejects a distant pitch when both hands are clearly visible', () => {
    const { fusion, out } = shipped();
    watch(fusion, 0, 1000, twoHands);
    fusion.note(on(C7, 950));
    fusion.note(on(C4, 950));
    expect(out).toEqual([on(C4, 950)]);
  });

  it('ignores horizontal coincidence well beyond the front of the keys', () => {
    const lap = handOn(C4);
    for (const p of lap.landmarks) p.y = 290;
    expect(handExtent(invert(homographyFromQuad(CALIBRATION.quad)), lap)).toBeNull();
  });

  it('preserves attacks and releases from the side even with two detections', () => {
    const { fusion, out } = shipped({ release: 1 });
    fusion.setCalibration({
      ...CALIBRATION,
      videoWidth: 1920,
      videoHeight: 1080,
      quad: [{ x: 986, y: 706 }, { x: 1757, y: 931 }, { x: 1457, y: 991 }, { x: 899, y: 730 }],
    });
    const near = hand(1210, 1260);
    for (const p of near.landmarks) p.y = 818;
    const far = hand(1400, 1450);
    for (const p of far.landmarks) p.y = 888;
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 1000, () => [near, far]);
    fusion.note(on(21, 950));
    watch(fusion, 1033, 2500, () => [near, far]);
    fusion.note(off(21, 2500));
    expect(out).toEqual([on(21, 950), off(21, 2500)]);
  });

  it('does not take availability alone as evidence of pedal-up', () => {
    const { fusion, out } = shipped({ release: 1 });
    fusion.setPedalAvailable(true);
    watch(fusion, 0, 1000, twoHands);
    fusion.note(on(C4, 950));
    watch(fusion, 1033, 2200, () => [handOn(48), handOn(69)]);
    expect(out).toEqual([on(C4, 950)]);
  });

  it('waits for the slower pedal and never ends a future note before its onset', () => {
    const { fusion, out } = shipped({ release: 1, gate: 0 });
    fusion.pedal({ kind: 'off', timeMs: 0 });
    watch(fusion, 0, 1000, twoHands);
    fusion.note(on(C4, 950));
    fusion.note(on(63, 1900));
    watch(fusion, 1033, 1400, () => [handOn(48), handOn(69)]);
    fusion.pedal({ kind: 'on', timeMs: 960 });
    watch(fusion, 1433, 2500, () => [handOn(48), handOn(69)]);
    fusion.note(off(C4, 2400));
    fusion.note(off(63, 2400));
    expect(out).toEqual([on(C4, 950), on(63, 1900), off(C4, 2400), off(63, 2400)]);
  });

  it('cannot rescue C4 by extrapolating from C8 six hundred ms later', () => {
    const { fusion, out } = shipped(strict);
    watch(fusion, 0, 1000, () => []);
    fusion.note(on(C4, 1000));
    watch(fusion, 1640, 1760, () => [handOn(106)]);
    expect(out).toEqual([]);
  });
});

describe('sustain from continuing audio after a visible departure', () => {
  function chord(settings: Partial<FusionSettings> = {}, second = 64) {
    const out: NoteEvent[] = [];
    const sustain: { kind: string; timeMs: number }[] = [];
    const fusion = createFusion({
      onNote: (event) => out.push(event),
      onSustain: (event) => sustain.push(event),
      settings,
    });
    fusion.setCalibration(CALIBRATION);
    watch(fusion, 0, 1000, () => [handOn(48), fingers([60, 62, 64, 67, second])]);
    fusion.note(on(C4, 950));
    fusion.note(on(second, 950));
    return { fusion, out, sustain };
  }

  const departed = () => [handOn(48), handOn(70)];

  it('uses two still sounding notes without changing their durations', () => {
    const { fusion, out, sustain } = chord();
    watch(fusion, 1033, 1250, departed);
    expect(sustain).toEqual([]);
    watch(fusion, 1265, 1500, departed);
    expect(sustain.map((e) => e.kind)).toEqual(['on']);
    fusion.note(off(C4, 1530));
    fusion.note(off(64, 1550));
    expect(sustain.map((e) => e.kind)).toEqual(['on', 'off']);
    expect(out).toEqual([on(C4, 950), on(64, 950), off(C4, 1530), off(64, 1550)]);
  });

  it('merges a later backdated pedal confirmation without pulsing twice', () => {
    const { fusion, sustain } = chord();
    watch(fusion, 1033, 1430, departed);
    expect(sustain).toHaveLength(1);
    fusion.pedal({ kind: 'on', timeMs: 1000 });
    watch(fusion, 1460, 2000, () => []);
    expect(sustain).toHaveLength(1);
    fusion.pedal({ kind: 'off', timeMs: 1780 });
    expect(sustain.map((e) => e.kind)).toEqual(['on', 'off']);
    expect(sustain[1].timeMs).toBe(1780);
  });

  it('forgets a previous server pedal when unavailable and expires stale visual evidence', () => {
    const { fusion, sustain } = chord();
    watch(fusion, 1033, 1430, departed);
    fusion.tick(2000);
    fusion.pedal({ kind: 'on', timeMs: 2100 });
    fusion.setPedalAvailable(false);
    expect(sustain.map((e) => e.kind)).toEqual(['on', 'off', 'on', 'off']);
  });

  it('ignores occlusion, one lingering pitch, adjacent notes and overtones', () => {
    const hidden = chord();
    watch(hidden.fusion, 1033, 2000, () => [handOn(48)]);
    expect(hidden.sustain).toEqual([]);

    const brief = chord();
    brief.fusion.note(off(64, 1070));
    watch(brief.fusion, 1033, 2000, departed);
    expect(brief.sustain).toEqual([]);

    for (const second of [61, 62, 72, 79]) {
      const { fusion, sustain } = chord({}, second);
      watch(fusion, 1033, 2000, () => [handOn(48), handOn(89)]);
      expect(sustain).toEqual([]);
    }
  });

  it('passes audio pedal changes through even with hand evidence disabled', () => {
    const { fusion, sustain } = chord({ inferSustain: 0 });
    watch(fusion, 1033, 2000, departed);
    expect(sustain).toEqual([]);
    fusion.pedal({ kind: 'on', timeMs: 1800 });
    fusion.pedal({ kind: 'off', timeMs: 2200 });
    expect(sustain).toEqual([{ kind: 'on', timeMs: 1800 }, { kind: 'off', timeMs: 2200 }]);
  });
});

describe('early audio releases under a stationary fingertip', () => {
  const held = () => [fingers([60, 62, 64, 65, 67])];

  function earlyOff() {
    const { fusion, out } = shipped();
    watch(fusion, 0, 200, held);
    expect(out).toEqual([]);
    fusion.note(on(C4, 0));
    fusion.note(off(C4, 64));
    expect(out).toEqual([on(C4, 0)]);
    return { fusion, out };
  }

  it('bridges a short cut only while the same finger stays visible', () => {
    const { fusion, out } = earlyOff();
    watch(fusion, 230, 300, held);
    expect(out).toHaveLength(1);
    fusion.handFrame({ timeMs: 330, hands: [] });
    expect(out).toEqual([on(C4, 0), off(C4, 330)]);
  });

  it('ends on tracker stall and caps even uninterrupted contact', () => {
    const stalled = earlyOff();
    stalled.fusion.tick(360);
    expect(stalled.out[1]).toEqual(off(C4, 360));
    const still = earlyOff();
    watch(still.fusion, 230, 1000, held);
    expect(still.out[1]).toEqual(off(C4, 64 + DEFAULT_FUSION_SETTINGS.contactHoldMs));
  });

  it('passes a restrike immediately and respects a correction during the hold', () => {
    const { fusion, out } = earlyOff();
    fusion.note(on(C4, 250));
    expect(out).toEqual([on(C4, 0), off(C4, 250), on(C4, 250)]);
    const corrected = earlyOff();
    corrected.fusion.note({ kind: 'retract', midi: C4, timeMs: 0 });
    corrected.fusion.tick(1000);
    expect(corrected.out.map(e => e.kind)).toEqual(['on', 'retract']);
  });

  it('leaves ordinary releases and low-confidence detections alone', () => {
    for (const [score, end] of [[0.3, 64], [1, 200]]) {
      const { fusion, out } = shipped();
      watch(fusion, 0, 200, () => [fingers([60, 62, 64, 65, 67], score)]);
      fusion.note(on(C4, 0));
      fusion.note(off(C4, end));
      expect(out).toEqual([on(C4, 0), off(C4, end)]);
    }
  });
});

it('allows for projected key depth in a diagonal view while still vetoing distant notes', () => {
  const { fusion, out } = shipped();
  fusion.setCalibration({
    ...CALIBRATION,
    quad: [{ x: 40, y: 100 }, { x: 560, y: 100 }, { x: 520, y: 200 }, { x: 0, y: 200 }],
  });
  watch(fusion, 0, 200, () => [handOn(48), handOn(60)]);
  fusion.note(on(72, 180));
  fusion.note(on(96, 180));
  expect(out).toEqual([on(72, 180)]);
  expect(fusion.stats().suppressed).toBe(1);
});
