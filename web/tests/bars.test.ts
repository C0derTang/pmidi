import { describe, expect, it } from 'vitest';
import {
  BLACK_BAR_WIDTH,
  WHITE_BAR_WIDTH,
  FLOATS_PER_BAR,
  computeKeyFrames,
  createBarModel,
  type BarModel,
} from '../src/render/barModel';
import {
  homographyFromQuad,
  pixelsPerMetreAt,
  project,
  type Calibration,
  type Quad,
} from '../src/keyboard/homography';
import {
  KEYBOARD_WIDTH_M,
  NUM_WHITE_KEYS,
  WHITE_KEY_LENGTH_M,
  keyFor,
} from '../src/keyboard/layout';

const CONFIG = { riseSpeedMps: 0.12, fadeHeightM: 0.55, barDepthM: 0.02 };
/** Time for a point on a bar to climb the whole fade height. */
const FADE_MS = (CONFIG.fadeHeightM / CONFIG.riseSpeedMps) * 1000;

/** Straight-on keyboard, exactly 1000 px per metre along the back edge. */
const FLAT_QUAD: Quad = [
  { x: 100, y: 800 },
  { x: 100 + KEYBOARD_WIDTH_M * 1000, y: 800 },
  { x: 100 + KEYBOARD_WIDTH_M * 1000, y: 950 },
  { x: 100, y: 950 },
];

/** Seen from the left end: near keys large, far keys small, back edge tilted. */
const PERSPECTIVE_QUAD: Quad = [
  { x: 250, y: 470 },
  { x: 1130, y: 330 },
  { x: 1215, y: 392 },
  { x: 120, y: 640 },
];

function calibrationFor(quad: Quad, up = { x: 0, y: -1 }): Calibration {
  return { quad, up, videoWidth: 1920, videoHeight: 1080 };
}

function modelWith(quad: Quad = FLAT_QUAD): BarModel {
  const model = createBarModel(CONFIG);
  model.setCalibration(calibrationFor(quad));
  return model;
}

function keyCentreU(midi: number): number {
  const key = keyFor(midi)!;
  return (key.u0 + key.u1) / 2;
}

describe('bar lifecycle', () => {
  it('grows from the key while the note is held', () => {
    const model = modelWith();
    model.noteOn(60, 1000);
    expect(model.count()).toBe(1);

    const [start] = model.snapshot(1000);
    expect(start).toMatchObject({ midi: 60, held: true, bottomM: 0, topM: 0 });

    const [later] = model.snapshot(1500);
    expect(later.bottomM).toBe(0);
    expect(later.topM).toBeCloseTo(0.06, 9);

    const [evenLater] = model.snapshot(3000);
    expect(evenLater.bottomM).toBe(0);
    expect(evenLater.topM).toBeCloseTo(0.24, 9);
    expect(evenLater.held).toBe(true);
  });

  it('keeps its length after release and rises as a whole', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.noteOff(60, 1000);
    const length = 0.12;
    for (const now of [1000, 1250, 2000, 4000]) {
      const [bar] = model.snapshot(now);
      expect(bar.topM - bar.bottomM).toBeCloseTo(length, 9);
      expect(bar.bottomM).toBeCloseTo(((now - 1000) / 1000) * CONFIG.riseSpeedMps, 9);
    }
    expect(model.snapshot(1000)[0].held).toBe(true);
    expect(model.snapshot(1001)[0].held).toBe(false);
  });

  it('starts partly risen when the note time is in the past', () => {
    const model = modelWith();
    const now = 50_000;
    model.noteOn(64, now - 250); // heard a quarter of a second ago
    const [bar] = model.snapshot(now);
    expect(bar.bottomM).toBe(0);
    expect(bar.topM).toBeCloseTo(0.03, 9);
  });

  it('a whole note in the past appears already detached', () => {
    const model = modelWith();
    const now = 50_000;
    model.noteOn(64, now - 900);
    model.noteOff(64, now - 400);
    const [bar] = model.snapshot(now);
    expect(bar.held).toBe(false);
    expect(bar.bottomM).toBeCloseTo(0.048, 9);
    expect(bar.topM).toBeCloseTo(0.108, 9);
  });

  it('waits for a note time in the future', () => {
    const model = modelWith();
    const out = new Float32Array(4 * FLOATS_PER_BAR);
    model.noteOn(64, 1200);
    expect(model.count()).toBe(1); // alive, though not yet visible
    model.advance(1000);
    expect(model.count()).toBe(1);
    expect(model.snapshot(1000)).toEqual([]);
    expect(model.pack(1000, out)).toBe(0);
    expect(model.snapshot(1199.9)).toEqual([]);

    expect(model.pack(1200, out)).toBe(1);
    const [bar] = model.snapshot(1300);
    expect(bar.topM).toBeCloseTo(0.012, 9);
  });

  it('keeps growing until a note-off time that is still in the future', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.noteOff(60, 2000);
    const [before] = model.snapshot(1500);
    expect(before.held).toBe(true);
    expect(before.bottomM).toBe(0);
    expect(before.topM).toBeCloseTo(0.18, 9);
    const [after] = model.snapshot(2500);
    expect(after.held).toBe(false);
    expect(after.bottomM).toBeCloseTo(0.06, 9);
    expect(after.topM).toBeCloseTo(0.3, 9);
  });

  it('note-on for a held key ends the old bar there and starts a new one', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.noteOn(60, 500);
    expect(model.count()).toBe(2);

    const bars = model.snapshot(1500);
    expect(bars).toHaveLength(2);
    const [older, newer] = bars;
    // Old bar: 0.5 s long, released one second ago.
    expect(older.held).toBe(false);
    expect(older.bottomM).toBeCloseTo(0.12, 9);
    expect(older.topM).toBeCloseTo(0.18, 9);
    // New bar: held for one second, on the key, touching the old one.
    expect(newer.held).toBe(true);
    expect(newer.bottomM).toBe(0);
    expect(newer.topM).toBeCloseTo(0.12, 9);

    // The note-off belongs to the new bar only.
    model.noteOff(60, 1500);
    model.noteOff(60, 1600);
    const after = model.snapshot(2500);
    expect(after[0].topM - after[0].bottomM).toBeCloseTo(0.06, 9);
    expect(after[1].topM - after[1].bottomM).toBeCloseTo(0.12, 9);
  });

  it('removes a bar once its bottom has passed the fade height', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.noteOff(60, 1000);

    model.advance(1000 + FADE_MS - 1);
    expect(model.count()).toBe(1);
    expect(model.snapshot(1000 + FADE_MS - 1)).toHaveLength(1);

    model.advance(1000 + FADE_MS);
    expect(model.count()).toBe(0);
    expect(model.snapshot(1000 + FADE_MS)).toEqual([]);
  });

  it('a note that ended long ago never shows', () => {
    const model = modelWith();
    const now = 100_000;
    model.noteOn(60, now - FADE_MS - 2000);
    model.noteOff(60, now - FADE_MS - 1000);
    expect(model.snapshot(now)).toEqual([]);
    model.advance(now);
    expect(model.count()).toBe(0);
  });

  it('never removes a bar that is still held', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.advance(60 * 60 * 1000);
    expect(model.count()).toBe(1);
    // It is drawn no taller than the fade height.
    const out = new Float32Array(FLOATS_PER_BAR);
    expect(model.pack(60 * 60 * 1000, out)).toBe(1);
    expect(out[4]).toBe(0);
    expect(out[5]).toBeCloseTo(CONFIG.fadeHeightM * 1000, 3);
    expect(out[6]).toBeCloseTo(CONFIG.fadeHeightM * 1000, 3);
  });

  it('time can be advanced in any step size with the same result', () => {
    const a = modelWith();
    const b = modelWith();
    for (const model of [a, b]) {
      model.noteOn(60, 100);
      model.noteOff(60, 900);
      model.noteOn(72, 400);
    }
    for (let now = 0; now <= 3000; now += 7) a.advance(now);
    b.advance(3000);
    expect(a.snapshot(3000)).toEqual(b.snapshot(3000));
  });
});

describe('ignored and unusual input', () => {
  it('ignores note-off for a key with no held bar', () => {
    const model = modelWith();
    model.noteOff(60, 100);
    expect(model.count()).toBe(0);

    model.noteOn(60, 0);
    model.noteOff(61, 100); // a different key
    expect(model.snapshot(1000)[0].held).toBe(true);

    model.noteOff(60, 500);
    model.noteOff(60, 800); // already released: must not move the release
    const [bar] = model.snapshot(1000);
    expect(bar.bottomM).toBeCloseTo(0.06, 9);
  });

  it('ignores keys outside A0..C8 and nonsense values', () => {
    const model = modelWith();
    for (const midi of [20, 109, -1, 0, 60.5, NaN, Infinity]) {
      model.noteOn(midi, 0);
      model.noteOff(midi, 10);
    }
    model.noteOn(60, NaN);
    model.noteOn(60, Infinity);
    expect(model.count()).toBe(0);

    model.noteOn(21, 0);
    model.noteOn(108, 0);
    expect(model.count()).toBe(2);
    model.noteOff(21, NaN);
    expect(model.snapshot(1000).every((bar) => bar.held)).toBe(true);
  });

  it('drops a bar whose note-off is not after its note-on', () => {
    const model = modelWith();
    model.noteOn(60, 1000);
    model.noteOff(60, 1000);
    expect(model.count()).toBe(0);

    model.noteOn(60, 1000);
    model.noteOff(60, 400);
    expect(model.count()).toBe(0);

    // Likewise a re-trigger timed before the bar it replaces.
    model.noteOn(60, 1000);
    model.noteOn(60, 900);
    expect(model.count()).toBe(1);
    expect(model.snapshot(1000)[0].topM).toBeCloseTo(0.012, 9);
  });

  it('ignores notes while there is no calibration', () => {
    const model = createBarModel(CONFIG);
    expect(model.hasCalibration()).toBe(false);
    model.noteOn(60, 0);
    model.noteOff(60, 100);
    expect(model.count()).toBe(0);
    expect(model.pack(50, new Float32Array(FLOATS_PER_BAR))).toBe(0);
    expect(model.keyFrame(60)).toBeUndefined();
  });

  it('clear and a null calibration remove everything', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.noteOn(62, 0);
    model.noteOff(62, 100);
    model.clear();
    expect(model.count()).toBe(0);
    // The key is no longer held either: this must not resurrect anything.
    model.noteOff(60, 200);
    expect(model.count()).toBe(0);
    expect(model.hasCalibration()).toBe(true);

    model.noteOn(60, 300);
    model.setCalibration(null);
    expect(model.count()).toBe(0);
    expect(model.hasCalibration()).toBe(false);
  });

  it('keeps bars through a change of calibration and moves them', () => {
    const model = modelWith(FLAT_QUAD);
    model.noteOn(60, 0);
    model.noteOn(64, 0);
    model.noteOff(64, 500);
    const out = new Float32Array(2 * FLOATS_PER_BAR);
    model.pack(1000, out);
    const before = Array.from(out);

    expect(() => model.setCalibration(calibrationFor(PERSPECTIVE_QUAD))).not.toThrow();
    expect(model.count()).toBe(2);
    expect(model.pack(1000, out)).toBe(2);
    expect(Array.from(out)).not.toEqual(before);
    expect(out[0]).toBeCloseTo(model.keyFrame(60)!.cx, 3);

    // Same heights in metres as before, on the new geometry.
    const [held, released] = model.snapshot(1000);
    expect(held.topM).toBeCloseTo(0.12, 9);
    expect(released.bottomM).toBeCloseTo(0.06, 9);
  });

  it('treats an unusable calibration as none, without throwing', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    const point = { x: 5, y: 5 };
    expect(() => model.setCalibration(calibrationFor([point, point, point, point]))).not.toThrow();
    expect(model.hasCalibration()).toBe(false);
    expect(model.count()).toBe(0);

    const nan = { x: NaN, y: 0 };
    expect(computeKeyFrames(calibrationFor([nan, point, point, point]), 0.02)).toBeNull();
  });
});

describe('geometry', () => {
  it('centres each bar on the back edge of its key', () => {
    const model = modelWith(FLAT_QUAD);
    const m = homographyFromQuad(FLAT_QUAD);
    const whiteWidthPx = 1000 * (KEYBOARD_WIDTH_M / NUM_WHITE_KEYS);
    for (const midi of [21, 60, 61, 108]) {
      const frame = model.keyFrame(midi)!;
      const centre = project(m, keyCentreU(midi), 0);
      expect(frame.cx).toBeCloseTo(centre.x, 6);
      expect(frame.cy).toBeCloseTo(800, 6);
      expect(frame.slope).toBeCloseTo(0, 9);
      expect(frame.pxPerM).toBeCloseTo(1000, 6);
    }
    // Both widths are relative to the white key pitch.
    const white = model.keyFrame(60)!;
    expect(white.halfWidth * 2).toBeCloseTo(whiteWidthPx * WHITE_BAR_WIDTH, 6);
    const black = model.keyFrame(61)!;
    expect(black.halfWidth * 2).toBeCloseTo(whiteWidthPx * BLACK_BAR_WIDTH, 6);
    expect(black.halfWidth).toBeLessThan(white.halfWidth);
    // C#4 sits on the line between C4 and D4.
    const c4 = keyFor(60)!;
    expect(black.cx).toBeCloseTo(project(m, c4.u1, 0).x, 6);
  });

  it('converts metres to pixels separately for each key', () => {
    const model = modelWith(PERSPECTIVE_QUAD);
    const m = homographyFromQuad(PERSPECTIVE_QUAD);
    model.noteOn(21, 0);
    model.noteOn(60, 0);
    model.noteOn(108, 0);
    const bars = model.snapshot(2000);
    const scale = (midi: number): number => pixelsPerMetreAt(m, keyCentreU(midi));

    for (const bar of bars) {
      expect(bar.topM).toBeCloseTo(0.24, 9); // same real height everywhere
      expect(bar.topPx).toBeCloseTo(0.24 * scale(bar.midi), 6);
    }
    // ... which is more pixels for near keys than for far ones.
    expect(scale(21)).toBeGreaterThan(scale(60));
    expect(scale(60)).toBeGreaterThan(scale(108));
    expect(bars[0].topPx).toBeGreaterThan(bars[2].topPx * 1.5);

    // Rise speed in pixels per second is the metre speed times that scale.
    const later = model.snapshot(3000);
    expect(later[0].topPx - bars[0].topPx).toBeCloseTo(CONFIG.riseSpeedMps * scale(21), 6);
    expect(later[2].topPx - bars[2].topPx).toBeCloseTo(CONFIG.riseSpeedMps * scale(108), 6);
  });

  it('packs position, span and fade height in pixels', () => {
    const model = modelWith(PERSPECTIVE_QUAD);
    model.noteOn(45, 0);
    model.noteOff(45, 1000);
    model.noteOn(70, 5000); // not yet visible at 2000
    const out = new Float32Array(2 * FLOATS_PER_BAR).fill(-1);
    expect(model.pack(2000, out)).toBe(1);
    const frame = model.keyFrame(45)!;
    expect(out[0]).toBeCloseTo(frame.cx, 3);
    expect(out[1]).toBeCloseTo(frame.cy, 3);
    expect(out[2]).toBeCloseTo(frame.halfWidth, 4);
    expect(out[3]).toBeCloseTo(frame.slope, 6);
    expect(out[4]).toBeCloseTo(0.12 * frame.pxPerM, 3);
    expect(out[5]).toBeCloseTo(0.24 * frame.pxPerM, 3);
    expect(out[6]).toBeCloseTo(CONFIG.fadeHeightM * frame.pxPerM, 3);
    expect(out[7]).toBeCloseTo(frame.pxPerM, 3);
    expect(out[8]).toBeCloseTo(frame.depthX, 4);
    expect(out[9]).toBeCloseTo(frame.depthY, 4);
    expect(out[FLOATS_PER_BAR]).toBe(-1); // nothing written past the last bar
  });

  it('sends a zero-height start and constant-speed edges to both renderers', () => {
    const model = modelWith(); // 1000 px per metre
    const out = new Float32Array(FLOATS_PER_BAR);
    model.noteOn(60, 1000);
    model.noteOff(60, 1150);
    for (const recorded of [false, true]) {
      for (const age of [0, 1, 1000 / 60, 1000 / 30, 50, 100, 150, 166, 200, 230, 400]) {
        expect(model.pack(1000 + age, out, recorded)).toBe(1);
        expect(out[5]).toBeCloseTo(0.12 * age, 4);
        expect(out[4]).toBeCloseTo(0.12 * Math.max(0, age - 150), 4);
      }
    }
  });

  it('preserves tap length and the real gap before a repeated key', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.noteOff(60, 10);
    model.noteOn(60, 100);
    const out = new Float32Array(2 * FLOATS_PER_BAR);
    for (const t of [100, 133, 250, 500]) {
      expect(model.pack(t, out)).toBe(2);
      expect(out[5] - out[4]).toBeCloseTo(1.2, 4);
      expect(out[4] - out[FLOATS_PER_BAR + 5]).toBeCloseTo(10.8, 4);
      expect(out[12]).toBe(0);
      expect(out[FLOATS_PER_BAR + 4]).toBe(0);
    }
  });

  it('separates the treble cluster at the recording angle, including side faces', () => {
    const quad: Quad = [
      { x: 475, y: 307 },
      { x: 1721, y: 862 },
      { x: 1546, y: 977 },
      { x: 318, y: 346 },
    ];
    const frames = computeKeyFrames(calibrationFor(quad), 0.001)!;
    for (const midi of [77, 78, 79]) {
      const a = frames[midi - 21];
      const b = frames[midi - 20];
      const right = a.cx + a.halfWidth + Math.max(0, a.depthX);
      const left = b.cx - b.halfWidth + Math.min(0, b.depthX);
      expect(left - right).toBeGreaterThan(2);
    }
  });

  it('keeps the first strike intact in recordings until the second actually starts', () => {
    const model = modelWith();
    const out = new Float32Array(2 * FLOATS_PER_BAR);
    model.noteOn(60, 0);
    model.noteOn(60, 500);
    expect(model.pack(499, out, true)).toBe(1);
    expect(out[4]).toBe(0);
    expect(model.pack(501, out, true)).toBe(2);
    expect(out[4]).toBe(out[FLOATS_PER_BAR + 5]);
    model.retract(60, 500, 800);
    expect(model.pack(501, out, true)).toBe(1);
    expect(out[4]).toBeLessThan(10);
  });

  it('starts a retrigger at zero without moving the preceding tail', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.noteOn(60, 40);
    const out = new Float32Array(2 * FLOATS_PER_BAR);
    expect(model.pack(39, out)).toBe(1);
    expect(out[11]).toBe(1);
    expect(out[12]).toBe(0);
    expect(model.pack(40, out)).toBe(2);
    expect(out[12]).toBe(1);
    expect(out[FLOATS_PER_BAR + 12]).toBe(0);
    expect(out[11]).toBe(1);
    expect(out[4]).toBe(out[FLOATS_PER_BAR + 5]);
    expect(out[FLOATS_PER_BAR + 11]).toBe(1);
    expect(out[FLOATS_PER_BAR + 4]).toBe(0);
  });

  it('never writes past the end of the buffer it is given', () => {
    const model = modelWith();
    for (let midi = 40; midi < 50; midi++) model.noteOn(midi, 0);
    const out = new Float32Array(3 * FLOATS_PER_BAR);
    expect(model.pack(1000, out)).toBe(3);
  });

  it('follows a tilted back edge', () => {
    const model = modelWith(PERSPECTIVE_QUAD);
    const m = homographyFromQuad(PERSPECTIVE_QUAD);
    const key = keyFor(60)!;
    const inset = (1 - WHITE_BAR_WIDTH) / (2 * NUM_WHITE_KEYS);
    const left = project(m, key.u0 + inset, 0);
    const right = project(m, key.u1 - inset, 0);
    const frame = model.keyFrame(60)!;
    expect(frame.cx).toBeCloseTo((left.x + right.x) / 2, 6);
    expect(frame.cy).toBeCloseTo((left.y + right.y) / 2, 6);
    // Width is measured across the screen, since the bar rises straight up it.
    expect(frame.halfWidth * 2).toBeCloseTo(right.x - left.x, 6);
    // The edge climbs to the right: "up" is -y on screen.
    expect(frame.slope).toBeCloseTo(-(right.y - left.y) / (right.x - left.x), 6);
    expect(frame.slope).toBeGreaterThan(0);
  });

  it('measures everything relative to a rotated up vector', () => {
    const model = createBarModel(CONFIG);
    // Bars rising to the right of the screen, keyboard running down it.
    const quad: Quad = [
      { x: 500, y: 100 },
      { x: 500, y: 100 + KEYBOARD_WIDTH_M * 500 },
      { x: 400, y: 100 + KEYBOARD_WIDTH_M * 500 },
      { x: 400, y: 100 },
    ];
    model.setCalibration(calibrationFor(quad, { x: 3, y: 0 })); // not unit length
    expect(model.up()).toEqual({ x: 1, y: 0 });
    const frame = model.keyFrame(60)!;
    expect(frame.pxPerM).toBeCloseTo(500, 6);
    expect(frame.slope).toBeCloseTo(0, 9);
    expect(frame.halfWidth * 2).toBeCloseTo(
      (500 * KEYBOARD_WIDTH_M * WHITE_BAR_WIDTH) / NUM_WHITE_KEYS,
      6,
    );
    // The slab's far face lies further along `up`, away from the front edge.
    expect(frame.depthX).toBeCloseTo(0, 6);
    expect(frame.depthY).toBeCloseTo((100 * CONFIG.barDepthM) / WHITE_KEY_LENGTH_M, 4);
  });

  it('offsets the slab from the front of the keyboard towards the back', () => {
    // Straight on: keys 150 px long for 0.15 m, so 0.02 m of depth is 20 px
    // straight up the screen.
    const flat = computeKeyFrames(calibrationFor(FLAT_QUAD), 0.02)!;
    expect(flat).toHaveLength(88);
    for (const frame of flat) {
      expect(frame.depthX).toBeCloseTo(0, 6);
      expect(frame.depthY).toBeCloseTo(20, 4);
    }

    // In perspective it follows each key's own edges.
    const m = homographyFromQuad(PERSPECTIVE_QUAD);
    const frames = computeKeyFrames(calibrationFor(PERSPECTIVE_QUAD), 0.02)!;
    for (const midi of [21, 60, 108]) {
      const frame = frames[midi - 21];
      const u = keyCentreU(midi);
      const back = project(m, u, 0);
      const front = project(m, u, 1);
      // Screen vector of the offset: x across, y' up plus the edge's slope.
      const screenX = frame.depthX;
      const screenY = -(frame.depthY + frame.slope * frame.depthX);
      const towardsBack = { x: back.x - front.x, y: back.y - front.y };
      const cross = screenX * towardsBack.y - screenY * towardsBack.x;
      const dot = screenX * towardsBack.x + screenY * towardsBack.y;
      expect(dot).toBeGreaterThan(0);
      // Parallel to the key's edge to within a few degrees (the edge's
      // direction on screen changes a little along its length).
      expect(Math.abs(cross) / dot).toBeLessThan(0.1);
    }
    // Thicker on screen where the keyboard is nearer.
    const size = (midi: number): number =>
      Math.hypot(frames[midi - 21].depthX, frames[midi - 21].depthY);
    expect(size(21)).toBeGreaterThan(size(108));

    // No depth configured, no offset.
    for (const frame of computeKeyFrames(calibrationFor(PERSPECTIVE_QUAD), 0)!) {
      expect(Math.hypot(frame.depthX, frame.depthY)).toBe(0);
    }
  });
});
