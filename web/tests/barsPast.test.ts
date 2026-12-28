/** Faded bars are kept a little longer for recordings. */

import { describe, expect, it } from 'vitest';
import { FLOATS_PER_BAR, computeBackEdge, createBarModel, type BarModel } from '../src/render/barModel';
import { homographyFromQuad, pixelsPerMetreAt, project, type Calibration, type Quad } from '../src/keyboard/homography';
import { KEYBOARD_WIDTH_M } from '../src/keyboard/layout';

const CONFIG = { riseSpeedMps: 0.12, fadeHeightM: 0.55, barDepthM: 0.02 };
const FADE_MS = (CONFIG.fadeHeightM / CONFIG.riseSpeedMps) * 1000;

const FLAT_QUAD: Quad = [
  { x: 100, y: 800 },
  { x: 100 + KEYBOARD_WIDTH_M * 1000, y: 800 },
  { x: 100 + KEYBOARD_WIDTH_M * 1000, y: 950 },
  { x: 100, y: 950 },
];
const PERSPECTIVE_QUAD: Quad = [
  { x: 250, y: 470 },
  { x: 1130, y: 330 },
  { x: 1215, y: 392 },
  { x: 120, y: 640 },
];

function calibrationFor(quad: Quad): Calibration {
  return { quad, up: { x: 0, y: -1 }, videoWidth: 1920, videoHeight: 1080 };
}

function modelWith(quad: Quad = FLAT_QUAD): BarModel {
  const model = createBarModel(CONFIG);
  model.setCalibration(calibrationFor(quad));
  return model;
}

describe('bars in the recent past', () => {
  it('draws a note that was reported late as if it had been known all along', () => {
    // Struck at 1000 and released at 1300, but only heard about at 1160 and 1460.
    const late = modelWith();
    late.advance(1160);
    late.noteOn(60, 1000);
    late.advance(1460);
    late.noteOff(60, 1300);
    late.advance(1500);

    const prompt = modelWith();
    prompt.noteOn(60, 1000);
    prompt.noteOff(60, 1300);

    for (const t of [990, 1000, 1001, 1100, 1300, 1301, 1450]) {
      expect(late.snapshot(t), `at ${t}`).toEqual(prompt.snapshot(t));
    }
    // Nothing before the strike, the very start of the bar on it.
    expect(late.snapshot(999)).toEqual([]);
    expect(late.snapshot(1000)).toMatchObject([{ midi: 60, held: true, bottomM: 0, topM: 0 }]);
  });

  it('forgets a faded bar at once unless asked to retain it', () => {
    const model = modelWith();
    model.noteOn(60, 0);
    model.noteOff(60, 1000);
    const gone = 1000 + FADE_MS;
    model.advance(gone);
    expect(model.count()).toBe(0);
    expect(model.stored()).toBe(0);
    expect(model.snapshot(gone - 100)).toEqual([]);
  });

  it('retains a faded bar for the time asked, without counting it as alive', () => {
    const model = modelWith();
    model.setRetainMs(500);
    model.noteOn(60, 0);
    model.noteOff(60, 1000);
    const gone = 1000 + FADE_MS;

    model.advance(gone + 100);
    expect(model.count()).toBe(0);
    expect(model.stored()).toBe(1);
    // Not in the present, still there a moment ago.
    expect(model.snapshot(gone + 100)).toEqual([]);
    const [then] = model.snapshot(gone - 300);
    expect(then).toMatchObject({ midi: 60, held: false });
    expect(then.bottomM).toBeCloseTo(CONFIG.fadeHeightM - 0.3 * CONFIG.riseSpeedMps, 9);

    const out = new Float32Array(model.stored() * FLOATS_PER_BAR);
    expect(model.pack(gone + 100, out)).toBe(0);
    expect(model.pack(gone - 300, out)).toBe(1);

    model.advance(gone + 499);
    expect(model.stored()).toBe(1);
    model.advance(gone + 500);
    expect(model.stored()).toBe(0);
  });

  it('packs retained bars before live ones, oldest first', () => {
    const model = modelWith();
    model.setRetainMs(1000);
    model.noteOn(60, 0);
    model.noteOff(60, 100);
    model.noteOn(64, 4000);
    model.advance(100 + FADE_MS + 10);
    expect(model.count()).toBe(1);
    expect(model.stored()).toBe(2);
    const then = model.snapshot(100 + FADE_MS - 200);
    expect(then.map((bar) => bar.midi)).toEqual([60, 64]);
  });

  it('drops what it retained when retention is turned off, and on clear', () => {
    const model = modelWith();
    model.setRetainMs(2000);
    model.noteOn(60, 0);
    model.noteOff(60, 100);
    model.advance(100 + FADE_MS + 10);
    expect(model.stored()).toBe(1);
    model.setRetainMs(0);
    expect(model.stored()).toBe(0);

    model.setRetainMs(2000);
    model.noteOn(62, 10_000);
    model.noteOff(62, 10_100);
    model.advance(10_100 + FADE_MS + 10);
    expect(model.stored()).toBe(1);
    model.clear();
    expect(model.stored()).toBe(0);
    expect(model.snapshot(10_100 + FADE_MS - 500)).toEqual([]);
  });

  it('ignores a nonsense retention', () => {
    const model = modelWith();
    for (const bad of [-5, Number.NaN, Number.POSITIVE_INFINITY]) {
      model.setRetainMs(bad);
      model.noteOn(60, 0);
      model.noteOff(60, 100);
      model.advance(100 + FADE_MS + 10);
      expect(model.stored()).toBe(0);
    }
  });
});

describe('back edge', () => {
  it('runs from the back of the lowest key to the back of the highest', () => {
    const edge = computeBackEdge(calibrationFor(PERSPECTIVE_QUAD))!;
    const m = homographyFromQuad(PERSPECTIVE_QUAD);
    expect(edge.ax).toBeCloseTo(PERSPECTIVE_QUAD[0].x, 6);
    expect(edge.ay).toBeCloseTo(PERSPECTIVE_QUAD[0].y, 6);
    expect(edge.bx).toBeCloseTo(PERSPECTIVE_QUAD[1].x, 6);
    expect(edge.by).toBeCloseTo(PERSPECTIVE_QUAD[1].y, 6);
    expect(edge.pxPerMA).toBeCloseTo(pixelsPerMetreAt(m, 0), 6);
    expect(edge.pxPerMB).toBeCloseTo(pixelsPerMetreAt(m, 1), 6);
    expect(project(m, 0, 0).x).toBeCloseTo(edge.ax, 6);
  });

  it('follows the calibration and goes with it', () => {
    const model = createBarModel(CONFIG);
    expect(model.backEdge()).toBeNull();
    model.setCalibration(calibrationFor(FLAT_QUAD));
    const edge = model.backEdge()!;
    expect(edge).toMatchObject({ ax: 100, ay: 800, by: 800 });
    expect(edge.bx).toBeCloseTo(100 + KEYBOARD_WIDTH_M * 1000, 6);
    expect(edge.pxPerMA).toBeCloseTo(1000, 6);
    expect(edge.pxPerMB).toBeCloseTo(1000, 6);
    model.setCalibration(null);
    expect(model.backEdge()).toBeNull();
    const collapsed: Quad = [
      { x: 0, y: 0 },
      { x: 0, y: 0 },
      { x: 0, y: 0 },
      { x: 0, y: 0 },
    ];
    expect(computeBackEdge(calibrationFor(collapsed))).toBeNull();
  });
});
