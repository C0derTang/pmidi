import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  clearCalibration,
  loadCalibration,
  saveCalibration,
} from '../src/calibration/calibration';
import { parseCalibration, serializeCalibration } from '../src/calibration/storage';
import { DEFAULT_UP, type Calibration } from '../src/keyboard/homography';

const good: Calibration = {
  quad: [
    { x: 220, y: 310 },
    { x: 1010, y: 240 },
    { x: 1180, y: 330 },
    { x: 150, y: 470 },
  ],
  up: { x: 0.6, y: -0.8 },
  videoWidth: 1280,
  videoHeight: 720,
};

/** The stored form of `good` with some fields replaced. */
function stored(overrides: Record<string, unknown>): string {
  return JSON.stringify({ ...JSON.parse(serializeCalibration(good)), ...overrides });
}

describe('parseCalibration', () => {
  it('round-trips a calibration', () => {
    const back = parseCalibration(serializeCalibration(good), 1280, 720);
    expect(back).toEqual(good);
  });

  it('round-trips the default direction', () => {
    const text = serializeCalibration({ ...good, up: { ...DEFAULT_UP } });
    expect(parseCalibration(text, 1280, 720)?.up).toEqual({ x: 0, y: -1 });
  });

  it('returns null when nothing is stored', () => {
    expect(parseCalibration(null, 1280, 720)).toBeNull();
    expect(parseCalibration(undefined, 1280, 720)).toBeNull();
    expect(parseCalibration('', 1280, 720)).toBeNull();
  });

  it('returns null for another video size', () => {
    const text = serializeCalibration(good);
    expect(parseCalibration(text, 1920, 1080)).toBeNull();
    expect(parseCalibration(text, 1280, 721)).toBeNull();
    expect(parseCalibration(text, 720, 1280)).toBeNull();
  });

  it('returns null for text that is not the expected JSON', () => {
    for (const text of [
      'not json',
      '{"quad": [',
      'null',
      'true',
      '42',
      '"a string"',
      '[]',
      '{}',
      '[{"x":0,"y":0},{"x":1,"y":0},{"x":1,"y":1},{"x":0,"y":1}]',
    ]) {
      expect(parseCalibration(text, 1280, 720)).toBeNull();
    }
  });

  it('returns null for another format version', () => {
    expect(parseCalibration(stored({ version: 2 }), 1280, 720)).toBeNull();
    expect(parseCalibration(stored({ version: undefined }), 1280, 720)).toBeNull();
  });

  it('returns null for a malformed quad', () => {
    const q = good.quad;
    const bad: unknown[] = [
      undefined,
      null,
      'quad',
      {},
      [],
      q.slice(0, 3),
      [...q, q[0]],
      [q[0], q[1], q[2], null],
      [q[0], q[1], q[2], { x: 1 }],
      [q[0], q[1], q[2], { x: '150', y: 470 }],
      [q[0], q[1], q[2], [150, 470]],
      // JSON has no NaN or Infinity: they are stored as null.
      [q[0], q[1], q[2], { x: Number.NaN, y: 470 }],
      [q[0], q[1], q[2], { x: Number.POSITIVE_INFINITY, y: 470 }],
    ];
    for (const quad of bad) {
      expect(parseCalibration(stored({ quad }), 1280, 720)).toBeNull();
    }
    // Numbers too large for a double parse as Infinity.
    const huge = serializeCalibration(good).replace('220', '1e999');
    expect(parseCalibration(huge, 1280, 720)).toBeNull();
  });

  it('returns null for a quad that fails isValidQuad', () => {
    const q = good.quad;
    const bowTie = [q[0], q[2], q[1], q[3]];
    const line = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 20, y: 0 },
      { x: 30, y: 0 },
    ];
    const concave = [q[0], q[1], q[2], { x: 900, y: 290 }];
    for (const quad of [bowTie, line, concave]) {
      expect(parseCalibration(stored({ quad }), 1280, 720)).toBeNull();
    }
  });

  it('returns null for a missing or directionless up vector', () => {
    for (const up of [undefined, null, 'up', {}, { x: 0, y: 0 }, { x: 1 }, { x: null, y: -1 }]) {
      expect(parseCalibration(stored({ up }), 1280, 720)).toBeNull();
    }
  });

  it('normalises the up vector to length one', () => {
    const back = parseCalibration(stored({ up: { x: 3, y: -4 } }), 1280, 720);
    expect(back?.up.x).toBeCloseTo(0.6, 12);
    expect(back?.up.y).toBeCloseTo(-0.8, 12);
  });

  it('ignores unknown extra fields', () => {
    expect(parseCalibration(stored({ note: 'hello' }), 1280, 720)).toEqual(good);
  });
});

describe('storage that is missing or broken', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('does nothing and does not throw when there is no localStorage', () => {
    vi.stubGlobal('localStorage', undefined);
    expect(() => saveCalibration(good)).not.toThrow();
    expect(loadCalibration(1280, 720)).toBeNull();
    expect(() => clearCalibration()).not.toThrow();
  });

  it('does not throw when every localStorage call throws', () => {
    const refuse = (): never => {
      throw new Error('storage is disabled');
    };
    vi.stubGlobal('localStorage', { getItem: refuse, setItem: refuse, removeItem: refuse });
    expect(() => saveCalibration(good)).not.toThrow();
    expect(loadCalibration(1280, 720)).toBeNull();
    expect(() => clearCalibration()).not.toThrow();
  });
});
