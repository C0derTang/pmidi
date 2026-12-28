import { describe, expect, it, vi } from 'vitest';
import { createBarModel, KEY_LIGHT_FADE_MS } from '../src/render/barModel';
import { AURORA_IMAGE, loadEffects, PRESETS, preset, rgb, sanitize } from '../src/render/effects';
import {
  createParticleField,
  FLOATS_PER_PARTICLE,
  MAX_LIFE_MS,
  MAX_PER_NOTE,
  particleAt,
} from '../src/render/particles';
import type { Calibration } from '../src/keyboard/homography';

const CALIBRATION: Calibration = {
  quad: [
    { x: 100, y: 400 },
    { x: 1800, y: 400 },
    { x: 1800, y: 600 },
    { x: 100, y: 600 },
  ],
  up: { x: 0, y: -1 },
  videoWidth: 1920,
  videoHeight: 1080,
};

describe('effect settings', () => {
  it('every preset is complete and in range', () => {
    for (const name of Object.keys(PRESETS)) {
      const look = preset(name);
      expect(sanitize(look, preset('classic'))).toEqual(look);
    }
  });

  it('cleans what comes back from storage', () => {
    const base = preset('classic');
    const out = sanitize(
      { glow: 99, dim: -1, colorA: 'red', colorMode: 'plaid', skinImage: 'javascript:x', particles: 0.5 },
      base,
    );
    expect(out.glow).toBe(2);
    expect(out.dim).toBe(0);
    expect(out.colorA).toBe(base.colorA);
    expect(out.colorMode).toBe(base.colorMode);
    expect(out.skinImage).toBe('');
    expect(out.particles).toBe(0.5);
  });

  it('refreshes the old Classic preset without overwriting edits or URL overrides', () => {
    const old = {
      ...preset('classic'),
      colorA: '#ffffff', colorB: '#ffffff', core: 1, glow: 1, glowReachM: 0.05,
      thicknessM: 0.003, riseSpeedMps: 0.12, fadeHeightM: 0.55,
      skinImage: 'data:image/png;base64,test',
    };
    vi.stubGlobal('localStorage', { getItem: () => JSON.stringify(old) });
    try {
      expect(loadEffects({}, { fadeHeightM: 0.45 })).toEqual({
        ...preset('classic'), skinImage: old.skinImage, fadeHeightM: 0.45,
      });
      old.dim = 0.2;
      expect(loadEffects()).toEqual(old);
      old.dim = 0;
      old.preset = 'custom';
      expect(loadEffects()).toEqual(old);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('accepts local note pictures, rejects remote URLs and limits the crop and mix', () => {
    const base = preset('classic');
    expect(base.revealImage).toBe('');
    for (const revealImage of [AURORA_IMAGE, 'data:image/jpeg;base64,test']) {
      expect(sanitize({ revealImage }, base).revealImage).toBe(revealImage);
    }
    expect(sanitize({
      revealImage: 'https://example.com/a.png', revealMix: 2, revealPosition: -1,
    }, base)).toMatchObject({ revealImage: '', revealMix: 1, revealPosition: 0 });
  });

  it('reads colours', () => {
    expect(rgb('#ff8000')).toEqual([1, 128 / 255, 0]);
    expect(rgb('nonsense')).toEqual([1, 1, 1]);
  });
});

describe('particles', () => {
  it('are the same every time they are asked about', () => {
    for (const style of ['sparkle', 'petal', 'mote'] as const) {
      expect(particleAt(style, 1234, 3, 0.5, 0.01)).toEqual(particleAt(style, 1234, 3, 0.5, 0.01));
    }
  });

  it('live only for a while after their note', () => {
    for (const style of ['sparkle', 'petal', 'mote'] as const) {
      for (let i = 0; i < MAX_PER_NOTE; i++) {
        expect(particleAt(style, 99, i, -0.01, 0.01)).toBeNull();
        expect(particleAt(style, 99, i, MAX_LIFE_MS / 1000, 0.01)).toBeNull();
      }
    }
  });

  it('sparkles rise from the key', () => {
    const p = particleAt('sparkle', 7, 0, 0.6, 0.01);
    expect(p).not.toBeNull();
    expect(p!.y).toBeGreaterThan(0.02);
  });

  it('are packed above the key in video pixels, and none when the amount is 0', () => {
    const model = createBarModel({ riseSpeedMps: 0.1, fadeHeightM: 0.5, barDepthM: 0 });
    model.setCalibration(CALIBRATION);
    const field = createParticleField({ amount: 1, style: 'sparkle' });
    field.emit(60, 1000);
    const out = new Float32Array(field.capacity() * FLOATS_PER_PARTICLE);
    const n = field.pack(1500, out, (m) => model.keyFrame(m), model.up());
    expect(n).toBeGreaterThan(0);
    const key = model.keyFrame(60)!;
    for (let i = 0; i < n; i++) {
      const y = out[i * FLOATS_PER_PARTICLE + 1];
      expect(y).toBeLessThanOrEqual(key.cy + 1); // up is -y
      expect(Math.abs(out[i * FLOATS_PER_PARTICLE] - key.cx)).toBeLessThan(200);
    }
    const none = createParticleField({ amount: 0, style: 'sparkle' });
    none.emit(60, 1000);
    expect(none.count()).toBe(0);
  });

  it('are forgotten once they cannot be seen, unless a view of the past may want them', () => {
    const field = createParticleField({ amount: 1, style: 'mote' });
    field.emit(60, 0);
    field.advance(MAX_LIFE_MS + 10, 1000);
    expect(field.count()).toBe(1);
    field.advance(MAX_LIFE_MS + 1100, 1000);
    expect(field.count()).toBe(0);
  });
});

describe('bar model: key light and live settings', () => {
  it('lights a key while its note sounds and lets it fade after', () => {
    const model = createBarModel({ riseSpeedMps: 0.1, fadeHeightM: 0.5, barDepthM: 0 });
    model.setCalibration(CALIBRATION);
    const light = new Float32Array(88);
    model.noteOn(60, 1000);
    model.keyLight(1100, light);
    expect(light[60 - 21]).toBe(1);
    expect(light[61 - 21]).toBe(0);
    model.noteOff(60, 1200);
    model.keyLight(1200 + KEY_LIGHT_FADE_MS / 2, light);
    expect(light[60 - 21]).toBeCloseTo(0.5);
    model.keyLight(1200 + KEY_LIGHT_FADE_MS + 1, light);
    expect(light[60 - 21]).toBe(0);
  });

  it('changes rise speed for bars already shown', () => {
    const model = createBarModel({ riseSpeedMps: 0.1, fadeHeightM: 0.5, barDepthM: 0 });
    model.setCalibration(CALIBRATION);
    model.noteOn(60, 0);
    expect(model.snapshot(1000)[0].topM).toBeCloseTo(0.1);
    model.setConfig({ riseSpeedMps: 0.2 });
    expect(model.snapshot(1000)[0].topM).toBeCloseTo(0.2);
  });

  it('changes thickness by recomputing the key geometry', () => {
    const model = createBarModel({ riseSpeedMps: 0.1, fadeHeightM: 0.5, barDepthM: 0 });
    model.setCalibration(CALIBRATION);
    expect(model.keyFrame(60)!.depthY).toBeCloseTo(0);
    model.setConfig({ barDepthM: 0.02 });
    expect(Math.abs(model.keyFrame(60)!.depthY)).toBeGreaterThan(1);
  });
});
