import { expect, test } from '@playwright/test';
import type { Calibration } from '../src/keyboard/homography';

test('fingers and sleeves occlude the light in a shallow side view, including in recordings', async ({ page }) => {
  await page.goto('/');
  const samples = await page.evaluate(async () => {
    const barsPath = '/src/render/bars.ts';
    const modelPath = '/src/render/barModel.ts';
    const { createBarRenderer } = await import(/* @vite-ignore */ barsPath) as typeof import('../src/render/bars');
    const { computeKeyFrames } = await import(/* @vite-ignore */ modelPath) as typeof import('../src/render/barModel');
    // The near and far ends of each white key are almost level, yet the
    // front edge is clearly below the back edge at the same x.
    const calibration: Calibration = {
      quad: [{ x: 100, y: 140 }, { x: 620, y: 300 }, { x: 540, y: 300 }, { x: 20, y: 140 }],
      up: { x: 0, y: -1 }, videoWidth: 640, videoHeight: 360,
    };
    const cfg = { riseSpeedMps: 0.12, fadeHeightM: 0.55, barDepthM: 0.003 };
    const keys = computeKeyFrames(calibration, cfg.barDepthM)!;
    const canvas = document.createElement('canvas');
    const bars = createBarRenderer(canvas, 640, 360, cfg);
    bars.setCalibration(calibration);
    const past = bars.openPastView(2500);
    const points = [40, 60, 84].map((midi) => {
      bars.noteOn(midi, 0);
      const key = keys[midi - 21];
      return { x: Math.round(key.cx), y: Math.round(key.cy) - 15 };
    });
    const ctx = document.createElement('canvas').getContext('2d')!;
    ctx.canvas.width = 640;
    ctx.canvas.height = 360;
    function sample(image: HTMLCanvasElement): number[] {
      ctx.clearRect(0, 0, 640, 360);
      ctx.drawImage(image, 0, 0, 640, 360);
      return points.map(({ x, y }) => ctx.getImageData(x, y, 1, 1).data[3]);
    }

    // The sleeve is certain, while the segmenter sees a possible finger
    // and an equally ambiguous patch of dark piano by another key.
    const mask = new Uint8Array(64 * 36).fill(130);
    for (let y = 0; y < 36; y++) mask.fill(250, y * 64, y * 64 + 27);
    bars.setPerson({ timeMs: 1000, width: 64, height: 36, data: mask });
    bars.setHands({ timeMs: 935, hands: [] });
    const landmarks = Array.from({ length: 21 }, (_, i) => ({
      x: points[1].x + (i === 0 ? -24 : 0), y: points[1].y,
    }));
    bars.setHands({ timeMs: 1030, hands: [{ landmarks, handedness: 'Right', score: 1 }] });
    bars.frame(0);
    past.draw(0);
    bars.frame(1030);
    const live = sample(canvas);
    // Landmarks alone must not punch holes through open space.
    bars.setPerson({ timeMs: 1100, width: 64, height: 36, data: new Uint8Array(64 * 36) });
    bars.frame(1100);
    const noPerson = sample(canvas);
    // A tracked finger overlapping the piano in projection shouldn't
    // erase a held note when the mask is mostly background.
    bars.setPerson({ timeMs: 1150, width: 64, height: 36, data: new Uint8Array(64 * 36).fill(70) });
    bars.frame(1150);
    const weak = sample(canvas);
    bars.frame(3400);
    past.draw(1000);
    const delayed = sample(past.canvas);
    past.draw(1150);
    const delayedWeak = sample(past.canvas);
    bars.setOcclusion(false);
    past.draw(1000);
    const disabled = sample(past.canvas);
    past.close();
    bars.destroy();
    return { live, delayed, noPerson, weak, delayedWeak, disabled };
  });
  for (const [sleeve, finger, background] of [samples.live, samples.delayed]) {
    expect(sleeve).toBeLessThan(8);
    expect(finger).toBeLessThan(8);
    expect(background).toBeGreaterThan(200);
  }
  for (const frame of [samples.noPerson, samples.weak, samples.delayedWeak, samples.disabled]) {
    for (const visible of frame) expect(visible).toBeGreaterThan(200);
  }
});

test('an uncertain hand edge cannot hide the first growth on a diagonal keyboard', async ({ page }) => {
  await page.goto('/');
  const alpha = await page.evaluate(async () => {
    const path = '/src/render/bars.ts';
    const { createBarRenderer } = await import(path) as typeof import('../src/render/bars');
    const modelPath = '/src/render/barModel.ts';
    const { computeKeyFrames } = await import(modelPath) as typeof import('../src/render/barModel');
    const calibration: Calibration = {
      quad: [{ x: 1240, y: 1795 }, { x: 2425, y: 992 }, { x: 2592, y: 1040 }, { x: 1485, y: 1990 }],
      up: { x: 0, y: -1 }, videoWidth: 3840, videoHeight: 2160,
    };
    const cfg = { riseSpeedMps: 0.18, fadeHeightM: 0.35, barDepthM: 0.001 };
    const canvas = document.createElement('canvas');
    canvas.width = 1280;
    canvas.height = 720;
    const bars = createBarRenderer(canvas, 3840, 2160, cfg);
    bars.setCalibration(calibration);
    const k = computeKeyFrames(calibration, cfg.barDepthM)![91 - 21];
    const gl = canvas.getContext('webgl2')!;
    function atKey(t: number, confidence: number): number {
      bars.setPerson({ timeMs: t, width: 64, height: 36, data: new Uint8Array(64 * 36).fill(confidence) });
      bars.frame(t);
      const pixels = new Uint8Array(5 * 4 * 4);
      const scale = canvas.width / 3840;
      gl.readPixels(Math.round(k.cx * scale) - 2, Math.floor(canvas.height - k.cy * scale),
        5, 4, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      return Math.max(...pixels.filter((_, i) => i % 4 === 3));
    }
    bars.noteOn(91, 0);
    const result = [atKey(0, 218), atKey(1000 / 30, 218), atKey(2000 / 30, 255)];
    bars.destroy();
    return result;
  });
  expect(alpha[0]).toBe(0); // no cap or glow above a zero-height note
  expect(alpha[1]).toBeGreaterThan(150);
  expect(alpha[2]).toBeLessThan(8);
});
