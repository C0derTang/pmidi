/**
 * The bar renderer in a real browser: the demo scene with its scripted
 * notes, and the same scene driven note by note through `window.__pmidi`.
 *
 * Screenshots go to test-results/bars/ for a human (or an agent) to look at;
 * the assertions here are on `barCount()` and on pixels read back from the
 * bar canvas.
 *
 * Run: PMIDI_WEB_PORT=5174 npx playwright test e2e/bars.spec.ts
 */

import { mkdirSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';
import {
  homographyFromQuad,
  pixelsPerMetreAt,
  project,
  type Quad,
} from '../src/keyboard/homography';
import { config } from '../src/config';
import { keyFor } from '../src/keyboard/layout';

const SHOTS = 'test-results/bars';
mkdirSync(SHOTS, { recursive: true });

/** Must match config.ts defaults. */
const RISE_MPS = config.riseSpeedMps;
const FADE_M = config.fadeHeightM;

interface Injected {
  kind: 'on' | 'off';
  midi: number;
  /** How long ago the event happened, ms. Negative puts it in the future. */
  agoMs: number;
}

function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() !== 'error') return;
    // The page has no favicon; Chrome asks for one once per browser.
    if (message.location().url.endsWith('/favicon.ico')) return;
    errors.push(message.text());
  });
  return errors;
}

async function openDemo(page: Page, query = 'demo=1&demoScript=off'): Promise<void> {
  await page.goto(`/?${query}`);
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
  await frames(page);
}

/** Let the page draw `count` frames. */
async function frames(page: Page, count = 2): Promise<void> {
  await page.evaluate(async (n) => {
    for (let i = 0; i < n; i++) await new Promise((resolve) => requestAnimationFrame(resolve));
  }, count);
}

/** Inject notes, all timed against one reading of the page's clock. */
async function inject(page: Page, notes: Injected[]): Promise<void> {
  // Play the fixture in chronological order. A backdated batch now
  // represents missed notes, which must not appear halfway up the screen.
  await page.evaluate(async list => {
    const span = Math.max(0, ...list.map(n => n.agoMs));
    const now = performance.now() + span;
    for (const n of list) {
      window.__pmidi.injectNote({ kind: n.kind, midi: n.midi, timeMs: now - n.agoMs });
    }
    if (span) await new Promise(resolve => setTimeout(resolve, span));
  }, notes);
  await frames(page);
}

const barCount = (page: Page): Promise<number> => page.evaluate(() => window.__pmidi.barCount());

/**
 * Read the bar canvas at points given in video pixels. Returns the
 * premultiplied [r, g, b, a] (0..255) of each point, as drawn this frame.
 */
async function probe(page: Page, points: { x: number; y: number }[]): Promise<number[][]> {
  return page.evaluate(
    (pts) =>
      new Promise<number[][]>((resolve) => {
        // Runs after the page's own frame callback, while the WebGL drawing
        // buffer still holds this frame.
        requestAnimationFrame(() => {
          const gl = document.querySelector<HTMLCanvasElement>('#bars')!;
          const copy = document.createElement('canvas');
          copy.width = gl.width;
          copy.height = gl.height;
          const ctx = copy.getContext('2d', { willReadFrequently: true })!;
          ctx.drawImage(gl, 0, 0);
          const calibration = window.__pmidi.calibration()!;
          const sx = gl.width / calibration.videoWidth;
          const sy = gl.height / calibration.videoHeight;
          resolve(
            pts.map((p) =>
              Array.from(ctx.getImageData(Math.round(p.x * sx), Math.round(p.y * sy), 1, 1).data),
            ),
          );
        });
      }),
    points,
  );
}

/** Where a key's bars are, worked out independently of the renderer. */
function keyColumn(quad: Quad, midi: number) {
  const m = homographyFromQuad(quad);
  const key = keyFor(midi)!;
  const u = (key.u0 + key.u1) / 2;
  const base = project(m, u, 0);
  const left = project(m, key.u0, 0);
  const right = project(m, key.u1, 0);
  return {
    base,
    width: Math.hypot(right.x - left.x, right.y - left.y),
    pxPerM: pixelsPerMetreAt(m, u),
    /** A point `metres` above the middle of the key's back edge (up = screen up). */
    above: (metres: number) => ({ x: base.x, y: base.y - metres * pixelsPerMetreAt(m, u) }),
  };
}

async function demoQuad(page: Page): Promise<Quad> {
  return (await page.evaluate(() => window.__pmidi.calibration()!.quad)) as Quad;
}

const shot = (page: Page, name: string) => page.screenshot({ path: `${SHOTS}/${name}.png` });

test('WebGL is available', async ({ page }) => {
  await openDemo(page);
  const info = await page.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return null;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    return ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : 'webgl2';
  });
  console.log(`WebGL renderer: ${info}`);
  expect(info).not.toBeNull();
});

test('demo script draws bars and keeps running', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page, 'demo=1');
  await expect.poll(() => barCount(page)).toBeGreaterThan(0);

  // Moments in the 13.2 s script (it starts about 0.4 s after load):
  // opening single notes, the chord over the long bass note, the overlapping
  // run, the black keys, the repeated note, the closing wide chord.
  const moments: [string, number][] = [
    ['demo-1-single-notes', 1700],
    ['demo-2-chord', 4300],
    ['demo-3-overlap', 6400],
    ['demo-4-black-keys', 8300],
    ['demo-5-repeats', 10400],
    ['demo-6-wide-chord', 12600],
  ];
  const started = Date.now();
  let most = 0;
  for (const [name, atMs] of moments) {
    await page.waitForTimeout(Math.max(0, atMs - (Date.now() - started)));
    most = Math.max(most, await barCount(page));
    await shot(page, name);
  }
  expect(most).toBeGreaterThan(5);

  const log = await page.evaluate(() => window.__pmidi.noteLog.map((e) => `${e.kind}${e.midi}`));
  expect(log).toContain('on21');
  expect(log).toContain('on108');
  expect(log).toContain('off36');
  expect(errors).toEqual([]);
});

test('a bar grows on its key, detaches, fades and is removed', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  expect(await barCount(page)).toBe(0);
  const quad = await demoQuad(page);
  const c4 = keyColumn(quad, 60);
  const twoKeysOver = keyColumn(quad, 64);

  // The attack was one second ago.
  await inject(page, [{ kind: 'on', midi: 60, agoMs: 1000 }]);
  expect(await barCount(page)).toBe(1);
  let [inside, beyondTop, otherKey] = await probe(page, [
    c4.above(RISE_MPS * 0.5),
    c4.above(RISE_MPS * 1.0 + 0.1),
    twoKeysOver.above(RISE_MPS * 0.5),
  ]);
  expect(inside[3]).toBeGreaterThan(200); // solid
  expect(inside[0]).toBeGreaterThan(200); // and white
  expect(beyondTop[3]).toBeLessThan(10);
  expect(otherKey[0]).toBeLessThan(40);
  await shot(page, 'life-1-held');

  // Still held half a second later, bottom still on the key.
  await page.waitForTimeout(500);
  let [nowCovered, atKey] = await probe(page, [c4.above(RISE_MPS * 0.85), c4.above(0.004)]);
  expect(nowCovered[3]).toBeGreaterThan(150);
  expect(atKey[3]).toBeGreaterThan(200);

  // Released 0.8 s ago (so it was 0.7 s+ long): the bottom has left the key.
  await inject(page, [{ kind: 'off', midi: 60, agoMs: 800 }]);
  expect(await barCount(page)).toBe(1);
  [inside, atKey] = await probe(page, [c4.above(RISE_MPS * 0.8 + 0.02), c4.above(0.03)]);
  expect(inside[3]).toBeGreaterThan(120);
  expect(atKey[3]).toBeLessThan(60); // only glow left down here
  await shot(page, 'life-2-released');

  // An already-finished historical addition cannot pop into view.
  await page.evaluate(() => {
    const t = performance.now() - 1100;
    window.__pmidi.injectNote({ kind: 'on', midi: 72, timeMs: t });
    window.__pmidi.injectNote({ kind: 'off', midi: 72, timeMs: t + 500 });
  });
  await frames(page);
  expect(await barCount(page)).toBe(1);

  // And the C4 bar goes the same way once the clock gets there.
  await expect.poll(() => barCount(page), { timeout: 8000 }).toBe(0);
  const [afterwards] = await probe(page, [c4.above(0.3)]);
  expect(afterwards[3]).toBe(0);
  expect(errors).toEqual([]);
});

test('a retracted note releases normally and the others stay', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  const quad = await demoQuad(page);
  const c4 = keyColumn(quad, 60);
  const e4 = keyColumn(quad, 64);

  // Let both notes grow, then have the server withdraw C4.
  const onMs = await page.evaluate(() => {
    const t = performance.now();
    window.__pmidi.injectNote({ kind: 'on', midi: 60, timeMs: t });
    window.__pmidi.injectNote({ kind: 'on', midi: 64, timeMs: t });
    return t;
  });
  await page.waitForTimeout(700);
  let [c, e] = await probe(page, [c4.above(RISE_MPS * 0.5), e4.above(RISE_MPS * 0.5)]);
  expect(c[3]).toBeGreaterThan(200);
  expect(e[3]).toBeGreaterThan(200);

  // A retract for a note that was never drawn changes nothing.
  await page.evaluate((t) => window.__pmidi.injectNote({ kind: 'retract', midi: 62, timeMs: t }), onMs);
  await page.evaluate((t) => window.__pmidi.injectNote({ kind: 'retract', midi: 60, timeMs: t + 1 }), onMs);
  await frames(page);
  expect(await barCount(page)).toBe(2);

  await page.evaluate((t) => window.__pmidi.injectNote({ kind: 'retract', midi: 60, timeMs: t }), onMs);
  await page.waitForTimeout(250);
  expect(await barCount(page)).toBe(2);
  [c, e] = await probe(page, [c4.above(RISE_MPS * 0.5), e4.above(RISE_MPS * 0.5)]);
  expect(c[3]).toBeGreaterThan(180);
  expect(e[3]).toBeGreaterThan(200);
  const [foot] = await probe(page, [c4.above(0.005)]);
  expect(foot[3]).toBeLessThan(40);
  await expect.poll(() => barCount(page), { timeout: 4000 }).toBe(1);
  expect(errors).toEqual([]);
});

test('future notes wait, re-triggers split, bad input is ignored', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  const quad = await demoQuad(page);
  const a4 = keyColumn(quad, 69);

  // 600 ms in the future: counted, not yet drawn.
  await inject(page, [{ kind: 'on', midi: 69, agoMs: -600 }]);
  expect(await barCount(page)).toBe(1);
  let [atKey] = await probe(page, [a4.above(0.003)]);
  expect(atKey[3]).toBe(0);
  await page.waitForTimeout(800);
  [atKey] = await probe(page, [a4.above(0.003)]);
  expect(atKey[3]).toBeGreaterThan(200);

  // Note-on for a key that is already on: old bar ends, new one starts.
  await inject(page, [{ kind: 'on', midi: 69, agoMs: 0 }]);
  expect(await barCount(page)).toBe(2);

  // Ignored: off with nothing on, keys that do not exist.
  await inject(page, [
    { kind: 'off', midi: 50, agoMs: 0 },
    { kind: 'on', midi: 20, agoMs: 0 },
    { kind: 'on', midi: 109, agoMs: 0 },
    { kind: 'off', midi: 109, agoMs: 0 },
  ]);
  expect(await barCount(page)).toBe(2);

  // One off ends the held bar; a second has nothing left to end.
  await inject(page, [
    { kind: 'off', midi: 69, agoMs: 0 },
    { kind: 'off', midi: 69, agoMs: 0 },
  ]);
  expect(await barCount(page)).toBe(2);
  expect(errors).toEqual([]);
});

test('every stage of a bar in one picture', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  const s = 1000 * FADE_M / RISE_MPS / 4.5;
  await inject(page, [
    // Extremes, held.
    { kind: 'on', midi: 21, agoMs: 1.2 * s },
    { kind: 'on', midi: 108, agoMs: 1.2 * s },
    // Just struck.
    { kind: 'on', midi: 48, agoMs: 0.15 * s },
    // Held long: taller than the fade height, so it dissolves at the top.
    { kind: 'on', midi: 40, agoMs: 6 * s },
    // Held 2 s.
    { kind: 'on', midi: 53, agoMs: 2 * s },
    // White and black neighbours, to compare widths.
    { kind: 'on', midi: 60, agoMs: 1 * s },
    { kind: 'on', midi: 62, agoMs: 1 * s },
    { kind: 'on', midi: 66, agoMs: 1 * s },
    { kind: 'on', midi: 68, agoMs: 1 * s },
    // Released at increasing ages: detached, climbing, fading.
    { kind: 'on', midi: 72, agoMs: 1.1 * s },
    { kind: 'off', midi: 72, agoMs: 0.5 * s },
    { kind: 'on', midi: 76, agoMs: 2.2 * s },
    { kind: 'off', midi: 76, agoMs: 1.6 * s },
    { kind: 'on', midi: 79, agoMs: 3.3 * s },
    { kind: 'off', midi: 79, agoMs: 2.7 * s },
    { kind: 'on', midi: 83, agoMs: 4.4 * s },
    { kind: 'off', midi: 83, agoMs: 3.8 * s },
    // Re-struck three times with no note-off.
    { kind: 'on', midi: 90, agoMs: 1.5 * s },
    { kind: 'on', midi: 90, agoMs: 1.0 * s },
    { kind: 'on', midi: 90, agoMs: 0.5 * s },
    // A three-note cluster of neighbouring white keys.
    { kind: 'on', midi: 96, agoMs: 0.9 * s },
    { kind: 'on', midi: 98, agoMs: 0.9 * s },
    { kind: 'on', midi: 100, agoMs: 0.9 * s },
  ]);
  expect(await barCount(page)).toBe(19);
  await shot(page, 'stages');
  await page.screenshot({
    path: `${SHOTS}/stages-closeup.png`,
    clip: { x: 520, y: 330, width: 420, height: 280 },
  });
  expect(errors).toEqual([]);
});

test.describe('at devicePixelRatio 2', () => {
  test.use({ deviceScaleFactor: 2 });

  test('close-up of slab, glow and widths', async ({ page }) => {
    const errors = watchErrors(page);
    await openDemo(page);
    const size = await page.evaluate(() => {
      const canvas = document.querySelector<HTMLCanvasElement>('#bars')!;
      return [canvas.width, canvas.height, canvas.clientWidth, canvas.clientHeight];
    });
    expect(size).toEqual([2560, 1440, 1280, 720]);

    await inject(page, [
      { kind: 'on', midi: 57, agoMs: 900 },
      { kind: 'on', midi: 60, agoMs: 700 },
      { kind: 'on', midi: 61, agoMs: 400 },
      { kind: 'on', midi: 64, agoMs: 1000 },
      { kind: 'off', midi: 64, agoMs: 450 },
      { kind: 'on', midi: 66, agoMs: 600 },
      { kind: 'on', midi: 67, agoMs: 120 },
    ]);
    await page.screenshot({
      path: `${SHOTS}/closeup-2x.png`,
      clip: { x: 560, y: 420, width: 240, height: 180 },
    });

    // The window gets smaller: the drawing buffer follows.
    await page.setViewportSize({ width: 800, height: 450 });
    await frames(page, 3);
    const smaller = await page.evaluate(() => {
      const canvas = document.querySelector<HTMLCanvasElement>('#bars')!;
      return [canvas.width, canvas.height];
    });
    expect(smaller).toEqual([1600, 900]);
    await shot(page, 'resized-800x450');
    expect(errors).toEqual([]);
  });
});

test('perspective calibration: bars stay on their keys', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  // Held bars already up when the calibration changes: must not throw.
  await inject(page, [
    { kind: 'on', midi: 21, agoMs: 1500 },
    { kind: 'on', midi: 45, agoMs: 1500 },
    { kind: 'on', midi: 60, agoMs: 1500 },
    { kind: 'on', midi: 61, agoMs: 1500 },
    { kind: 'on', midi: 84, agoMs: 1500 },
    { kind: 'on', midi: 108, agoMs: 1500 },
    { kind: 'on', midi: 72, agoMs: 2500 },
    { kind: 'off', midi: 72, agoMs: 1700 },
  ]);

  // Keyboard seen from its left end: near keys big, far keys small, tilted.
  const quad: Quad = [
    { x: 250, y: 470 },
    { x: 1130, y: 330 },
    { x: 1215, y: 392 },
    { x: 120, y: 640 },
  ];
  await page.evaluate((q) => window.__pmidi.applyCalibration(q), quad);
  // The demo picture no longer matches; draw the keys where they now are.
  await outlineKeys(page, quad);
  await frames(page);
  expect(await barCount(page)).toBe(7);

  // Held for 1.5 s. Near keys have more pixels per metre than far ones,
  // so the same bar is taller on screen at A0 than at C8.
  const near = keyColumn(quad, 21);
  const far = keyColumn(quad, 108);
  expect(near.pxPerM).toBeGreaterThan(far.pxPerM * 1.5);
  const [nearMid, nearAbove, farMid, farAbove] = await probe(page, [
    near.above(0.09),
    near.above(0.34),
    far.above(0.09),
    far.above(0.34),
  ]);
  expect(nearMid[3]).toBeGreaterThan(200);
  expect(nearAbove[3]).toBeLessThan(40);
  expect(farMid[3]).toBeGreaterThan(200);
  expect(farAbove[3]).toBeLessThan(40);
  await shot(page, 'perspective');
  await page.screenshot({
    path: `${SHOTS}/perspective-closeup.png`,
    clip: { x: 100, y: 240, width: 480, height: 320 },
  });
  expect(errors).toEqual([]);
});

/** Replace the demo picture with the outlines of the keys under `quad`. */
async function outlineKeys(page: Page, quad: Quad): Promise<void> {
  const m = homographyFromQuad(quad);
  const polygons: { black: boolean; points: { x: number; y: number }[] }[] = [];
  for (let midi = 21; midi <= 108; midi++) {
    const key = keyFor(midi)!;
    polygons.push({
      black: key.isBlack,
      points: [
        project(m, key.u0, key.v0),
        project(m, key.u1, key.v0),
        project(m, key.u1, key.v1),
        project(m, key.u0, key.v1),
      ],
    });
  }
  await page.evaluate((polys) => {
    const canvas = document.querySelector<HTMLCanvasElement>('#stage canvas:not(#bars)')!;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#0c0d11';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    for (const black of [false, true]) {
      for (const poly of polys) {
        if (poly.black !== black) continue;
        ctx.beginPath();
        poly.points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
        ctx.closePath();
        ctx.fillStyle = black ? '#0b0b0d' : '#cfccc4';
        ctx.fill();
        ctx.strokeStyle = '#33343a';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }, polygons);
}

test('bars over a bright picture still read as white', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  // Stand-in for a bright video frame: light wall, mid-grey band, daylight.
  await page.evaluate(() => {
    const canvas = document.querySelector<HTMLCanvasElement>('#stage canvas:not(#bars)')!;
    const ctx = canvas.getContext('2d')!;
    const keys = ctx.getImageData(0, 552, canvas.width, canvas.height - 552);
    ctx.fillStyle = '#f4f1ea';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#8d8a86';
    ctx.fillRect(430, 0, 420, canvas.height);
    ctx.fillStyle = '#c9c4ba';
    ctx.fillRect(850, 0, 430, canvas.height);
    ctx.putImageData(keys, 0, 552);
  });
  const notes: Injected[] = [];
  for (const [i, midi] of [28, 31, 35, 38, 52, 55, 58, 62, 76, 79, 82, 86].entries()) {
    const age = 600 + (i % 4) * 700;
    notes.push({ kind: 'on', midi, agoMs: age + 700 });
    if (i % 2) notes.push({ kind: 'off', midi, agoMs: age });
  }
  await inject(page, notes);
  await shot(page, 'bright-background');
  await page.screenshot({
    path: `${SHOTS}/bright-closeup.png`,
    clip: { x: 150, y: 300, width: 480, height: 300 },
  });
  expect(errors).toEqual([]);
});

test('hundreds of bars at once', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  // Seven generations of all 88 keys, oldest first: six released and
  // climbing, the newest still held.
  const notes: Injected[] = [];
  for (let midi = 21; midi <= 108; midi++) {
    for (let generation = 6; generation >= 0; generation--) {
      const offAgo = generation * 240;
      notes.push({ kind: 'on', midi, agoMs: offAgo + 450 + ((midi * 37) % 100) });
      if (generation > 0) notes.push({ kind: 'off', midi, agoMs: offAgo });
    }
  }
  await inject(page, notes);
  expect(await barCount(page)).toBe(88 * 7);

  const frameMs = await page.evaluate(
    () =>
      new Promise<number[]>((resolve) => {
        const times: number[] = [];
        const step = (t: number): void => {
          times.push(t);
          if (times.length < 61) requestAnimationFrame(step);
          else resolve(times.slice(1).map((value, i) => value - times[i]));
        };
        requestAnimationFrame(step);
      }),
  );
  const sorted = [...frameMs].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)];
  console.log(
    `616 bars: median frame ${median.toFixed(1)} ms, worst ${sorted[sorted.length - 1].toFixed(1)} ms`,
  );
  await shot(page, 'many-bars');
  // Generous: headless Chrome may be drawing in software.
  expect(median).toBeLessThan(50);
  expect(errors).toEqual([]);
});

test('renderer can be destroyed and mounted again on the same canvas', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  // main.ts does this whenever the video size changes. Drive the module
  // directly (Vite serves it) on a canvas of our own.
  const result = await page.evaluate(async () => {
    const path = '/src/render/bars.ts';
    const { createBarRenderer } = (await import(/* @vite-ignore */ path)) as {
      createBarRenderer: typeof import('../src/render/bars').createBarRenderer;
    };
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'position:fixed;left:0;top:0;width:320px;height:180px;z-index:99';
    document.body.append(canvas);
    const config = { riseSpeedMps: 0.12, fadeHeightM: 0.55, barDepthM: 0.02 };
    const calibration = {
      quad: [
        { x: 40, y: 280 },
        { x: 600, y: 280 },
        { x: 620, y: 340 },
        { x: 20, y: 340 },
      ] as [Pt, Pt, Pt, Pt],
      up: { x: 0, y: -1 },
      videoWidth: 640,
      videoHeight: 360,
    };
    type Pt = { x: number; y: number };

    const read = (): number => {
      const copy = document.createElement('canvas');
      copy.width = canvas.width;
      copy.height = canvas.height;
      const ctx = copy.getContext('2d')!;
      ctx.drawImage(canvas, 0, 0);
      // Middle of the keyboard's back edge, a little above it.
      const x = Math.round((320 / 640) * canvas.width);
      const y = Math.round((260 / 360) * canvas.height);
      return ctx.getImageData(x - 6, y, 12, 1).data.reduce((sum, v) => sum + v, 0);
    };

    const out: Record<string, number | number[]> = {};
    const first = createBarRenderer(canvas, 640, 360, config);
    out.size = [canvas.width, canvas.height];
    first.noteOn(64, 0); // ignored: no calibration yet
    out.countBeforeCalibration = first.barCount();
    first.setCalibration(calibration);
    for (const midi of [63, 64, 65]) first.noteOn(midi, 0);
    first.frame(0);
    first.frame(1000);
    out.firstCount = first.barCount();
    out.firstPixels = read();
    first.destroy();
    first.destroy(); // twice is harmless
    first.frame(1100); // and so is a late frame
    out.afterDestroy = read();

    const second = createBarRenderer(canvas, 640, 360, config);
    second.setCalibration(calibration);
    for (const midi of [63, 64, 65]) second.noteOn(midi, 5000);
    second.frame(5000);
    second.frame(6000);
    out.secondPixels = read();

    second.clear();
    second.frame(6016);
    out.afterClear = read();

    for (const midi of [63, 64, 65]) second.noteOn(midi, 6000);
    second.frame(6032);
    second.frame(7000);
    out.again = read();
    second.setCalibration(null);
    out.countAfterNullCalibration = second.barCount();
    second.frame(7016);
    out.afterNullCalibration = read();

    // A quad with no area cannot be used: treated as no calibration.
    second.setCalibration(calibration);
    second.noteOn(64, 7000);
    const flat = { x: 100, y: 100 };
    second.setCalibration({ ...calibration, quad: [flat, flat, flat, flat] });
    out.countAfterBadCalibration = second.barCount();
    second.frame(7100);

    // More bars than the instance buffer starts with.
    second.setCalibration(calibration);
    for (let i = 0; i < 700; i++) second.noteOn(21 + (i % 88), 8000 + i);
    for (let t = 8000; t < 8800; t += 16) second.frame(t);
    second.frame(9000);
    out.manyCount = second.barCount();
    out.manyPixels = read();
    second.destroy();
    canvas.remove();
    return out;
  });

  expect(result.size).toEqual([320, 180]);
  expect(result.countBeforeCalibration).toBe(0);
  expect(result.firstCount).toBe(3);
  expect(result.firstPixels).toBeGreaterThan(4000);
  expect(result.afterDestroy).toBe(0);
  expect(result.secondPixels).toBeGreaterThan(4000);
  expect(result.afterClear).toBe(0);
  expect(result.again).toBeGreaterThan(4000);
  expect(result.countAfterNullCalibration).toBe(0);
  expect(result.afterNullCalibration).toBe(0);
  expect(result.countAfterBadCalibration).toBe(0);
  // 700 note-ons over 88 keys: each re-trigger ends the bar before it.
  expect(result.manyCount).toBe(700);
  expect(result.manyPixels).toBeGreaterThan(4000);
  expect(errors).toEqual([]);
});

for (const suffix of ['', '&pedalLine=1']) {
  test(`pedal changes update the HUD without drawing light (query ${suffix || 'default'})`, async ({ page }) => {
    const errors = watchErrors(page);
    await openDemo(page, 'demo=1&demoScript=off' + suffix);
    const quad = await demoQuad(page);
    const edge = [21, 40, 60, 87, 108].map((midi) => keyColumn(quad, midi).above(0));
    for (const kind of ['on', 'off'] as const) {
      await page.evaluate((kind) => window.__pmidi.injectPedal({ kind, timeMs: performance.now() }), kind);
      await page.waitForTimeout(180);
      expect(await page.evaluate(() => window.__pmidi.pedalDown())).toBe(kind === 'on');
      for (const px of await probe(page, edge)) expect(px[3]).toBe(0);
    }
    expect(errors).toEqual([]);
  });
}

test('four adjacent treble keys stay separate in a diagonal shot', async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  await openDemo(page);
  const { videoWidth, videoHeight } = await page.evaluate(() => window.__pmidi.calibration()!);
  const quad = [[475, 307], [1721, 862], [1546, 977], [318, 346]].map(([x, y]) => ({
    x: x * videoWidth / 1920, y: y * videoHeight / 1080,
  })) as Quad;
  await page.evaluate(q => window.__pmidi.applyCalibration(q), quad);
  const chord = [77, 78, 79, 80];
  await inject(page, chord.map(midi => ({ kind: 'on', midi, agoMs: 400 })));
  const centres = chord.map(midi => keyColumn(quad, midi).above(0.025));
  for (const pixel of await probe(page, centres)) expect(pixel[3]).toBeGreaterThan(200);
  for (let i = 1; i < centres.length; i++) {
    const a = centres[i - 1], b = centres[i];
    const between = Array.from({ length: 15 }, (_, j) => ({
      x: a.x + (b.x - a.x) * (j + 1) / 16, y: a.y + (b.y - a.y) * (j + 1) / 16,
    }));
    const gap = Math.min(...(await probe(page, between)).map(p => p[3]));
    expect(gap).toBeLessThan(110);
  }
});

test('a held key survives calibration without a duplicate attack', async ({ page }) => {
  await openDemo(page);
  const quad = await demoQuad(page);
  await inject(page, [{ kind: 'on', midi: 60, agoMs: 500 }]);
  await page.locator('#recalibrate').click();
  await page.evaluate((quad) => {
    const app = window.__pmidi;
    app.injectNote({kind: 'on', midi: 64, timeMs: performance.now() - 300});
    app.applyCalibration(quad);
  }, quad);
  // Give the two bars time to travel 2 cm after resetting calibration.
  await page.waitForTimeout(1000 * 0.025 / RISE_MPS);
  const pixels = await probe(page, [60, 64].map((midi) => keyColumn(quad, midi).above(0.02)));
  for (const px of pixels) expect(px[3]).toBeGreaterThan(180);
  expect(await barCount(page)).toBe(2);
  expect(await page.evaluate(() => window.__pmidi.noteLog.length)).toBe(2);
});

/** Tell the page the player covers the left half of the picture, from now on. */
async function personOnLeft(page: Page): Promise<void> {
  await page.evaluate(() => {
    const width = 64;
    const height = 36;
    const data = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) data.fill(255, y * width, y * width + width / 2);
    window.__pmidi.injectPerson({ timeMs: performance.now(), width, height, data });
  });
  await frames(page);
}

test('the player stays in front of the bars when the camera is on their side', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  const quad = await demoQuad(page);
  const width = await page.evaluate(() => window.__pmidi.calibration()!.videoWidth);
  // Keys whose bars rise in the left and in the right half of the picture.
  const leftKey = [21, 40, 60, 80, 108].find((m) => keyColumn(quad, m).base.x < 0.4 * width)!;
  const rightKey = [108, 96, 84].find((m) => keyColumn(quad, m).base.x > 0.6 * width)!;
  await inject(page, [
    { kind: 'on', midi: leftKey, agoMs: 600 },
    { kind: 'on', midi: rightKey, agoMs: 600 },
  ]);
  const points = [keyColumn(quad, leftKey).above(0.03), keyColumn(quad, rightKey).above(0.03)];
  let [left, right] = await probe(page, points);
  expect(left[3]).toBeGreaterThan(200);
  expect(right[3]).toBeGreaterThan(200);

  await personOnLeft(page);
  [left, right] = await probe(page, points);
  expect(left[3]).toBeLessThan(8); // behind the player
  expect(right[3]).toBeGreaterThan(200);
  await shot(page, 'player-in-front');

  // Seen from beyond the keyboard (the back edge lower in the picture), the
  // bars are nearer the camera than the player and stay whole.
  const turned = [quad[3], quad[2], quad[1], quad[0]].map((p) => ({ x: p.x, y: p.y })) as Quad;
  await page.evaluate((q) => window.__pmidi.applyCalibration(q), turned);
  await inject(page, [{ kind: 'on', midi: leftKey, agoMs: 600 }]);
  await personOnLeft(page);
  const [behind] = await probe(page, [keyColumn(turned, leftKey).above(0.03)]);
  expect(behind[3]).toBeGreaterThan(200);
  expect(errors).toEqual([]);
});

test('a view of the past: bars from the strike, live picture untouched', async ({
  page,
}) => {
  const errors = watchErrors(page);
  await openDemo(page);
  const result = await page.evaluate(async () => {
    const path = '/src/render/bars.ts';
    const { createBarRenderer } = (await import(/* @vite-ignore */ path)) as {
      createBarRenderer: typeof import('../src/render/bars').createBarRenderer;
    };
    type Pt = { x: number; y: number };
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'position:fixed;left:0;top:0;width:320px;height:180px;z-index:99';
    document.body.append(canvas);
    const config = { riseSpeedMps: 0.12, fadeHeightM: 0.55, barDepthM: 0.02 };
    // 1.22 m of keyboard over 560 px: about 459 px per metre.
    const calibration = {
      quad: [
        { x: 40, y: 280 },
        { x: 600, y: 280 },
        { x: 620, y: 340 },
        { x: 20, y: 340 },
      ] as [Pt, Pt, Pt, Pt],
      up: { x: 0, y: -1 },
      videoWidth: 640,
      videoHeight: 360,
    };
    const PX_PER_M = 560 / 1.2192;

    /** Peak alpha across the narrow key lane at a point given in video pixels. */
    const alphaAt = (source: HTMLCanvasElement, x: number, y: number): number => {
      const copy = document.createElement('canvas');
      copy.width = source.width;
      copy.height = source.height;
      const ctx = copy.getContext('2d')!;
      ctx.drawImage(source, 0, 0);
      const px = Math.round((x / 640) * source.width);
      const py = Math.round((y / 360) * source.height);
      const data = ctx.getImageData(px - 1, py, 3, 1).data;
      return Math.max(data[3], data[7], data[11]);
    };
    /** A point `metres` above the back edge at the center of F4. */
    const above = (metres: number): [number, number] => [40 + 560 * (26.5 / 52), 280 - metres * PX_PER_M];
    const onEdge: [number, number] = [120, 280];

    const out: Record<string, number | number[]> = {};
    const bars = createBarRenderer(canvas, 640, 360, config);
    bars.setCalibration(calibration);
    const view = bars.openPastView(800);
    out.viewSize = [view.canvas.width, view.canvas.height];

    // Struck at 10 000, heard about at 10 160.
    bars.frame(10_150);
    bars.noteOn(65, 10_000);
    bars.frame(10_160);
    // A late report also starts at zero, including the 2 cm cap.
    out.liveStart = alphaAt(canvas, ...above(0.003));
    bars.frame(10_260);
    out.liveBarEarly = alphaAt(canvas, ...above(0.003));

    // The past view shows what should have been seen, moment by moment.
    view.draw(9_990);
    out.pastBefore = alphaAt(view.canvas, ...above(0.002)) + alphaAt(view.canvas, ...onEdge);
    view.draw(10_050);
    out.pastBarStart = alphaAt(view.canvas, ...above(0.003));
    view.draw(10_150);
    // Beyond the attack and the top of the slab.
    out.pastBarNotYet = alphaAt(view.canvas, ...above(0.085));
    view.draw(10_200);
    out.pastBarGrown = alphaAt(view.canvas, ...above(0.009));
    // Drawing the past leaves the live canvas as it was.
    out.liveAfterPast = alphaAt(canvas, ...above(0.003));

    bars.frame(10_300);

    // Released at 10 500. By 15 100 it has faded from the live picture, but
    // 600 ms earlier its last trace was still there.
    bars.noteOff(65, 10_500);
    bars.frame(10_500);
    view.draw(10_500);
    const fadeMs = (config.fadeHeightM / config.riseSpeedMps) * 1000;
    const gone = 10_500 + fadeMs;
    bars.frame(gone + 100);
    out.countAfterFade = bars.barCount();
    view.draw(gone - 500);
    // The bottom of the bar is 6 cm below the fade height; look just above it.
    out.pastFading = alphaAt(view.canvas, ...above(config.fadeHeightM - 0.05));
    view.draw(gone + 100);
    out.pastGone = alphaAt(view.canvas, ...above(config.fadeHeightM - 0.05));

    // Closing gives the WebGL context back: far more views can be opened
    // over a session than the browser allows contexts at once.
    view.close();
    view.close();
    view.draw(gone);
    for (let i = 0; i < 24; i++) {
      const again = bars.openPastView(500);
      again.draw(gone);
      again.close();
    }
    bars.noteOn(65, 20_000);
    bars.frame(20_000);
    bars.frame(20_500);
    out.liveAfterManyViews = alphaAt(canvas, ...above(0.03));
    out.contextLost = canvas.getContext('webgl2')?.isContextLost() ? 1 : 0;

    const last = bars.openPastView(500);
    bars.destroy();
    last.draw(20_400); // harmless after the renderer has gone
    last.close();
    canvas.remove();
    return out;
  });

  expect(result.viewSize).toEqual([640, 360]);
  expect(result.liveStart).toBe(0);
  expect(result.liveBarEarly).toBeGreaterThan(200);
  expect(result.pastBefore).toBe(0);
  expect(result.pastBarStart).toBe(0);
  expect(result.pastBarNotYet).toBeLessThan(84); // glow at most
  expect(result.pastBarGrown).toBeGreaterThan(200);
  expect(result.liveAfterPast).toBe(result.liveBarEarly);
  expect(result.countAfterFade).toBe(0);
  expect(result.pastFading).toBeGreaterThan(0);
  expect(result.pastGone).toBe(0);
  expect(result.liveAfterManyViews).toBeGreaterThan(200);
  expect(result.contextLost).toBe(0);
  expect(errors).toEqual([]);
});

test('the rendered tip travels six pixels per frame even with a thick cap and a repeat', async ({ page }) => {
  await page.goto('/');
  const samples = await page.evaluate(async () => {
    const path = '/src/render/bars.ts';
    const { createBarRenderer } = await import(path) as typeof import('../src/render/bars');
    const layout = '/src/keyboard/layout.ts';
    const { KEYBOARD_WIDTH_M } = await import(layout) as typeof import('../src/keyboard/layout');
    const width = KEYBOARD_WIDTH_M * 1000; // 1000 px/m at the back edge
    const canvas = document.createElement('canvas');
    const bars = createBarRenderer(canvas, 1280, 720, {
      riseSpeedMps: 0.18, fadeHeightM: 0.35, barDepthM: 0.02,
    });
    bars.setCalibration({
      quad: [{ x: 20, y: 520 }, { x: 20 + width, y: 520 },
        { x: 20 + width, y: 670 }, { x: 20, y: 670 }],
      up: { x: 0, y: -1 }, videoWidth: 1280, videoHeight: 720,
    });
    const gl = canvas.getContext('webgl2')!;
    const strip = new Uint8Array(128 * 4);
    const edges: number[][] = [];
    for (let frame = 0; frame <= 18; frame++) {
      const t = frame * 1000 / 30;
      if (frame === 0 || frame === 9) bars.noteOn(65, t); // F4
      if (frame === 15) bars.noteOff(65, t);
      bars.frame(t);
      gl.readPixels(Math.floor(20 + width * 26.5 / 52), 200, 1, 128, gl.RGBA, gl.UNSIGNED_BYTE, strip);
      const changes: number[] = [];
      let lit = false;
      for (let y = 0; y < 128; y++) {
        const next = strip[4 * y + 3] >= 128;
        if (next !== lit) changes.push(y);
        lit = next;
      }
      edges.push(changes);
    }
    bars.destroy();
    return edges;
  });
  expect(samples[0]).toEqual([]);
  for (let frame = 1; frame < 9; frame++) expect(samples[frame]).toEqual([0, frame * 6]);
  for (let frame = 10; frame <= 18; frame++) {
    const tip = (frame - 9) * 6;
    const bottom = Math.max(0, (frame - 15) * 6);
    expect(samples[frame]).toEqual([bottom, tip, tip + 4, frame * 6]);
  }
});

test('Bar width widens a held note in place and survives reload', async ({ page }) => {
  await openDemo(page);
  await expect(page.locator('#playback')).toBeHidden();
  const key = keyColumn(await demoQuad(page), 60);
  const point = key.above(0.03);
  const samples = [-6, 0, 6].map(dx => ({ x: point.x + dx, y: point.y }));
  await inject(page, [{ kind: 'on', midi: 60, agoMs: 350 }]);
  const before = await probe(page, samples);
  await page.locator('.fx-toggle').click();
  const slider = page.locator('[data-fx="barWidth"]');
  await expect(slider).toHaveValue('1');
  await slider.press('End');
  await frames(page);
  const after = await probe(page, samples);
  expect(before[1][3]).toBeGreaterThan(200);
  for (const i of [0, 2]) {
    expect(before[i][3]).toBeLessThan(100);
    expect(after[i][3]).toBeGreaterThan(200);
  }
  await page.reload();
  await expect(slider).toHaveValue('2');
});

test('Note reveal holds one picture still while the notes move through it', async ({ page }) => {
  const errors = watchErrors(page);
  await openDemo(page);
  await page.locator('.fx-toggle').click();
  await page.getByRole('button', { name: 'Aurora' }).click();
  await expect(page.locator('.fx-preview')).toBeVisible();
  // The centred crop covers rows 50..150. Its lower 30% is green on
  // the left and blue on the right. Red lies above, yellow below.
  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 350;
    canvas.height = 200;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = 'red';
    ctx.fillRect(0, 0, 350, 120);
    ctx.fillStyle = 'lime';
    ctx.fillRect(0, 120, 175, 30);
    ctx.fillStyle = 'blue';
    ctx.fillRect(175, 120, 175, 30);
    ctx.fillStyle = 'yellow';
    ctx.fillRect(0, 150, 350, 50);
    return canvas.toDataURL().split(',')[1];
  });
  await page.locator('[data-fx="revealImage"]').setInputFiles({
    name: 'bands.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64'),
  });
  await expect(page.locator('.fx-preview')).toHaveAttribute('src', /^data:image/);
  await page.reload();
  await expect(page.locator('.fx-preview')).toHaveAttribute('src', /^data:image/);
  await page.evaluate(() => window.__pmidi.setEffects({ glow: 0, thicknessM: 0 }));
  const quad = await demoQuad(page);
  const left = keyColumn(quad, 48);
  const right = keyColumn(quad, 76);
  const points = [left.above(0.04), right.above(0.04), left.above(0.14), keyColumn(quad, 60).above(0.04)];
  expect((await probe(page, points)).every(p => p[3] === 0)).toBe(true);
  await inject(page, [48, 76].map(midi => ({ kind: 'on', midi, agoMs: 1050 })));
  const [green, blue, red, gap] = await probe(page, points);
  expect(green[1]).toBeGreaterThan(240);
  expect(green[0] + green[2]).toBeLessThan(15);
  expect(blue[2]).toBeGreaterThan(240);
  expect(blue[0] + blue[1]).toBeLessThan(15);
  expect(red[0]).toBeGreaterThan(240);
  expect(red[1] + red[2]).toBeLessThan(15);
  expect(gap[3]).toBe(0);

  await inject(page, [{ kind: 'off', midi: 48, agoMs: 400 }]);
  const after = await probe(page, points);
  expect(after[0][3]).toBe(0);
  expect(after[2]).toEqual(red);
  await page.locator('.fx-toggle').click();
  await page.locator('[data-fx="revealPosition"]').press('End');
  const [yellow] = await probe(page, [points[1]]);
  expect(Math.min(yellow[0], yellow[1])).toBeGreaterThan(240);
  expect(yellow[2]).toBeLessThan(15);
  await page.getByRole('button', { name: 'Remove', exact: true }).click();
  expect((await probe(page, [points[1]]))[0][2]).toBeGreaterThan(200);
  expect(errors).toEqual([]);
});
