/**
 * Hand tracking in the real page, in installed Chrome.
 *
 *   - Without the model files the page says how to get them and carries on.
 *   - With them (scripts/fetch_hand_model.sh; skipped otherwise) the tracker
 *     runs on the camera, off the main thread, and its debug layer does not
 *     get in the way of the pointer.
 *   - With a real top-view clip (data/eval/bach-italian, see data/eval/README.md;
 *     skipped when it is not there) the hands are found, notes under them
 *     pass the hand check and notes far from them are dropped.
 *
 * Run from web/:  PMIDI_WEB_PORT=5175 npx playwright test e2e/hands.spec.ts
 */

import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Page } from '@playwright/test';
import type { HandTrackerCounters } from '../src/hands/handTracker';
import type { Quad } from '../src/keyboard/homography';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(HERE, '..');
const REPO = path.resolve(WEB_DIR, '..');

const MODEL = path.join(WEB_DIR, 'public/models/hand_landmarker.task');
const WASM = path.join(WEB_DIR, 'public/mediapipe/wasm/vision_wasm_module_internal.wasm');
const haveAssets = existsSync(MODEL) && existsSync(WASM);

/** The clip may sit in this checkout or, from a worktree, in the main one. */
const EVAL_DIRS = [
  process.env.PMIDI_EVAL_DIR,
  path.join(REPO, 'data/eval'),
  path.resolve(REPO, '../../data/eval'),
].filter((dir): dir is string => Boolean(dir));
const clipDir = EVAL_DIRS.map((dir) => path.join(dir, 'bach-italian')).find((dir) =>
  ['video.mp4', 'truth.json', 'calibration.json'].every((name) => existsSync(path.join(dir, name))),
);

/** No note server is needed: notes are injected. Nothing listens here. */
const NO_SERVER = 'server=ws://localhost:8799/ws';

type Counted = { counters(): HandTrackerCounters };

function counters(page: Page): Promise<HandTrackerCounters> {
  return page.evaluate(() => (window.__pmidi.hands as unknown as Counted).counters());
}

function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  return errors;
}

async function startCamera(page: Page, query: string): Promise<void> {
  await page.goto(`/?${NO_SERVER}&${query}`);
  await page.evaluate(() => localStorage.clear());
  await page.locator('#start').click();
  await expect(page.locator('body')).not.toHaveAttribute('data-phase', 'setup', { timeout: 15_000 });
}

/** A keyboard across the middle of the fake camera's picture. */
async function calibrate(page: Page): Promise<void> {
  await page.evaluate(() => {
    const video = document.querySelector<HTMLVideoElement>('#video')!;
    const w = video.videoWidth;
    const h = video.videoHeight;
    window.__pmidi.applyCalibration([
      { x: 0.1 * w, y: 0.45 * h },
      { x: 0.9 * w, y: 0.45 * h },
      { x: 0.9 * w, y: 0.6 * h },
      { x: 0.1 * w, y: 0.6 * h },
    ]);
  });
}

for (const [how, answer] of [
  ['absent', { status: 404, contentType: 'text/plain', body: 'not found' }],
  // What a development server sends for a file that is not there.
  ['answered with the page itself', { status: 200, contentType: 'text/html', body: '<!doctype html><title>pmidi</title>' }],
] as const) {
  test(`with the model ${how}, the page says how to get it and carries on`, async ({ page }) => {
    const errors = collectErrors(page);
    await page.route('**/models/hand_landmarker.task', (route) => route.fulfill(answer));
    await startCamera(page, 'showHands=1');

    await expect
      .poll(() => page.evaluate(() => window.__pmidi.hands.status().state), { timeout: 20_000 })
      .toBe('error');
    const status = await page.evaluate(() => window.__pmidi.hands.status());
    expect(status.error).toContain('scripts/fetch_hand_model.sh');
    expect(status.fps).toBe(0);
    await expect(page.locator('#hud')).toContainText('fetch_hand_model.sh');

    // Notes still get through, untouched.
    await calibrate(page);
    await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
    const drawn = await page.evaluate(() => {
      const w = window.__pmidi;
      w.injectDetected({ kind: 'on', midi: 60, timeMs: performance.now() });
      w.injectDetected({ kind: 'on', midi: 108, timeMs: performance.now() });
      return { log: w.noteLog.map((e) => e.midi), bars: w.barCount(), stats: w.fusion.stats() };
    });
    expect(drawn.log).toEqual([60, 108]);
    expect(drawn.bars).toBe(2);
    expect(drawn.stats).toMatchObject({ passed: 2, suppressed: 0 });
    expect(errors).toEqual([]);
  });
}

test('hands=0 leaves the tracker off', async ({ page }) => {
  const errors = collectErrors(page);
  await startCamera(page, 'hands=0&showHands=1');
  await page.waitForTimeout(500);
  expect(await page.evaluate(() => window.__pmidi.hands.status().state)).toBe('off');
  expect((await counters(page)).presented).toBe(0);
  expect(errors).toEqual([]);
});

test.describe('with the model installed', () => {
  test.skip(!haveAssets, 'run scripts/fetch_hand_model.sh to install the hand model');

  test('tracks the camera off the main thread, and its debug layer lets the pointer through', async ({ page }) => {
    const errors = collectErrors(page);
    const requests: string[] = [];
    page.on('request', (request) => requests.push(request.url()));
    await startCamera(page, 'showHands=1');

    await expect
      .poll(() => page.evaluate(() => window.__pmidi.hands.status().state), { timeout: 30_000 })
      .toBe('running');
    // Hand frames reach the fusion logic, stamped on the page's clock.
    await page.evaluate(() => {
      const w = window.__pmidi;
      const seen: { timeMs: number; nowMs: number; hands: number }[] = [];
      (window as unknown as { __frames: typeof seen }).__frames = seen;
      const original = w.fusion.handFrame.bind(w.fusion);
      w.fusion.handFrame = (frame) => {
        seen.push({ timeMs: frame.timeMs, nowMs: performance.now(), hands: frame.hands.length });
        original(frame);
      };
    });
    await expect.poll(async () => (await counters(page)).analysed, { timeout: 20_000 }).toBeGreaterThan(20);
    const frames = await page.evaluate(
      () => (window as unknown as { __frames: { timeMs: number; nowMs: number; hands: number }[] }).__frames,
    );
    expect(frames.length).toBeGreaterThan(5);
    for (let i = 0; i < frames.length; i++) {
      // When the frame was shown: just before its hands were reported.
      expect(frames[i].nowMs - frames[i].timeMs).toBeGreaterThan(-50);
      expect(frames[i].nowMs - frames[i].timeMs).toBeLessThan(1000);
      if (i > 0) expect(frames[i].timeMs).toBeGreaterThan(frames[i - 1].timeMs);
    }

    const count = await counters(page);
    expect(['GPU', 'CPU']).toContain(count.delegate);
    expect(count.presented).toBeGreaterThanOrEqual(count.analysed);
    await expect
      .poll(() => page.evaluate(() => window.__pmidi.hands.status().fps), { timeout: 5_000 })
      .toBeGreaterThan(3);
    await expect(page.locator('#hud')).toContainText(/\d seen, \d+ fps/);

    // The debug layer: one child of the stage, over the video, deaf to the pointer.
    const layer = page.locator('#stage > canvas.pmidi-hands-debug');
    await expect(layer).toHaveCount(1);
    expect(await layer.evaluate((el) => getComputedStyle(el).pointerEvents)).toBe('none');
    const boxes = await page.evaluate(() => {
      const box = (el: Element) => {
        const r = el.getBoundingClientRect();
        return [r.left, r.top, r.width, r.height].map(Math.round);
      };
      return {
        stage: box(document.querySelector('#stage')!),
        layer: box(document.querySelector('.pmidi-hands-debug')!),
      };
    });
    expect(boxes.layer).toEqual(boxes.stage);

    // Calibrating still works through it, and then the search region is drawn.
    await calibrate(page);
    await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
    await expect
      .poll(
        () =>
          page.evaluate(() => {
            const canvas = document.querySelector<HTMLCanvasElement>('.pmidi-hands-debug')!;
            const g = canvas.getContext('2d')!;
            const data = g.getImageData(0, 0, canvas.width, canvas.height).data;
            let inked = 0;
            for (let i = 3; i < data.length; i += 4) if (data[i] > 0) inked++;
            return inked;
          }),
        { timeout: 5_000 },
      )
      .toBeGreaterThan(100);
    await page.locator('#recalibrate').click();
    await expect(page.locator('body')).toHaveAttribute('data-phase', 'calibrate');
    // What the pointer meets in the middle of the stage is the calibration
    // overlay (or something drawn in it), not the debug layer on top of it.
    const hit = await page.evaluate(() => {
      const r = document.querySelector('#stage')!.getBoundingClientRect();
      const el = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      return { inOverlay: Boolean(el?.closest('#overlay')), debug: Boolean(el?.closest('.pmidi-hands-debug')) };
    });
    expect(hit).toEqual({ inOverlay: true, debug: false });
    await calibrate(page);

    // The fake camera shows no hands, so the hands have nothing to say about notes.
    const drawn = await page.evaluate(() => {
      const w = window.__pmidi;
      w.injectDetected({ kind: 'on', midi: 108, timeMs: performance.now() });
      return { log: w.noteLog.map((e) => e.midi), stats: w.fusion.stats() };
    });
    expect(drawn.log).toEqual([108]);
    expect(drawn.stats).toMatchObject({ passed: 1, suppressed: 0 });

    // Switching the layer off takes it away; stopping reports 'off'.
    await page.evaluate(() => window.__pmidi.hands.setDebug(false));
    await expect(layer).toHaveCount(0);
    await page.evaluate(() => window.__pmidi.hands.stop());
    expect(await page.evaluate(() => window.__pmidi.hands.status().state)).toBe('off');

    // Everything came from this page's own server.
    const origin = new URL(page.url()).origin;
    const foreign = requests.filter(
      (url) => /^https?:/.test(url) && !url.startsWith(origin),
    );
    expect(foreign).toEqual([]);
    expect(errors).toEqual([]);
  });

  test('without showHands there is no debug layer', async ({ page }) => {
    await startCamera(page, '');
    await expect
      .poll(() => page.evaluate(() => window.__pmidi.hands.status().state), { timeout: 30_000 })
      .toBe('running');
    await expect(page.locator('.pmidi-hands-debug')).toHaveCount(0);
    await page.evaluate(() => window.__pmidi.hands.setDebug(true));
    await expect(page.locator('#stage > canvas.pmidi-hands-debug')).toHaveCount(1);
  });

  test('on real footage: finds the hands, keeps notes under them, drops notes far away', async ({ page }) => {
    test.skip(!clipDir, 'no data/eval/bach-italian clip (see data/eval/README.md)');
    test.setTimeout(90_000);
    const errors = collectErrors(page);
    const quad = JSON.parse(readFileSync(path.join(clipDir!, 'calibration.json'), 'utf8')).quad as Quad;
    const truth = JSON.parse(readFileSync(path.join(clipDir!, 'truth.json'), 'utf8')) as {
      notes: { midi: number; onset: number; offset: number }[];
    };
    // Notes struck between 6 and 16 s into the clip, at least 0.7 s apart.
    const picked: { midi: number; onset: number }[] = [];
    for (const note of truth.notes) {
      if (note.onset < 6 || note.onset > 16) continue;
      if (picked.length && note.onset - picked[picked.length - 1].onset < 0.7) continue;
      picked.push({ midi: note.midi, onset: note.onset });
    }
    expect(picked.length).toBeGreaterThanOrEqual(8);

    // Half the notes in this test are made up, which is just what the safety
    // valve exists to catch; it is switched off so as to test the gate itself.
    await page.goto(`/?${NO_SERVER}&showHands=1&fusion.breakerRatio=2`);
    await page.evaluate(() => localStorage.clear());
    await page.locator('#file').setInputFiles(path.join(clipDir!, 'video.mp4'));
    await expect(page.locator('body')).not.toHaveAttribute('data-phase', 'setup', { timeout: 15_000 });
    await page.evaluate((corners) => window.__pmidi.applyCalibration(corners), quad);
    await expect
      .poll(() => page.evaluate(() => window.__pmidi.hands.status().state), { timeout: 30_000 })
      .toBe('running');

    // As the video passes each picked strike, report that note the way the
    // audio detector would (stamped about 120 ms after the strike), and with
    // it a note at the far end of the keyboard that nobody played.
    const result = await page.evaluate(
      ({ picked, delayMs }) =>
        new Promise<{ real: number[]; ghosts: number[]; drawn: number[]; before: number }>((resolve) => {
          const w = window.__pmidi;
          const video = document.querySelector<HTMLVideoElement>('#video')!;
          const before = w.noteLog.length;
          const real: number[] = [];
          const ghosts: number[] = [];
          let next = 0;
          const step = () => {
            const mediaS = video.currentTime;
            while (next < picked.length && mediaS >= picked[next].onset + delayMs / 1000 + 0.05) {
              const { midi, onset } = picked[next++];
              const stamp = performance.now() - (mediaS - onset) * 1000 + delayMs;
              const ghost = midi < 64 ? 108 : 21;
              w.injectDetected({ kind: 'on', midi, timeMs: stamp });
              w.injectDetected({ kind: 'on', midi: ghost, timeMs: stamp });
              w.injectDetected({ kind: 'off', midi, timeMs: stamp + 100 });
              w.injectDetected({ kind: 'off', midi: ghost, timeMs: stamp + 100 });
              real.push(midi);
              ghosts.push(ghost);
            }
            if (next < picked.length && !video.ended) {
              requestAnimationFrame(step);
            } else {
              // Give a late hand frame the chance to bring a note back.
              setTimeout(
                () =>
                  resolve({
                    real,
                    ghosts,
                    before,
                    drawn: w.noteLog.slice(before).filter((e) => e.kind === 'on').map((e) => e.midi),
                  }),
                600,
              );
            }
          };
          requestAnimationFrame(step);
        }),
      { picked, delayMs: 120 },
    );

    const count = await counters(page);
    const stats = await page.evaluate(() => window.__pmidi.fusion.stats());
    const twoHands = (count.byHands[2] ?? 0) / count.analysed;
    console.log(
      `hands: ${count.delegate}, ${count.analysed} of ${count.presented} frames analysed, ` +
        `two hands in ${(100 * twoHands).toFixed(1)}%, model ${(count.modelMs / count.analysed).toFixed(1)} ms/frame; ` +
        `real notes kept ${result.real.filter((m) => result.drawn.includes(m)).length}/${result.real.length}, ` +
        `far notes dropped ${result.ghosts.length - result.drawn.filter((m) => m === 21 || m === 108).length}/${result.ghosts.length}; ` +
        `fusion ${JSON.stringify(stats)}`,
    );

    expect(count.analysed).toBeGreaterThan(60);
    expect(twoHands).toBeGreaterThan(0.8);
    // Every note that was really played is kept.
    expect(result.real.length).toBe(picked.length);
    const drawnReal = result.drawn.filter((midi) => midi !== 21 && midi !== 108);
    expect(drawnReal.sort()).toEqual([...result.real].sort());
    // Notes nobody played, far from both hands, are dropped. A tracker
    // dropout lets one through, never the other way round.
    const ghostsDrawn = result.drawn.length - drawnReal.length;
    expect(ghostsDrawn).toBeLessThanOrEqual(Math.floor(result.ghosts.length * 0.2));
    expect(stats.suppressed).toBeGreaterThanOrEqual(Math.ceil(result.ghosts.length * 0.8));
    expect(errors).toEqual([]);
  });
});
