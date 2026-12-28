/**
 * Calibration in a real browser, through demo mode (`/?demo=1`), which starts
 * in `play` with a calibration already set and an empty dark background.
 *
 * Screenshots go to test-results/calibration/ (not committed).
 */

import { mkdirSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';
import {
  homographyFromQuad,
  isValidQuad,
  project,
  type Calibration,
  type Pt,
  type Quad,
} from '../src/keyboard/homography';
import { KEYS } from '../src/keyboard/layout';

const SHOTS = 'test-results/calibration';
const VIDEO = { width: 1280, height: 720 };

/** The calibration every test starts from (applied in `open`). */
const DEMO_QUAD: Quad = [
  { x: 140, y: 520 },
  { x: 1140, y: 520 },
  { x: 1200, y: 640 },
  { x: 80, y: 640 },
];

/** A keyboard filmed square-on from above. */
const FLAT_QUAD: Quad = [
  { x: 90, y: 400 },
  { x: 1190, y: 400 },
  { x: 1190, y: 535 },
  { x: 90, y: 535 },
];

/** A keyboard filmed from beyond its left end: the high keys are far away. */
const STEEP_QUAD: Quad = [
  { x: 330, y: 250 },
  { x: 1010, y: 200 },
  { x: 1150, y: 262 },
  { x: 170, y: 640 },
];

test.beforeAll(() => {
  mkdirSync(SHOTS, { recursive: true });
});

async function open(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  // No scripted notes, and a fixed quad of our own so the test does not
  // depend on where the demo scene happens to draw its keyboard.
  await page.goto('/?demo=1&demoScript=off');
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
  await page.evaluate((quad) => window.__pmidi.applyCalibration(quad), DEMO_QUAD);
  return errors;
}

async function shot(page: Page, name: string): Promise<void> {
  await page.screenshot({ path: `${SHOTS}/${name}.png` });
}

function calibration(page: Page): Promise<Calibration | null> {
  return page.evaluate(() => window.__pmidi.calibration());
}

async function quadOf(page: Page): Promise<Quad> {
  const current = await calibration(page);
  if (!current) throw new Error('no calibration');
  return current.quad;
}

/** Video pixels -> viewport pixels, measured from the stage as displayed. */
async function toClient(page: Page, p: Pt): Promise<Pt> {
  const box = await page.locator('#stage').boundingBox();
  if (!box) throw new Error('stage is not laid out');
  return {
    x: box.x + (p.x / VIDEO.width) * box.width,
    y: box.y + (p.y / VIDEO.height) * box.height,
  };
}

async function clickVideo(page: Page, p: Pt): Promise<void> {
  const c = await toClient(page, p);
  await page.mouse.click(c.x, c.y);
}

/** Press at one video point, move in steps to another, release. */
async function dragVideo(page: Page, from: Pt, to: Pt): Promise<void> {
  const a = await toClient(page, from);
  const b = await toClient(page, to);
  await page.mouse.move(a.x, a.y);
  await page.mouse.down();
  await page.mouse.move((a.x + b.x) / 2, (a.y + b.y) / 2, { steps: 4 });
  await page.mouse.move(b.x, b.y, { steps: 4 });
  await page.mouse.up();
}

function expectPoint(actual: Pt, expected: Pt, tolerance = 1.5): void {
  expect(Math.abs(actual.x - expected.x)).toBeLessThan(tolerance);
  expect(Math.abs(actual.y - expected.y)).toBeLessThan(tolerance);
}

/**
 * Paint a keyboard into the demo's blank background canvas so that the
 * wireframe has something to be judged against in the screenshots.
 */
async function paintKeyboard(page: Page, quad: Quad): Promise<void> {
  const m = homographyFromQuad(quad);
  const box = (u0: number, u1: number, v0: number, v1: number): Pt[] => [
    project(m, u0, v0),
    project(m, u1, v0),
    project(m, u1, v1),
    project(m, u0, v1),
  ];
  const picture = {
    piano: box(-0.03, 1.03, -0.9, 1.08),
    whites: KEYS.filter((k) => !k.isBlack).map((k) => box(k.u0, k.u1, 0, 1)),
    blacks: KEYS.filter((k) => k.isBlack).map((k) => box(k.u0, k.u1, 0, k.v1)),
  };
  await page.evaluate((shapes) => {
    const canvas = document.querySelector<HTMLCanvasElement>('#stage > canvas:not(#bars)');
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) throw new Error('no demo background canvas');
    const fill = (points: { x: number; y: number }[], colour: string, stroke?: string): void => {
      ctx.beginPath();
      points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.closePath();
      ctx.fillStyle = colour;
      ctx.fill();
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    };
    ctx.fillStyle = '#5b5148';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    fill(shapes.piano, '#17120f');
    shapes.whites.forEach((key) => fill(key, '#ece8df', '#3a3632'));
    shapes.blacks.forEach((key) => fill(key, '#121212'));
  }, picture);
}

test('demo shows a faint 88-key wireframe and no handles while playing', async ({ page }) => {
  const errors = await open(page);
  const keys = page.locator('#overlay .pmidi-cal-key');
  await expect(keys).toHaveCount(88);
  await expect(page.locator('#overlay .pmidi-cal-key[data-black]')).toHaveCount(36);
  await expect(page.locator('#overlay .pmidi-cal-wire')).toHaveAttribute('opacity', '0.35');
  await expect(page.locator('#overlay .pmidi-cal-handle').first()).toBeHidden();
  await expect(keys.first()).toBeVisible();

  // Every key outline lies inside the calibrated quad.
  const extent = await page.evaluate(() => {
    const xs: number[] = [];
    const ys: number[] = [];
    document.querySelectorAll<SVGPolygonElement>('#overlay .pmidi-cal-key').forEach((key) => {
      for (const p of key.points) {
        xs.push(p.x);
        ys.push(p.y);
      }
    });
    return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  });
  expect(extent[0]).toBeCloseTo(80, 1);
  expect(extent[1]).toBeCloseTo(1200, 1);
  expect(extent[2]).toBeCloseTo(520, 1);
  expect(extent[3]).toBeCloseTo(640, 1);

  await shot(page, '01-play-faint-wireframe');

  // `w` hides and shows it.
  await page.keyboard.press('w');
  await expect(keys.first()).toBeHidden();
  await page.keyboard.press('w');
  await expect(keys.first()).toBeVisible();
  expect(errors).toEqual([]);
});

test('recalibrate: corners, body, arrow keys and bar direction', async ({ page }) => {
  const errors = await open(page);
  await paintKeyboard(page, DEMO_QUAD);
  await page.locator('#recalibrate').click();
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'calibrate');
  await expect(page.locator('#hint')).toContainText('Drag the corners');
  await expect(page.locator('#overlay .pmidi-cal-handle:visible')).toHaveCount(4);
  await expect(page.locator('#overlay .pmidi-cal-wire')).toHaveAttribute('opacity', '1');
  await expect(page.locator('#calib-confirm')).toBeEnabled();
  expect(await quadOf(page)).toEqual(DEMO_QUAD);
  await shot(page, '02-adjust-demo-quad');

  // Drag the back-left corner: only that corner moves, by the mouse's travel.
  await dragVideo(page, DEMO_QUAD[0], { x: 200, y: 470 });
  let quad = await quadOf(page);
  expectPoint(quad[0], { x: 200, y: 470 });
  expect(quad.slice(1)).toEqual(DEMO_QUAD.slice(1));

  // Grabbing a handle off-centre does not make it jump.
  await dragVideo(page, { x: 1145, y: 524 }, { x: 1105, y: 484 });
  quad = await quadOf(page);
  expectPoint(quad[1], { x: 1100, y: 480 });

  // A drag through the front edge would turn the quad inside out: the corner
  // stops at the last usable position instead.
  const before = quad;
  await dragVideo(page, quad[0], { x: 640, y: 700 });
  quad = await quadOf(page);
  expect(isValidQuad(quad)).toBe(true);
  expect(quad[0].y).toBeLessThan(640);
  expect(quad.slice(1)).toEqual(before.slice(1));

  // Put it back, then try to drag a front corner out of the picture.
  await dragVideo(page, quad[0], { x: 200, y: 470 });
  await dragVideo(page, DEMO_QUAD[3], { x: -300, y: 2000 });
  quad = await quadOf(page);
  expect(quad[3]).toEqual({ x: 0, y: 720 });
  await shot(page, '03-adjust-after-corner-drags');

  // Drag the body: every corner moves by the same amount.
  const start = quad;
  await dragVideo(page, { x: 640, y: 560 }, { x: 700, y: 520 });
  quad = await quadOf(page);
  quad.forEach((p, i) => expectPoint(p, { x: start[i].x + 60, y: start[i].y - 40 }));

  // Arrow keys now nudge the whole quad, since the body was touched last.
  await page.keyboard.press('ArrowLeft');
  let nudged = await quadOf(page);
  nudged.forEach((p, i) => expectPoint(p, { x: quad[i].x - 1, y: quad[i].y }, 1e-6));

  // Touch a corner without moving it; the arrow keys then nudge that corner.
  const corner = await toClient(page, nudged[2]);
  await page.mouse.click(corner.x, corner.y);
  expect(await quadOf(page)).toEqual(nudged);
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('Shift+ArrowDown');
  quad = await quadOf(page);
  expectPoint(quad[2], { x: nudged[2].x + 1, y: nudged[2].y + 10 }, 1e-6);
  expect([quad[0], quad[1], quad[3]]).toEqual([nudged[0], nudged[1], nudged[3]]);
  await expect(page.locator('#overlay .pmidi-cal-handle[data-active]')).toHaveAttribute(
    'data-corner',
    '2',
  );

  // The arrow at the middle of the back edge sets the direction bars rise.
  expect((await calibration(page))?.up).toEqual({ x: 0, y: -1 });
  const foot = { x: (quad[0].x + quad[1].x) / 2, y: (quad[0].y + quad[1].y) / 2 };
  const head = page.locator('#overlay .pmidi-cal-up-head path');
  const headBox = await head.boundingBox();
  if (!headBox) throw new Error('no arrowhead');
  const tip = { x: headBox.x + headBox.width / 2, y: headBox.y + headBox.height / 2 };
  await page.mouse.move(tip.x, tip.y);
  await page.mouse.down();
  await page.mouse.move(tip.x + 30, tip.y, { steps: 3 });
  await page.mouse.move(tip.x + 64, tip.y, { steps: 3 });
  await page.mouse.up();
  const up = (await calibration(page))?.up;
  if (!up) throw new Error('no calibration');
  expect(Math.hypot(up.x, up.y)).toBeCloseTo(1, 9);
  // Pulled 64 px to the right of a 64 px arrow: 45 degrees.
  expect(up.x).toBeCloseTo(Math.SQRT1_2, 1);
  expect(up.y).toBeCloseTo(-Math.SQRT1_2, 1);
  expect((await quadOf(page))[0]).toEqual(quad[0]);
  expect(foot.y).toBeLessThan(640);
  await shot(page, '04-adjust-bar-direction-tilted');

  const turned = await head.boundingBox();
  if (!turned) throw new Error('no arrowhead');
  await page.mouse.dblclick(turned.x + turned.width / 2, turned.y + turned.height / 2);
  expect((await calibration(page))?.up).toEqual({ x: 0, y: -1 });
  expect(errors).toEqual([]);
});

test('start over: two clicks, adjust, confirm, and the result is saved', async ({ page }) => {
  const errors = await open(page);
  await paintKeyboard(page, FLAT_QUAD);
  await page.locator('#recalibrate').click();
  await page.locator('#calib-reset').click();
  expect(await calibration(page)).toBeNull();
  await expect(page.locator('#calib-confirm')).toBeDisabled();
  await expect(page.locator('#hint')).toContainText('lowest key');
  await expect(page.locator('#overlay .pmidi-cal-key').first()).toBeHidden();
  await shot(page, '05-step-left');

  await clickVideo(page, FLAT_QUAD[3]);
  await expect(page.locator('#hint')).toContainText('highest key');
  expect(await calibration(page)).toBeNull();
  await expect(page.locator('#calib-confirm')).toBeDisabled();

  // Moving towards the right end previews what a click there would give.
  const partway = await toClient(page, { x: 900, y: 560 });
  await page.mouse.move(partway.x, partway.y, { steps: 3 });
  await expect(page.locator('#overlay .pmidi-cal-key').first()).toBeVisible();
  expect(await calibration(page)).toBeNull();
  await shot(page, '06-step-right-preview');

  await clickVideo(page, FLAT_QUAD[2]);
  await expect(page.locator('#hint')).toContainText('Drag the corners');
  await expect(page.locator('#calib-confirm')).toBeEnabled();
  const proposed = await quadOf(page);
  expectPoint(proposed[3], FLAT_QUAD[3]);
  expectPoint(proposed[2], FLAT_QUAD[2]);
  // Back edge up-screen of the front edge, at a keyboard's proportions.
  const depth = 1100 * (0.15 / 1.2225);
  expectPoint(proposed[0], { x: 90, y: 535 - depth });
  expectPoint(proposed[1], { x: 1190, y: 535 - depth });
  // For a camera straight above, that already sits on the painted keys.
  expect(Math.abs(proposed[0].y - FLAT_QUAD[0].y)).toBeLessThan(1);
  await shot(page, '07-adjust-proposed-flat');

  await page.locator('#calib-confirm').click();
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
  await expect(page.locator('#overlay .pmidi-cal-handle').first()).toBeHidden();
  await expect(page.locator('#overlay .pmidi-cal-key').first()).toBeVisible();
  expect((await calibration(page))?.quad).toEqual(proposed);

  // Confirm saved it; the module's own loader reads it back for this video
  // size only, and survives rubbish in storage.
  const modulePath = '/src/calibration/calibration.ts';
  const loaded = await page.evaluate(async (path) => {
    const mod = await import(/* @vite-ignore */ path);
    const same = mod.loadCalibration(1280, 720);
    const otherSize = mod.loadCalibration(1920, 1080);
    const key = Object.keys(localStorage).find((k) => k.includes('calibration'));
    if (!key) throw new Error('nothing was saved');
    const saved = localStorage.getItem(key);
    localStorage.setItem(key, '{"quad": "nonsense"');
    const broken = mod.loadCalibration(1280, 720);
    localStorage.setItem(key, saved ?? '');
    mod.clearCalibration();
    return { same, otherSize, broken, cleared: mod.loadCalibration(1280, 720) };
  }, modulePath);
  expect(loaded.same?.quad).toEqual(proposed);
  expect(loaded.same?.up).toEqual({ x: 0, y: -1 });
  expect(loaded.otherSize).toBeNull();
  expect(loaded.broken).toBeNull();
  expect(loaded.cleared).toBeNull();
  expect(errors).toEqual([]);
});

test('a strongly perspective keyboard: clicks, then back corners dragged into place', async ({
  page,
}) => {
  const errors = await open(page);
  await paintKeyboard(page, STEEP_QUAD);
  await page.locator('#recalibrate').click();
  await page.locator('#calib-reset').click();
  await clickVideo(page, STEEP_QUAD[3]);
  await clickVideo(page, STEEP_QUAD[2]);
  const proposed = await quadOf(page);
  expect(isValidQuad(proposed)).toBe(true);
  await shot(page, '08-perspective-proposed');

  await dragVideo(page, proposed[0], STEEP_QUAD[0]);
  await dragVideo(page, proposed[1], STEEP_QUAD[1]);
  const quad = await quadOf(page);
  quad.forEach((p, i) => expectPoint(p, STEEP_QUAD[i]));
  await shot(page, '09-perspective-aligned');

  await page.locator('#calib-confirm').click();
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
  await shot(page, '10-perspective-play');
  expect(errors).toEqual([]);
});

test('clicking the ends right-to-left puts the back edge below (camera beyond the piano)', async ({
  page,
}) => {
  const errors = await open(page);
  // The same keyboard turned half a turn in the picture.
  const turned = FLAT_QUAD.map((p) => ({ x: 1280 - p.x, y: 720 - p.y })) as Quad;
  await paintKeyboard(page, turned);
  await page.locator('#recalibrate').click();
  await page.locator('#calib-reset').click();
  await clickVideo(page, turned[3]);
  await clickVideo(page, turned[2]);
  const quad = await quadOf(page);
  quad.forEach((p, i) => expectPoint(p, turned[i]));
  expect(quad[0].y).toBeGreaterThan(quad[3].y);
  await shot(page, '11-far-side-camera');
  expect(errors).toEqual([]);
});

test('handles keep their size on screen whatever the scaling', async ({ page }) => {
  const errors = await open(page);
  await page.locator('#recalibrate').click();
  // A handle that is not the highlighted one (that one has a thicker ring).
  const ring = page.locator('#overlay .pmidi-cal-handle[data-corner="3"] .pmidi-cal-ring');

  // 9 px radius plus the stroke, and round, at every scale. Polled because
  // the overlay redraws in the frame after a resize.
  const expectRound = async (): Promise<void> => {
    await expect
      .poll(async () => {
        const box = await ring.boundingBox();
        return box ? Math.round(box.width) : 0;
      })
      .toBe(20);
    const box = await ring.boundingBox();
    expect(Math.abs((box?.width ?? 0) - (box?.height ?? 0))).toBeLessThan(0.5);
  };
  await expectRound();

  await page.setViewportSize({ width: 800, height: 700 });
  await expectRound();
  // The handle is still under the mouse where the corner is drawn.
  await dragVideo(page, DEMO_QUAD[1], { x: 1100, y: 480 });
  expectPoint((await quadOf(page))[1], { x: 1100, y: 480 });
  await shot(page, '12-small-window');

  // Force unequal scaling in x and y, which the stage never does by itself.
  await page.addStyleTag({
    content:
      '#stage { aspect-ratio: auto !important; width: 1100px !important; ' +
      'height: 330px !important; max-width: none !important; max-height: none !important; }',
  });
  await page.setViewportSize({ width: 1200, height: 500 });
  await expectRound();
  await dragVideo(page, { x: 1100, y: 480 }, { x: 1150, y: 500 });
  expectPoint((await quadOf(page))[1], { x: 1150, y: 500 });
  await shot(page, '13-squashed-stage');
  expect(errors).toEqual([]);
});
