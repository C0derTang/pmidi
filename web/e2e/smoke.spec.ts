import { expect, test } from '@playwright/test';

test('page loads in setup phase with no errors', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/');
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'setup');
  await expect(page.locator('#start')).toBeVisible();
  expect(errors).toEqual([]);
});

test('demo mode goes straight to play', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/?demo=1');
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
  expect(await page.evaluate(() => window.__pmidi.phase())).toBe('play');
  expect(await page.evaluate(() => window.__pmidi.calibration()?.quad.length)).toBe(4);
  expect(errors).toEqual([]);
});

test('performance mode hides everything but the picture and the bars', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/?demo=1&demoScript=off');
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
  await expect(page.locator('#panel')).toBeVisible();

  await page.locator('#performance').click();
  for (const id of ['#panel', '#hud', '#overlay']) await expect(page.locator(id)).toBeHidden();
  await expect(page.locator('#bars')).toBeVisible();
  // The way out shows while the pointer moves, then goes.
  await page.mouse.move(400, 300);
  await page.mouse.move(420, 320);
  await expect(page.locator('#perf-hint')).toHaveCSS('opacity', '1');
  await expect(page.locator('#perf-hint')).toHaveCSS('opacity', '0', { timeout: 5000 });

  // R still records, and says so with a small dot.
  await page.keyboard.press('r');
  await expect(page.locator('#perf-rec')).toBeVisible();
  await page.keyboard.press('r');

  await page.keyboard.press('Escape');
  await expect(page.locator('#panel')).toBeVisible();
  await expect(page.locator('#perf-rec')).toBeHidden();
  await page.keyboard.press('p');
  await expect(page.locator('#panel')).toBeHidden();
  await page.keyboard.press('p');
  await expect(page.locator('#panel')).toBeVisible();
  expect(errors).toEqual([]);
});
