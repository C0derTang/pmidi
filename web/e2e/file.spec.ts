/**
 * Playing a recorded video file in place of the camera and microphone: its
 * sound goes through the real note server and the notes come back as bars.
 *
 * Needs the model weights and the generated piano fixture; skips otherwise.
 */

import { resolveNotes } from './resolveNotes';
import { expect, test } from '@playwright/test';
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { connect } from 'node:net';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, '../..');
const serverDir = resolve(repo, 'server');
const model = resolve(serverDir, 'models/model-180000.pt');
const fixtureWav = resolve(serverDir, 'tests/fixtures/generated/piano_e2e.wav');
const fixtureJson = resolve(serverDir, 'tests/fixtures/generated/piano_e2e.json');
const generatedDir = resolve(here, 'fixtures/generated');
const clip = resolve(generatedDir, 'piano_e2e_clip.mp4');

const WS_PORT = Number(process.env.PMIDI_WS_PORT ?? 8769) + 1;
// No artificial head start for the detector.
const LEAD_IN_S = 0;

const ready = existsSync(model) && existsSync(fixtureWav) && existsSync(fixtureJson);

function waitForPort(port: number, timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  return new Promise((resolvePort, reject) => {
    const attempt = () => {
      const socket = connect(port, '127.0.0.1');
      socket.once('connect', () => {
        socket.destroy();
        resolvePort();
      });
      socket.once('error', () => {
        socket.destroy();
        if (Date.now() > deadline) reject(new Error(`port ${port} never opened`));
        else setTimeout(attempt, 250);
      });
    };
    attempt();
  });
}

let server: ChildProcess | undefined;

test.beforeAll(async () => {
  test.skip(!ready, 'model weights or piano fixture missing');
  mkdirSync(generatedDir, { recursive: true });
  // A moving test picture with the piano fixture as its sound.
  const made = spawnSync(
    'ffmpeg',
    [
      '-y', '-loglevel', 'error',
      '-f', 'lavfi', '-i', 'testsrc2=size=1280x720:rate=30',
      '-i', fixtureWav,
      '-af', `adelay=${LEAD_IN_S * 1000}:all=1,apad=pad_dur=3`,
      '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
      '-c:a', 'aac', '-b:a', '192k', '-ar', '48000',
      '-shortest', clip,
    ],
    { encoding: 'utf8' },
  );
  if (made.status !== 0) throw new Error(`ffmpeg failed: ${made.stderr}`);

  server = spawn(
    'uv',
    ['run', 'python', '-m', 'pmidi_server.app', '--port', String(WS_PORT), '--no-pedal'],
    { cwd: serverDir, stdio: 'ignore' },
  );
  await waitForPort(WS_PORT, 60_000);
});

test.afterAll(() => {
  server?.kill('SIGTERM');
});

test('a recorded file plays through the detector', async ({ page }) => {
  const raw = JSON.parse(readFileSync(fixtureJson, 'utf8'));
  const truth: { midi: number; onset: number; offset: number }[] = (
    Array.isArray(raw) ? raw : raw.notes
  ).sort((a: { onset: number }, b: { onset: number }) => a.onset - b.onset);
  const lastOffset = Math.max(...truth.map((n) => n.offset));
  test.setTimeout((LEAD_IN_S + lastOffset + 40) * 1000);

  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));

  await page.goto(`/?server=ws://localhost:${WS_PORT}/ws&hands=0`);
  await page.evaluate(() => localStorage.clear());
  await page.locator('#file').setInputFiles(clip);
  await expect(page.locator('body')).not.toHaveAttribute('data-phase', 'setup', { timeout: 15_000 });
  await expect(page.locator('#video')).toHaveJSProperty('paused', true);
  await expect(page.locator('#video')).toHaveJSProperty('currentTime', 0);
  await page.evaluate(() => {
    const w = window.__pmidi;
    w.applyCalibration([
      { x: 80, y: 560 },
      { x: 1200, y: 560 },
      { x: 1250, y: 690 },
      { x: 30, y: 690 },
    ]);
  });

  await page.waitForFunction(() => document.querySelector<HTMLVideoElement>('#video')!.ended, null, {
    timeout: (LEAD_IN_S + lastOffset + 20) * 1000,
  });
  await page.waitForTimeout(1500);

  const { log, status } = await page.evaluate(() => ({
    log: window.__pmidi.noteLog,
    status: window.__pmidiCapture!.status(),
  }));
  expect(status.state).not.toBe('error');
  const { ons, unended } = resolveNotes(log);
  expect(unended).toBe(0);
  expect(ons[0]?.midi).toBe(truth[0].midi);
  console.log('detected onsets:', ons.map((e) => e.midi).join(' '));
  console.log('expected onsets:', truth.map((n) => n.midi).join(' '));
  expect(ons.length).toBeGreaterThan(0);

  const t0 = ons[0].timeMs / 1000 - truth[0].onset;
  const unmatched = [...ons];
  let hits = 0;
  for (const note of truth) {
    const index = unmatched.findIndex(
      (e) => e.midi === note.midi && Math.abs(e.timeMs / 1000 - t0 - note.onset) <= 0.25,
    );
    if (index >= 0) {
      unmatched.splice(index, 1);
      hits++;
    }
  }
  console.log(`recall ${(hits / truth.length).toFixed(2)}, precision ${(hits / ons.length).toFixed(2)}`);
  expect(hits / truth.length).toBeGreaterThanOrEqual(0.9);
  expect(hits / ons.length).toBeGreaterThanOrEqual(0.8);
  // EOF ends the original capture tracks. Seeking must create a fresh
  // detector session and reuse the existing keyboard calibration.
  const video = page.locator('#video');
  const duration = await video.evaluate(v => (v as HTMLVideoElement).duration);
  const back = page.getByRole('button', { name: 'Back 10 s' });
  await expect(page.getByRole('button', { name: 'Replay' })).toBeVisible();
  await back.click();
  await expect(back).toBeEnabled({ timeout: 10000 });
  const rewound = await video.evaluate(v => (v as HTMLVideoElement).currentTime);
  expect(rewound).toBeGreaterThanOrEqual(duration - 10.1);
  expect(rewound).toBeLessThan(duration - 9);
  await page.locator('#restart').click();
  await expect(back).toBeEnabled({ timeout: 10000 });
  await expect(video).toHaveJSProperty('paused', false);
  await page.waitForFunction(n => window.__pmidi.noteLog.slice(n).some(e => e.kind === 'on' && e.midi === 60),
    log.length, { timeout: 5000 });
  expect(await video.evaluate(v => (v as HTMLVideoElement).currentTime)).toBeLessThan(5);
  expect(errors).toEqual([]);
});
