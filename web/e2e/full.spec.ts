/**
 * Whole pipeline, real model: a piano recording is played into Chrome as the
 * fake microphone, streamed to the real note server, and the detected notes
 * must come back and be drawn as bars.
 *
 * Needs the model weights (scripts/fetch_model.sh) and the generated piano
 * fixture; skips when either is missing.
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
const paddedWav = resolve(generatedDir, 'piano_e2e_padded.wav');
const shotsDir = resolve(repo, 'web/test-results/full');

const WS_PORT = Number(process.env.PMIDI_WS_PORT ?? 8769);
/** Silence added before the recording so the socket is up before any note. */
const LEAD_IN_S = 4;

interface TruthNote {
  midi: number;
  onset: number;
  offset: number;
}

const ready = existsSync(model) && existsSync(fixtureWav) && existsSync(fixtureJson);

function loadTruth(): TruthNote[] {
  const raw = JSON.parse(readFileSync(fixtureJson, 'utf8'));
  const notes: TruthNote[] = Array.isArray(raw) ? raw : raw.notes;
  return [...notes].sort((a, b) => a.onset - b.onset || a.midi - b.midi);
}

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

test.use({
  launchOptions: {
    args: [
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
      '--autoplay-policy=no-user-gesture-required',
      `--use-file-for-fake-audio-capture=${paddedWav}%noloop`,
    ],
  },
});

let server: ChildProcess | undefined;

test.beforeAll(async () => {
  test.skip(!ready, 'model weights or piano fixture missing');
  mkdirSync(generatedDir, { recursive: true });
  mkdirSync(shotsDir, { recursive: true });
  const pad = spawnSync(
    'ffmpeg',
    ['-y', '-loglevel', 'error', '-i', fixtureWav, '-af', `adelay=${LEAD_IN_S * 1000}:all=1,apad=pad_dur=3`, '-ar', '48000', '-ac', '1', '-c:a', 'pcm_s16le', paddedWav],
    { encoding: 'utf8' },
  );
  if (pad.status !== 0) throw new Error(`ffmpeg failed: ${pad.stderr}`);

  server = spawn('uv', ['run', 'python', '-m', 'pmidi_server.app', '--port', String(WS_PORT)], {
    cwd: serverDir,
    stdio: 'ignore',
  });
  await waitForPort(WS_PORT, 60_000);
});

test.afterAll(() => {
  server?.kill('SIGTERM');
});

test('a piano recording becomes the right bars', async ({ page }) => {
  const truth = loadTruth();
  const lastOffset = Math.max(...truth.map((n) => n.offset));
  test.setTimeout((LEAD_IN_S + lastOffset + 30) * 1000);

  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));

  await page.goto(`/?server=ws://localhost:${WS_PORT}/ws`);
  await page.evaluate(() => localStorage.clear());
  await page.locator('#start').click();
  await expect(page.locator('body')).not.toHaveAttribute('data-phase', 'setup', { timeout: 15_000 });

  // Skip manual calibration: a keyboard across the lower part of the frame.
  await page.evaluate(() => {
    const cal = window.__pmidi;
    const video = document.querySelector<HTMLVideoElement>('#video')!;
    const w = video.videoWidth;
    const h = video.videoHeight;
    cal.applyCalibration([
      { x: w * 0.06, y: h * 0.8 },
      { x: w * 0.94, y: h * 0.8 },
      { x: w * 0.98, y: h * 0.95 },
      { x: w * 0.02, y: h * 0.95 },
    ]);
  });
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');

  // Watch the whole recording, sampling how many bars are on screen.
  const totalMs = (LEAD_IN_S + lastOffset + 4) * 1000;
  const started = Date.now();
  let maxBars = 0;
  let shot = 0;
  while (Date.now() - started < totalMs) {
    await page.waitForTimeout(500);
    const bars = await page.evaluate(() => window.__pmidi.barCount());
    maxBars = Math.max(maxBars, bars);
    if (bars > 0 && shot < 6 && (Date.now() - started) % 3000 < 500) {
      await page.screenshot({ path: resolve(shotsDir, `bars-${shot++}.png`) });
    }
  }

  const log = await page.evaluate(() => window.__pmidi.noteLog.map((e) => ({ ...e })));
  const { ons, unended } = resolveNotes(log);
  console.log('detected onsets:', ons.map((e) => e.midi).join(' '));
  console.log('expected onsets:', truth.map((n) => n.midi).join(' '));

  // Line the detected timeline up with the recording using the first onset.
  expect(ons.length).toBeGreaterThan(0);
  const t0 = ons[0].timeMs / 1000 - truth[0].onset;
  const TOLERANCE_S = 0.25;
  const unmatched = [...ons];
  let hits = 0;
  for (const note of truth) {
    const index = unmatched.findIndex(
      (e) => e.midi === note.midi && Math.abs(e.timeMs / 1000 - t0 - note.onset) <= TOLERANCE_S,
    );
    if (index >= 0) {
      unmatched.splice(index, 1);
      hits++;
    }
  }
  const recall = hits / truth.length;
  const precision = hits / ons.length;
  console.log(`recall ${recall.toFixed(2)}, precision ${precision.toFixed(2)}, max bars ${maxBars}`);

  expect(recall).toBeGreaterThanOrEqual(0.9);
  expect(precision).toBeGreaterThanOrEqual(0.8);
  // Every note that started also ended, and bars were actually drawn.
  expect(unended).toBe(0);
  expect(maxBars).toBeGreaterThan(0);
  expect(errors).toEqual([]);
});
