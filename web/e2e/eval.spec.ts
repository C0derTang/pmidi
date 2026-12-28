/**
 * Full evaluation on real performances: each clip in data/eval/ (see
 * scripts/fetch_eval_data.sh) is played through the page as a recorded file,
 * with the real note server behind it, and everything the page logged is
 * written to a JSON file for server/tools/eval_browser.py to score against
 * the clip's truth.json.
 *
 * With a second-pass detector on the server (hello's `refine`), both note
 * logs also hold its corrections in the order they arrived: events of kind
 * 'retract' (taking back the earlier 'on' with the same midi and timeMs),
 * and late 'on'/'off' events dated in the past. The scorer applies them.
 * Every logged event also carries `loggedMs`, when it reached the log.
 *
 * Not part of the normal test run: it takes as long as the clips do (about
 * six minutes) and needs the downloaded clips and the model weights.
 *
 *   cd web
 *   PMIDI_EVAL=1 PMIDI_WEB_PORT=5176 npx playwright test e2e/eval.spec.ts
 *
 * Environment:
 *   PMIDI_EVAL=1            run it at all
 *   PMIDI_WEB_PORT          port of the Vite server (playwright.config.ts); must be set
 *   PMIDI_EVAL_WS_PORT      port for the note server started here (default 8773)
 *   PMIDI_EVAL_DIR          folder of clips (default data/eval of this checkout,
 *                           else of the main checkout when this is a git worktree)
 *   PMIDI_EVAL_CLIPS        comma-separated clip names (default: all)
 *   PMIDI_EVAL_SET          server settings, comma-separated: "input_gain=0.5,pedal.x=1"
 *   PMIDI_EVAL_QUERY        extra page settings: "hands=0" or "fusion.gateKeys=4&barOffsetMs=0"
 *   PMIDI_EVAL_OUT          where the dumps go (default web/test-results/eval)
 *   PMIDI_EVAL_LABEL        suffix for the dump names, to keep runs apart
 *   PMIDI_EVAL_SCORE=0      do not run the scorer afterwards
 */

import { expect, test } from '@playwright/test';
import { spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { connect } from 'node:net';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ONLINE_AMT_DELAY_MS } from '../src/capture/timeline';
import { DEFAULT_RECORD_SETTINGS, recordDelayMs } from '../src/record/recorder';

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, '../..');
const serverDir = resolve(repo, 'server');
const model = resolve(serverDir, 'models/model-180000.pt');

const enabled = process.env.PMIDI_EVAL === '1';
const WS_PORT = Number(process.env.PMIDI_EVAL_WS_PORT ?? 8773);
const outDir = resolve(process.env.PMIDI_EVAL_OUT ?? resolve(here, '../test-results/eval'));
const label = process.env.PMIDI_EVAL_LABEL ? `.${process.env.PMIDI_EVAL_LABEL}` : '';
const serverSettings = (process.env.PMIDI_EVAL_SET ?? '')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);
const extraQuery = (process.env.PMIDI_EVAL_QUERY ?? '').replace(/^[?&]+/, '');

/** data/eval of this checkout, or of the main checkout when this is a worktree. */
function evalDir(): string {
  if (process.env.PMIDI_EVAL_DIR) return resolve(process.env.PMIDI_EVAL_DIR);
  const local = resolve(repo, 'data/eval');
  if (existsSync(local)) return local;
  const git = spawnSync('git', ['-C', repo, 'rev-parse', '--path-format=absolute', '--git-common-dir'], {
    encoding: 'utf8',
  });
  if (git.status === 0) {
    const shared = resolve(git.stdout.trim(), '..', 'data/eval');
    if (existsSync(shared)) return shared;
  }
  return local;
}

interface Clip {
  name: string;
  dir: string;
  video: string;
  quad: { x: number; y: number }[];
  duration: number;
}

function findClips(): Clip[] {
  const root = evalDir();
  if (!existsSync(root)) return [];
  const wanted = (process.env.PMIDI_EVAL_CLIPS ?? '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  const clips: Clip[] = [];
  for (const name of readdirSync(root).sort()) {
    const dir = resolve(root, name);
    const files = ['video.mp4', 'calibration.json', 'truth.json'].map((f) => resolve(dir, f));
    if (!files.every((f) => existsSync(f))) continue;
    if (wanted.length > 0 && !wanted.includes(name)) continue;
    const calibration = JSON.parse(readFileSync(files[1], 'utf8'));
    const truth = JSON.parse(readFileSync(files[2], 'utf8'));
    clips.push({ name, dir, video: files[0], quad: calibration.quad, duration: truth.duration });
  }
  return clips;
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

const clips = enabled ? findClips() : [];
const dumps: string[] = [];
let server: ChildProcess | undefined;
let serverLog = '';

test.describe('real-performance evaluation', () => {
  test.skip(!enabled, 'set PMIDI_EVAL=1 to run the evaluation on the clips in data/eval');
  test.describe.configure({ mode: 'serial' });

  test.beforeAll(async () => {
    if (!enabled) return;
    if (!process.env.PMIDI_WEB_PORT) {
      throw new Error('set PMIDI_WEB_PORT (for example 5176) so the evaluation gets its own page server');
    }
    if (!existsSync(model)) throw new Error(`model weights missing at ${model}: run scripts/fetch_model.sh`);
    if (clips.length === 0) throw new Error(`no clips in ${evalDir()}: run scripts/fetch_eval_data.sh`);
    mkdirSync(outDir, { recursive: true });

    const args = ['run', 'python', '-m', 'pmidi_server.app', '--port', String(WS_PORT)];
    for (const setting of serverSettings) args.push('--set', setting);
    server = spawn('uv', args, { cwd: serverDir, stdio: ['ignore', 'pipe', 'pipe'] });
    const keep = (chunk: Buffer) => {
      serverLog = (serverLog + chunk.toString()).slice(-20_000);
    };
    server.stdout?.on('data', keep);
    server.stderr?.on('data', keep);
    await waitForPort(WS_PORT, 90_000);
  });

  test.afterAll(() => {
    server?.kill('SIGTERM');
    if (!enabled || dumps.length === 0 || process.env.PMIDI_EVAL_SCORE === '0') return;
    const scored = spawnSync('uv', ['run', 'python', '-m', 'tools.eval_browser', ...dumps], {
      cwd: serverDir,
      encoding: 'utf8',
      timeout: 600_000,
    });
    console.log(scored.stdout);
    if (scored.error) throw scored.error;
    expect(scored.status, `scorer failed:\n${scored.stderr}`).toBe(0);
  });

  // So that the file is never empty of tests when the evaluation is off.
  if (!enabled) test('plays the clips in data/eval', () => {});

  for (const clip of clips) {
    test(`plays ${clip.name}`, async ({ page }) => {
      test.setTimeout((clip.duration + 120) * 1000);
      const errors: string[] = [];
      page.on('pageerror', (error) => errors.push(error.message));

      // This benchmark measures real-time camera latency using a file.
      const query = [`server=ws://localhost:${WS_PORT}/ws`, 'fileAhead=0', extraQuery].filter(Boolean).join('&');
      await page.goto(`/?${query}`);
      await page.evaluate(() => localStorage.clear());
      await page.locator('#file').setInputFiles(clip.video);
      await expect(page.locator('body')).not.toHaveAttribute('data-phase', 'setup', { timeout: 30_000 });

      // The page must hold the file while calibration and model startup
      // are pending. A manual rewind here would hide a lost first attack.
      await expect(page.locator('#hud .pmidi-hud')).toHaveAttribute('data-state', 'streaming', { timeout: 30_000 });
      await page.waitForFunction(
        () => Number(document.querySelector<HTMLElement>('#hud .pmidi-hud')!.dataset.blocksSent ?? 0) > 20,
        null,
        { timeout: 30_000 },
      );
      // Capture metadata before EOF, when the stream may have shut down.
      const status = await page.evaluate(() => window.__pmidiCapture!.status());
      const recordSettings = { ...DEFAULT_RECORD_SETTINGS };
      const params = new URL(page.url()).searchParams;
      for (const key of Object.keys(recordSettings) as (keyof typeof recordSettings)[]) {
        const value = params.get(`record.${key}`);
        if (value !== null && Number.isFinite(Number(value))) recordSettings[key] = Number(value);
      }

      await page.evaluate((quad) => {
        const pmidi = window.__pmidi;

        // The page keeps only the newest few thousand events; keep them all,
        // with when each reached the log (`loggedMs`, the page's clock), which
        // says how late a correction came and when a retracted bar went.
        const kept: Record<string, unknown[]> = {};
        for (const name of ['rawNoteLog', 'noteLog', 'pedalLog', 'sustainLog'] as const) {
          kept[name] = [];
          const log = pmidi[name] as unknown[];
          log.length = 0;
          const push = log.push.bind(log);
          log.push = (...items: unknown[]) => {
            const loggedMs = performance.now();
            kept[name].push(...items.map((item) => ({ ...(item as object), loggedMs })));
            return push(...items);
          };
        }
        // When each video frame was shown, to place the clip on the page's clock.
        const frames: [number, number][] = [];
        const video = document.querySelector<HTMLVideoElement>('#video')!;
        if (!video.paused || video.currentTime > 0.04) throw new Error('Playback started before calibration');
        const onFrame = (_now: number, meta: { expectedDisplayTime: number; mediaTime: number }) => {
          frames.push([meta.expectedDisplayTime, meta.mediaTime]);
          video.requestVideoFrameCallback(onFrame);
        };
        video.requestVideoFrameCallback(onFrame);
        (window as unknown as { __eval: unknown }).__eval = { kept, frames };
        pmidi.applyCalibration(quad as Parameters<typeof pmidi.applyCalibration>[0]);
      }, clip.quad);

      await page.waitForFunction(() => !document.querySelector<HTMLVideoElement>('#video')!.paused);
      await page.waitForFunction(() => document.querySelector<HTMLVideoElement>('#video')!.ended, null, {
        timeout: (clip.duration + 60) * 1000,
        polling: 500,
      });
      // The last events are still on their way, the second-pass detector's
      // corrections a couple of seconds behind the rest.
      await page.waitForTimeout(4500);

      const dump = await page.evaluate(() => {
        const pmidi = window.__pmidi;
        const { kept, frames } = (
          window as unknown as {
            __eval: { kept: Record<string, unknown[]>; frames: [number, number][] };
          }
        ).__eval;
        // performance.now() at media time 0: the median over playback frames.
        const last = frames.length - 1;
        let from = last;
        while (from > 0 && frames[from - 1][1] <= frames[from][1]) from--;
        const zeros = frames
          .slice(from)
          .map(([shown, media]) => shown - media * 1000)
          .sort((a, b) => a - b);
        const video = document.querySelector<HTMLVideoElement>('#video')!;
        const hud = document.querySelector<HTMLElement>('#hud .pmidi-hud')!;
        return {
          videoZeroMs: zeros[Math.floor(zeros.length / 2)],
          videoZeroSpreadMs: zeros[Math.floor(zeros.length * 0.95)] - zeros[Math.floor(zeros.length * 0.05)],
          videoFramesShown: zeros.length,
          videoDurationS: video.duration,
          videoSize: [video.videoWidth, video.videoHeight],
          rawNoteLog: kept.rawNoteLog,
          noteLog: kept.noteLog,
          pedalLog: kept.pedalLog,
          sustainLog: kept.sustainLog,
          fusionStats: pmidi.fusion.stats(),
          handsStatus: pmidi.hands.status(),
          config: { ...pmidi.config },
          phase: pmidi.phase(),
          hud: { ...hud.dataset },
          hudError: hud.querySelector('[data-row="error"]')?.textContent ?? '',
          userAgent: navigator.userAgent,
        };
      });

      const file = resolve(outDir, `${clip.name}${label}.json`);
      writeFileSync(
        file,
        JSON.stringify(
          {
            clip: clip.name,
            clipDir: clip.dir,
            url: page.url(),
            serverSettings,
            refine: status.refine ?? null,
            noteTimestampCompensationMs: status.detector === 'online_amt' ? ONLINE_AMT_DELAY_MS : 0,
            recordingDelayMs: recordDelayMs(recordSettings, typeof status.refine === 'string'),
            quad: clip.quad,
            pageErrors: errors,
            ...dump,
          },
          null,
          1,
        ) + '\n',
      );
      dumps.push(file);
      const retracts = (log: unknown[]) => log.filter((e) => (e as { kind: string }).kind === 'retract').length;
      const hasOn = (log: unknown[]) => log.some((e) => (e as { kind: string }).kind === 'on');
      console.log(
        `${clip.name}: ${dump.rawNoteLog.length} detector events, ${dump.noteLog.length} drawn, ` +
          `refine ${status.refine ?? 'none'}: ${retracts(dump.rawNoteLog)} retracted by the server, ` +
          `${retracts(dump.noteLog)} of them drawn; ` +
          `${dump.pedalLog.length} pedal; fusion ${JSON.stringify(dump.fusionStats)}; ` +
          `hands ${JSON.stringify(dump.handsStatus)} -> ${file}`,
      );

      expect(dump.phase).toBe('play');
      expect(hasOn(dump.rawNoteLog), `no notes came back; server said:\n${serverLog}`).toBe(true);
      expect(hasOn(dump.noteLog), 'no notes reached the renderer').toBe(true);
      expect(dump.videoFramesShown).toBeGreaterThan(0);
      expect(dump.hud.state).not.toBe('error');
      expect(dump.hudError).toBe('');
      expect(errors).toEqual([]);
    });
  }
});
