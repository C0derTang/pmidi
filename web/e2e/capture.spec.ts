/**
 * Capture path end to end: Chrome's fake microphone -> worklet -> WebSocket
 * -> note server -> note events -> HUD.
 *
 * Starts its own servers:
 *   8766  the real server with the scripted detector (`--fake --no-refine`)
 *   8769  the same with its scripted refiner, which corrects notes late
 *   8768  e2e/tools/tone_server.py, which reports the pitch it hears
 *
 * Run from web/:  PMIDI_WEB_PORT=5175 npx playwright test e2e/capture.spec.ts
 */

import { spawn, type ChildProcess } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Page, type TestInfo } from '@playwright/test';
import config from '../playwright.config';
import type { AudioStream, AudioStreamStatus, CaptureStats } from '../src/capture/audioStream';
import { BLOCK_MS, type NoteEvent } from '../src/protocol';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(HERE, '..');
const SERVER_DIR = path.resolve(WEB_DIR, '..', 'server');
const FAKE_PORT = 8766;
const TONE_PORT = 8768;
const REFINE_PORT = 8769;
const BLOCKS_PER_SECOND = 1000 / BLOCK_MS; // 31.25

/** fake_detector.py: block index within the 64-block period -> events. */
const SCRIPT: [block: number, kind: 'on' | 'off', midi: number][] = [
  [0, 'on', 60],
  [12, 'off', 60],
  [16, 'on', 64],
  [28, 'off', 64],
  [32, 'on', 67],
  [44, 'off', 67],
  [48, 'on', 48],
  [48, 'on', 60],
  [48, 'on', 64],
  [48, 'on', 67],
  [60, 'off', 48],
  [60, 'off', 60],
  [60, 'off', 64],
  [60, 'off', 67],
];
const PERIOD = 64;

declare global {
  interface Window {
    /** performance.now() at which each noteLog entry was delivered. */
    __arrivals: number[];
    /** Test switches and handles installed by individual tests. */
    __allowResume: boolean;
    __micTracks: MediaStreamTrack[];
    __contexts: AudioContext[];
    __lifecycle: {
      audio: AudioStream;
      events: NoteEvent[];
      states: string[];
      open(): Promise<MediaStream>;
    };
  }
}

// ---------------------------------------------------------------------------
// Server processes

function portOpen(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const socket = net.connect({ port, host: '127.0.0.1' });
    socket.once('connect', () => {
      socket.destroy();
      resolve(true);
    });
    socket.once('error', () => resolve(false));
  });
}

async function waitForPort(port: number, open: boolean, timeoutMs = 30_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while ((await portOpen(port)) !== open) {
    if (Date.now() > deadline) {
      throw new Error(`port ${port} did not ${open ? 'open' : 'close'} within ${timeoutMs} ms`);
    }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
}

class ServerProcess {
  private child: ChildProcess | null = null;
  /** Lines the server printed to stdout since the last start. */
  lines: string[] = [];
  /** Everything it wrote to stderr (the server's log) since the last start. */
  log = '';

  constructor(
    private readonly args: string[],
    private readonly cwd: string,
    readonly port: number,
  ) {}

  async start(): Promise<void> {
    if (this.child) throw new Error('already running');
    if (await portOpen(this.port)) throw new Error(`port ${this.port} is already in use`);
    this.lines = [];
    this.log = '';
    // Its own process group, so stop() takes uv and the python under it.
    const child = spawn('uv', this.args, {
      cwd: this.cwd,
      detached: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    this.child = child;
    let pending = '';
    child.stdout?.on('data', (chunk: Buffer) => {
      pending += chunk.toString();
      const parts = pending.split('\n');
      pending = parts.pop() ?? '';
      this.lines.push(...parts.filter((line) => line.trim() !== ''));
    });
    child.stderr?.on('data', (chunk: Buffer) => {
      this.log += chunk.toString();
    });
    try {
      await waitForPort(this.port, true);
    } catch (error) {
      await this.stop();
      throw new Error(`${String(error)}\n${this.log}`);
    }
  }

  /** Kill at once, the way a crash would. */
  async stop(): Promise<void> {
    const child = this.child;
    this.child = null;
    if (!child || child.pid === undefined) return;
    const exited =
      child.exitCode !== null || child.signalCode !== null
        ? Promise.resolve()
        : new Promise<void>((resolve) => child.once('exit', () => resolve()));
    try {
      process.kill(-child.pid, 'SIGKILL');
    } catch {
      // Already gone.
    }
    await exited;
    await waitForPort(this.port, false);
  }
}

// Without the refiner: these tests are about the live stream, in order and on time.
const fakeServer = new ServerProcess(
  ['run', 'python', '-m', 'pmidi_server.app', '--fake', '--no-refine', '--port', String(FAKE_PORT)],
  SERVER_DIR,
  FAKE_PORT,
);
// With it (server/pmidi_server/fake_refine.py): every period, E4 in the
// closing chord is retracted and a C5 the live script lacks is added late.
const refineServer = new ServerProcess(
  ['run', 'python', '-m', 'pmidi_server.app', '--fake', '--port', String(REFINE_PORT)],
  SERVER_DIR,
  REFINE_PORT,
);
const toneServer = new ServerProcess(
  ['run', '--project', '../server', 'python', 'e2e/tools/tone_server.py', '--port', String(TONE_PORT)],
  WEB_DIR,
  TONE_PORT,
);

// ---------------------------------------------------------------------------
// Page helpers

function serverUrl(port: number): string {
  return `ws://localhost:${port}/ws`;
}

/**
 * Open the page pointed at a server and press Start. Returns a list that
 * collects page errors and unexpected reloads.
 */
async function startCapture(page: Page, port: number, extraQuery = ''): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  // Note when each event reaches the page, to compare with its timeMs. Set
  // up before any page script runs, by catching main.ts assigning __pmidi.
  await page.addInitScript(() => {
    const arrivals: number[] = [];
    window.__arrivals = arrivals;
    let debug: Window['__pmidi'] | undefined;
    Object.defineProperty(window, '__pmidi', {
      configurable: true,
      get: () => debug,
      set(value: Window['__pmidi']) {
        debug = value;
        const log = value.noteLog;
        const push = log.push.bind(log);
        log.push = (...items: NoteEvent[]): number => {
          for (let i = 0; i < items.length; i++) arrivals.push(performance.now());
          return push(...items);
        };
      },
    });
  });
  await page.goto(`/?server=${serverUrl(port)}${extraQuery}`);
  // A freshly started Vite dev server may reload the page once while it
  // settles; wait that out, then treat any later reload as a failure rather
  // than let it silently reset the page under the test.
  await page.waitForLoadState('networkidle');
  page.on('framenavigated', (frame) => {
    if (frame === page.mainFrame()) errors.push(`unexpected navigation to ${frame.url()}`);
  });
  await page.locator('#start').click();
  return errors;
}

function status(page: Page): Promise<AudioStreamStatus> {
  return page.evaluate(() => {
    if (!window.__pmidiCapture) throw new Error('capture debug handle missing');
    return window.__pmidiCapture.status();
  });
}

function stats(page: Page): Promise<CaptureStats> {
  return page.evaluate(() => {
    if (!window.__pmidiCapture) throw new Error('capture debug handle missing');
    return window.__pmidiCapture.stats();
  });
}

function notes(page: Page): Promise<{ log: NoteEvent[]; arrivals: number[]; now: number }> {
  return page.evaluate(() => ({
    log: window.__pmidi.noteLog.slice(),
    arrivals: window.__arrivals.slice(),
    now: performance.now(),
  }));
}

async function waitForState(page: Page, state: AudioStreamStatus['state'], timeout = 15_000): Promise<void> {
  await expect
    .poll(async () => (await status(page)).state, { timeout, intervals: [50] })
    .toBe(state);
}

/** Blocks sent per second, measured on the page's own clock. */
async function sendRate(page: Page, seconds: number): Promise<number> {
  const sample = () =>
    page.evaluate(() => ({
      t: performance.now(),
      n: window.__pmidiCapture?.status().blocksSent ?? 0,
    }));
  const a = await sample();
  await page.waitForTimeout(seconds * 1000);
  const b = await sample();
  return ((b.n - a.n) / (b.t - a.t)) * 1000;
}

/** Attach a screenshot to the report; also save it under $PMIDI_SCREENSHOT_DIR if that is set. */
async function snap(page: Page, testInfo: TestInfo, name: string): Promise<void> {
  const body = await page.screenshot();
  await testInfo.attach(name, { body, contentType: 'image/png' });
  const dir = process.env.PMIDI_SCREENSHOT_DIR;
  if (dir) {
    mkdirSync(dir, { recursive: true });
    writeFileSync(path.join(dir, `${name}.png`), body);
  }
}

const NOTES_VALUE = '#hud [data-row="notes"] .pmidi-hud-value';
const notesValue = (page: Page) => page.locator(NOTES_VALUE);

/** Wait (checking every frame, since notes are brief) for the HUD's notes to read `text`. */
async function waitForNotesText(page: Page, text: string): Promise<void> {
  await page.waitForFunction(
    ([selector, wanted]) => document.querySelector(selector)?.textContent === wanted,
    [NOTES_VALUE, text] as const,
    { polling: 'raf', timeout: 10_000 },
  );
}

/** Every successive text the HUD's notes readout shows, until `count` changes have been seen. */
function recordNotesTexts(page: Page, count: number): Promise<string[]> {
  return page.evaluate(
    ([selector, wanted]) =>
      new Promise<string[]>((resolve, reject) => {
        const node = document.querySelector(selector);
        if (!node) return reject(new Error('no notes readout'));
        const seen: string[] = [];
        const observer = new MutationObserver(() => {
          seen.push(node.textContent ?? '');
          if (seen.length >= wanted) {
            observer.disconnect();
            resolve(seen);
          }
        });
        observer.observe(node, { childList: true, characterData: true, subtree: true });
      }),
    [NOTES_VALUE, count] as const,
  );
}

// ---------------------------------------------------------------------------
// The fake microphone

/**
 * A sine tone as a 48 kHz mono 16-bit WAV.
 *
 * It has to outlast a test: Chrome restarts the file when it ends, and that
 * splice is audible as a click (a phase jump) even when the file holds a
 * whole number of cycles. Each getUserMedia call starts the file from the
 * top, and no test listens for anywhere near this long.
 */
function writeToneWav(file: string, freq: number, amplitude: number, seconds: number): void {
  const rate = 48000;
  const count = rate * seconds;
  const data = Buffer.alloc(count * 2);
  for (let i = 0; i < count; i++) {
    const value = amplitude * Math.sin((2 * Math.PI * freq * i) / rate);
    data.writeInt16LE(Math.round(value * 32767), i * 2);
  }
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + data.length, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // PCM
  header.writeUInt16LE(1, 22); // mono
  header.writeUInt32LE(rate, 24);
  header.writeUInt32LE(rate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(data.length, 40);
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, Buffer.concat([header, data]));
}

const TONE_HZ = 440;
const TONE_AMPLITUDE = 0.5;
const TONE_WAV = path.join(HERE, 'fixtures', 'generated', 'tone440.wav');
// Written when the file is loaded, so it exists before Chrome is launched.
writeToneWav(TONE_WAV, TONE_HZ, TONE_AMPLITUDE, 90);

// Chrome's fake microphone plays this file (looping) in every test here. The
// fake-server tests do not care what the audio is; the tone tests do. Launch
// options cannot differ between groups in one file, hence file-wide.
test.use({
  launchOptions: {
    args: [
      ...(config.use?.launchOptions?.args ?? []),
      `--use-file-for-fake-audio-capture=${TONE_WAV}`,
    ],
  },
});

// ---------------------------------------------------------------------------

test.describe('capture against the fake note server', () => {
  test.beforeAll(async () => {
    await fakeServer.start();
  });
  test.afterAll(async () => {
    await fakeServer.stop();
  });

  test('streams blocks at 31.25/s and receives the scripted notes with steady timestamps', async ({
    page,
  }, testInfo) => {
    const errors = await startCapture(page, FAKE_PORT);

    await waitForState(page, 'streaming');
    expect((await status(page)).detector).toBe('fake');
    // No calibration UI on this branch: the page waits in `calibrate`.
    expect(await page.evaluate(() => window.__pmidi.phase())).toBe('calibrate');

    const hud = page.locator('#hud .pmidi-hud');
    await expect(hud).toBeVisible();
    await expect(hud).toHaveAttribute('data-state', 'streaming');
    await expect(hud).toHaveAttribute('data-detector', 'fake');
    await expect(hud.locator('.pmidi-hud-state')).toHaveText('streaming');
    await expect(hud.locator('[data-row="status"] .pmidi-hud-value')).toHaveText('fake');
    await expect(hud.locator('[data-row="info"][data-label="bars"] .pmidi-hud-value')).toHaveText('0');
    await expect(hud.locator('[data-row="round-trip"] .pmidi-hud-value')).toHaveText(/^\d+ ms$/);

    // The HUD names what is sounding, lowest first, through two rounds of
    // the script: each single note, then the chord building up and letting go.
    const none = '\u2013';
    const round = [
      'C4', none, 'E4', none, 'G4', none,
      'C3', 'C3 C4', 'C3 C4 E4', 'C3 C4 E4 G4', 'C4 E4 G4', 'E4 G4', 'G4', none,
    ];
    const shown = await recordNotesTexts(page, round.length * 2);
    expect([...round, ...round, ...round].join(' | ')).toContain(shown.join(' | '));
    await waitForNotesText(page, 'C3 C4 E4 G4');
    await snap(page, testInfo, 'hud-chord');

    // Real time: 16000 / 512 blocks every second.
    const rate = await sendRate(page, 4);
    testInfo.annotations.push({ type: 'blocks per second', description: rate.toFixed(3) });
    expect(rate).toBeGreaterThan(BLOCKS_PER_SECOND * 0.97);
    expect(rate).toBeLessThan(BLOCKS_PER_SECOND * 1.03);

    // Three full periods of the script, in order, from the very first block.
    const wanted = SCRIPT.length * 3;
    await expect
      .poll(async () => (await notes(page)).log.length, { timeout: 15_000 })
      .toBeGreaterThanOrEqual(wanted);
    const { log, arrivals } = await notes(page);
    const got = log.slice(0, wanted);
    const expected = Array.from({ length: wanted }, (_, i) => {
      const [block, kind, midi] = SCRIPT[i % SCRIPT.length];
      return { kind, midi, block: block + PERIOD * Math.floor(i / SCRIPT.length) };
    });
    expect(got.map(({ kind, midi }) => ({ kind, midi }))).toEqual(
      expected.map(({ kind, midi }) => ({ kind, midi })),
    );

    // timeMs is when the block began, on the performance.now() clock:
    //  - it never runs backwards;
    //  - the reply cannot arrive before the block has ended, one BLOCK_MS
    //    after it began, and should not take long;
    //  - events N blocks apart are N * 32 ms apart, to within a couple of ms
    //    (the audio clock, not message arrival, sets the spacing).
    const lags: number[] = [];
    const spacingErrors: number[] = [];
    for (let i = 0; i < wanted; i++) {
      if (i > 0) expect(got[i].timeMs).toBeGreaterThanOrEqual(got[i - 1].timeMs);
      lags.push(arrivals[i] - got[i].timeMs);
      const sinceFirst = (expected[i].block - expected[0].block) * BLOCK_MS;
      spacingErrors.push(got[i].timeMs - got[0].timeMs - sinceFirst);
    }
    testInfo.annotations.push({
      type: 'arrival - timeMs (ms)',
      description: `min ${Math.min(...lags).toFixed(1)}, max ${Math.max(...lags).toFixed(1)}`,
    });
    testInfo.annotations.push({
      type: 'timeMs spacing error vs block count (ms)',
      description: `min ${Math.min(...spacingErrors).toFixed(2)}, max ${Math.max(...spacingErrors).toFixed(2)}`,
    });
    expect(Math.min(...lags)).toBeGreaterThanOrEqual(BLOCK_MS - 2);
    expect(Math.max(...lags)).toBeLessThan(250);
    expect(Math.max(...spacingErrors.map(Math.abs))).toBeLessThan(3);

    const s = await stats(page);
    testInfo.annotations.push({ type: 'capture stats', description: JSON.stringify(s) });
    expect(s.contextSampleRate).toBe(16000);
    expect(s.resampling).toBe(false);
    expect(s.blocksDropped).toBeLessThanOrEqual(8); // only blocks cut before hello arrived
    expect(s.connections).toBe(1);
    expect(s.notesReleased).toBe(0);
    // Two independent estimates of the audio-to-page clock offset agree.
    expect(s.outputTimestampDeltaMs).not.toBeNull();
    expect(Math.abs(s.outputTimestampDeltaMs as number)).toBeLessThan(40);

    expect((await status(page)).lastRoundTripMs).toBeLessThan(200);
    expect(await page.locator('#error').textContent()).toBe('');
    expect(errors).toEqual([]);
  });

  test('releases held notes when the server dies, shows why, and recovers when it returns', async ({
    page,
  }, testInfo) => {
    const errors = await startCapture(page, FAKE_PORT);
    await waitForState(page, 'streaming');

    // Wait for the four-note chord to be held (it lasts 384 ms), then kill.
    await page.waitForFunction(() => {
      const log = window.__pmidi.noteLog;
      return log.length >= 4 && log.slice(-4).every((event) => event.kind === 'on');
    });
    const before = await notes(page);
    const releasedBefore = (await stats(page)).notesReleased;
    await fakeServer.stop();

    await waitForState(page, 'error');
    const down = await notes(page);
    const added = down.log.slice(before.log.length);
    expect(added.map(({ kind, midi }) => ({ kind, midi }))).toEqual([
      { kind: 'off', midi: 48 },
      { kind: 'off', midi: 60 },
      { kind: 'off', midi: 64 },
      { kind: 'off', midi: 67 },
    ]);
    // Made up by the page at the moment the socket closed, not sent by the server.
    expect((await stats(page)).notesReleased - releasedBefore).toBe(4);
    for (let i = 0; i < added.length; i++) {
      const arrival = down.arrivals[before.log.length + i];
      expect(added[i].timeMs).toBeGreaterThanOrEqual(before.now - 50);
      expect(Math.abs(arrival - added[i].timeMs)).toBeLessThan(5);
    }
    await expect(notesValue(page)).toHaveText('–');

    // The HUD says what is wrong and where.
    const unreachable = `Note server not reachable at ${serverUrl(FAKE_PORT)}. Is it running?`;
    await expect
      .poll(async () => (await status(page)).error, { timeout: 10_000 })
      .toBe(unreachable);
    const hud = page.locator('#hud .pmidi-hud');
    await expect(hud).toHaveAttribute('data-state', 'error');
    await expect(hud.locator('[data-row="error"]')).toHaveText(unreachable);
    expect((await status(page)).detector).toBeUndefined();
    await expect(hud.locator('[data-row="round-trip"] .pmidi-hud-value')).toHaveText('\u2013');
    await snap(page, testInfo, 'hud-server-down');

    // While it is down nothing is sent or queued, but seq keeps counting.
    const idle1 = { status: await status(page), stats: await stats(page) };
    await page.waitForTimeout(1000);
    const idle2 = { status: await status(page), stats: await stats(page) };
    expect(idle2.status.blocksSent).toBe(idle1.status.blocksSent);
    expect(idle2.stats.blocksProduced - idle1.stats.blocksProduced).toBeGreaterThan(25);
    expect(idle2.stats.blocksDropped - idle1.stats.blocksDropped).toBeGreaterThan(25);
    expect((await notes(page)).log.length).toBe(down.log.length);

    // Bring it back: the page reconnects by itself.
    await fakeServer.start();
    await waitForState(page, 'streaming', 20_000);
    expect((await status(page)).detector).toBe('fake');
    expect((await stats(page)).connections).toBe(2);
    await expect(hud).toHaveAttribute('data-state', 'streaming');
    await expect(hud.locator('[data-row="error"]')).toBeHidden();

    // A fresh connection means a fresh detector: the script starts over.
    await expect
      .poll(async () => (await notes(page)).log.length, { timeout: 15_000 })
      .toBeGreaterThanOrEqual(down.log.length + SCRIPT.length);
    const after = await notes(page);
    const resumed = after.log.slice(down.log.length, down.log.length + SCRIPT.length);
    expect(resumed.map(({ kind, midi }) => ({ kind, midi }))).toEqual(
      SCRIPT.map(([, kind, midi]) => ({ kind, midi })),
    );
    // Sequence numbers carried on, so times still resolve and still only go forwards.
    for (let i = 1; i < after.log.length; i++) {
      expect(after.log[i].timeMs).toBeGreaterThanOrEqual(after.log[i - 1].timeMs);
    }
    resumed.forEach((event, i) => {
      const lag = after.arrivals[down.log.length + i] - event.timeMs;
      expect(lag).toBeGreaterThanOrEqual(BLOCK_MS - 2);
      expect(lag).toBeLessThan(250);
    });
    expect(errors).toEqual([]);
  });

  test('device pickers list the devices, switch microphones without a reconnect, and remember the choice', async ({
    page,
  }, testInfo) => {
    const errors = await startCapture(page, FAKE_PORT);
    await waitForState(page, 'streaming');

    const camera = page.locator('#devices select[data-kind="videoinput"]');
    const microphone = page.locator('#devices select[data-kind="audioinput"]');
    await expect(page.locator('#devices label > span')).toHaveText(['Camera', 'Microphone']);
    await expect(camera).toBeVisible();
    await expect(microphone).toBeVisible();

    // Chrome's fake devices, with real labels now that permission is granted.
    const cameraLabels = await camera.locator('option').allTextContents();
    const microphoneLabels = await microphone.locator('option').allTextContents();
    testInfo.annotations.push({
      type: 'devices',
      description: JSON.stringify({ cameraLabels, microphoneLabels }),
    });
    expect(cameraLabels.length).toBeGreaterThanOrEqual(1);
    expect(microphoneLabels.length).toBeGreaterThanOrEqual(2);
    for (const label of [...cameraLabels, ...microphoneLabels]) expect(label).toMatch(/fake/i);

    // The selects show the devices actually in use.
    const inUse = await page.evaluate(() => {
      const video = document.querySelector<HTMLVideoElement>('#video');
      const stream = video?.srcObject as MediaStream | null;
      return stream?.getVideoTracks()[0]?.getSettings().deviceId;
    });
    expect(inUse).toBeTruthy();
    await expect(camera).toHaveValue(inUse as string);
    const firstMic = await microphone.inputValue();
    expect(firstMic).not.toBe('');

    await waitForNotesText(page, 'G4');
    await snap(page, testInfo, 'hud-and-pickers');

    // Pick another microphone: audio carries on over the same socket.
    const values = await microphone
      .locator('option')
      .evaluateAll((options) => options.map((option) => (option as HTMLOptionElement).value));
    const other = values.filter((value) => value !== firstMic).pop() as string;
    const sentBefore = (await status(page)).blocksSent;
    await microphone.selectOption(other);
    await expect
      .poll(async () => (await status(page)).blocksSent, { timeout: 10_000 })
      .toBeGreaterThan(sentBefore + 60);
    expect((await status(page)).state).toBe('streaming');
    expect((await stats(page)).connections).toBe(1);
    expect(await page.locator('#error').textContent()).toBe('');
    const rate = await sendRate(page, 2);
    expect(rate).toBeGreaterThan(BLOCKS_PER_SECOND * 0.95);
    expect(rate).toBeLessThan(BLOCKS_PER_SECOND * 1.05);
    const saved = await page.evaluate(() => localStorage.getItem('pmidi.device.audioinput'));
    expect(JSON.parse(saved as string).deviceId).toBe(other);

    // After a reload, Start opens the remembered microphone.
    expect(errors).toEqual([]);
    await page.reload();
    await page.locator('#start').click();
    await waitForState(page, 'streaming');
    await expect(microphone).toHaveValue(other);
    const opened = await page.evaluate(async () => {
      // The label of the microphone track that is live now.
      const devices = await navigator.mediaDevices.enumerateDevices();
      const value = document.querySelector<HTMLSelectElement>(
        '#devices select[data-kind="audioinput"]',
      )?.value;
      return devices.find((d) => d.kind === 'audioinput' && d.deviceId === value)?.label;
    });
    expect(opened).toBe(microphoneLabels[values.indexOf(other)]);
    expect(errors.filter((error) => !error.startsWith('unexpected navigation'))).toEqual([]);
  });

  test('reports a paused AudioContext and a microphone that stops, and recovers from both', async ({
    page,
  }) => {
    await page.addInitScript(() => {
      // Stand in for Chrome's autoplay policy: the context stays suspended,
      // and resume() does nothing, until the test allows it.
      window.__allowResume = false;
      const RealContext = window.AudioContext;
      window.AudioContext = class extends RealContext {
        constructor(options?: AudioContextOptions) {
          super(options);
          void super.suspend();
        }
        resume(): Promise<void> {
          return window.__allowResume ? super.resume() : new Promise<void>(() => {});
        }
      };
      // Keep hold of the microphone tracks the page opens.
      window.__micTracks = [];
      const media = navigator.mediaDevices;
      const getUserMedia = media.getUserMedia.bind(media);
      media.getUserMedia = async (constraints) => {
        const stream = await getUserMedia(constraints);
        window.__micTracks.push(...stream.getAudioTracks());
        return stream;
      };
    });
    const errors = await startCapture(page, FAKE_PORT);
    const hud = page.locator('#hud .pmidi-hud');

    // Suspended: said plainly, nothing captured, the page itself not stuck.
    await expect
      .poll(async () => (await status(page)).error, { timeout: 10_000 })
      .toMatch(/paused audio for this page\. Click anywhere/);
    expect((await status(page)).state).toBe('error');
    await expect(hud.locator('[data-row="error"]')).toHaveText(/Click anywhere on the page/);
    await expect(page.locator('#devices select[data-kind="audioinput"]')).toBeVisible();
    expect((await stats(page)).blocksProduced).toBe(0);
    expect((await status(page)).level).toBe(0);

    // A click anywhere resumes it.
    await page.evaluate(() => {
      window.__allowResume = true;
    });
    await page.mouse.click(640, 500);
    await waitForState(page, 'streaming');
    await expect(hud.locator('[data-row="error"]')).toBeHidden();
    await expect
      .poll(async () => (await notes(page)).log.length, { timeout: 10_000 })
      .toBeGreaterThanOrEqual(2);
    const first = await notes(page);
    expect({ kind: first.log[0].kind, midi: first.log[0].midi }).toEqual({ kind: 'on', midi: 60 });
    first.log.forEach((event, i) => {
      const lag = first.arrivals[i] - event.timeMs;
      expect(lag).toBeGreaterThanOrEqual(BLOCK_MS - 2);
      expect(lag).toBeLessThan(250);
    });

    // The microphone goes away (as when the iPhone drops out).
    await page.evaluate(() => {
      const track = window.__micTracks[window.__micTracks.length - 1];
      track.dispatchEvent(new Event('ended'));
    });
    await expect
      .poll(async () => (await status(page)).error)
      .toMatch(/^The microphone stopped\./);
    expect((await status(page)).state).toBe('error');
    await expect(hud).toHaveAttribute('data-state', 'error');

    // Choosing a microphone again clears it.
    const microphone = page.locator('#devices select[data-kind="audioinput"]');
    const current = await microphone.inputValue();
    const values = await microphone
      .locator('option')
      .evaluateAll((options) => options.map((option) => (option as HTMLOptionElement).value));
    await microphone.selectOption(values.find((value) => value !== current) as string);
    await waitForState(page, 'streaming');
    expect((await status(page)).error).toBeUndefined();
    expect((await stats(page)).connections).toBe(1);
    expect(await page.locator('#error').textContent()).toBe('');
    expect(errors).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// Audio content and sample rate

interface ToneReport {
  blocks: number;
  midi: number | null;
  freq: number;
  rms: number;
  purity: number;
}

test.describe('corrections from the scripted refiner', () => {
  test.beforeAll(async () => {
    await refineServer.start();
  });
  test.afterAll(async () => {
    await refineServer.stop();
  });

  test('retracts the chord\'s E4, adds the missed C5 dated in the past, and keeps every note paired', async ({
    page,
  }) => {
    const errors = await startCapture(page, REFINE_PORT);
    await waitForState(page, 'streaming');
    expect((await status(page)).refine).toBe('fake');

    // Three periods of the script, and the refiner's delay on top.
    await expect
      .poll(
        async () => (await notes(page)).log.filter((e) => e.kind === 'retract').length,
        { timeout: 20_000 },
      )
      .toBeGreaterThanOrEqual(3);
    const { log, arrivals } = await notes(page);

    // Every retract takes back an earlier E4 note-on with exactly its time,
    // and nothing follows that note.
    const open = new Map<number, number>();
    const passed = new Set<string>();
    for (const event of log) {
      const key = `${event.midi}@${event.timeMs}`;
      if (event.kind === 'on') {
        expect(open.has(event.midi), `on for ${event.midi} while on`).toBe(false);
        open.set(event.midi, event.timeMs);
        passed.add(key);
      } else if (event.kind === 'off') {
        expect(open.has(event.midi), `off for ${event.midi} while off`).toBe(true);
        expect(event.timeMs).toBeGreaterThanOrEqual(open.get(event.midi)!);
        open.delete(event.midi);
      } else {
        expect(event.midi).toBe(64);
        expect(passed.delete(key), `retract for ${key}`).toBe(true);
        if (open.get(event.midi) === event.timeMs) open.delete(event.midi);
      }
    }

    // The C5s come late, dated back to where they were played.
    const added = log.map((e, i) => ({ e, lag: arrivals[i] - e.timeMs })).filter(({ e }) => e.kind === 'on' && e.midi === 72);
    expect(added.length).toBeGreaterThanOrEqual(2);
    for (const { lag } of added) expect(lag).toBeGreaterThan(500);
    expect(errors).toEqual([]);
  });
});

test.describe('audio content reaches the server intact', () => {
  test.beforeEach(async () => {
    await toneServer.start();
  });
  test.afterEach(async () => {
    await toneServer.stop();
  });

  /** Analysis windows (8 blocks, 256 ms each) that the tone server skips. */
  const SETTLE_WINDOWS = 3;

  /**
   * What the tone server measured in `windows` consecutive windows.
   *
   * The first three quarters of a second are left out: the tone begins part
   * of the way through a window, and Chrome's capture path is still starting.
   */
  async function listen(windows: number): Promise<ToneReport[]> {
    await expect
      .poll(() => toneServer.lines.length, { timeout: 20_000 })
      .toBeGreaterThanOrEqual(SETTLE_WINDOWS + windows);
    const reports = toneServer.lines.map((line) => JSON.parse(line) as ToneReport);
    // Every window is there, in order: the server saw each block exactly once.
    reports.forEach((report, i) => expect(report.blocks).toBe((i + 1) * 8));
    return reports.slice(SETTLE_WINDOWS, SETTLE_WINDOWS + windows);
  }

  /**
   * The server heard the tone that the microphone played.
   *
   * A fault in our pipeline (the wrong rate, a sample lost or repeated at
   * every chunk boundary) would spoil every window. Real-time audio on a
   * busy machine can still click once in a while before it ever reaches the
   * page, so one blemished window is let through; even that one has to be
   * the right pitch at the right level.
   */
  function expectCleanTone(reports: ToneReport[]): void {
    expect(reports.length).toBeGreaterThanOrEqual(12);
    const level = TONE_AMPLITUDE / Math.SQRT2;
    const clean = reports.filter(
      (report) =>
        // 440 Hz, not 1320 (48 kHz audio sent as 16 kHz) or anything else.
        Math.abs(report.freq - TONE_HZ) < 0.5 &&
        report.midi === 69 &&
        // One spectral line: no dropped, repeated or reordered samples.
        report.purity > 0.999 &&
        // At the level it was recorded: nothing attenuated or doubled on the way.
        Math.abs(report.rms - level) < level * 0.05,
    );
    expect(clean.length, JSON.stringify(reports)).toBeGreaterThanOrEqual(reports.length - 1);
    for (const report of reports) {
      expect(Math.abs(report.freq - TONE_HZ)).toBeLessThan(10);
      expect(Math.abs(report.rms - level)).toBeLessThan(level * 0.1);
    }
  }

  /**
   * The page is holding A4 and nothing else. It came on once; at most it was
   * re-struck once while capture was starting up (see `listen`).
   */
  async function expectHeldA4(page: Page): Promise<{ log: NoteEvent[]; arrivals: number[] }> {
    const heard = await notes(page);
    expect([1, 3]).toContain(heard.log.length);
    heard.log.forEach((event, i) => {
      expect({ kind: event.kind, midi: event.midi }).toEqual({ kind: i % 2 === 0 ? 'on' : 'off', midi: 69 });
      // Stamped with the start of a block that had already ended when the reply came.
      const lag = heard.arrivals[i] - event.timeMs;
      expect(lag).toBeGreaterThanOrEqual(BLOCK_MS - 2);
      expect(lag).toBeLessThan(250);
    });
    return heard;
  }

  test('a 440 Hz microphone tone comes back as A4 (MIDI 69), and is released when the server dies', async ({
    page,
  }, testInfo) => {
    const errors = await startCapture(page, TONE_PORT);
    await waitForState(page, 'streaming');
    expect((await status(page)).detector).toBe('tone');

    const reports = await listen(12);
    testInfo.annotations.push({ type: 'tone reports', description: JSON.stringify(reports.slice(0, 4)) });
    expectCleanTone(reports);

    const s = await stats(page);
    testInfo.annotations.push({ type: 'capture stats', description: JSON.stringify(s) });
    expect(s.contextSampleRate).toBe(16000);
    expect(s.resampling).toBe(false);

    const heard = await expectHeldA4(page);
    await expect(notesValue(page)).toHaveText('A4');
    // The level meter sees the tone too: 0.5 peak is -9 dB RMS.
    expect((await status(page)).level).toBeGreaterThan(0.3);
    expect((await status(page)).level).toBeLessThan(0.4);
    await expect(page.locator('#hud [data-row="level"] .pmidi-hud-value')).toHaveText('-9 dB');

    // The server never sends an off for this note. Kill it: the page must.
    await toneServer.stop();
    await waitForState(page, 'error');
    const after = await notes(page);
    expect(after.log.length).toBe(heard.log.length + 1);
    const released = after.log[after.log.length - 1];
    expect({ kind: released.kind, midi: released.midi }).toEqual({ kind: 'off', midi: 69 });
    expect(Math.abs(after.arrivals[after.log.length - 1] - released.timeMs)).toBeLessThan(5);
    expect((await stats(page)).notesReleased).toBe(1);
    await expect(notesValue(page)).toHaveText('–');
    expect(errors).toEqual([]);
  });

  for (const contextRate of [44100, 48000]) {
    test(`still 440 Hz at 16 kHz when the AudioContext runs at ${contextRate} Hz and the page resamples`, async ({
      page,
    }, testInfo) => {
      const errors = await startCapture(page, TONE_PORT, `&audioContextRate=${contextRate}`);
      await waitForState(page, 'streaming');

      const s = await stats(page);
      expect(s.contextSampleRate).toBe(contextRate);
      expect(s.resampling).toBe(true);

      const reports = await listen(12);
      testInfo.annotations.push({ type: 'tone reports', description: JSON.stringify(reports.slice(0, 4)) });
      testInfo.annotations.push({ type: 'capture stats', description: JSON.stringify(await stats(page)) });
      expectCleanTone(reports);

      // Still exactly real time after conversion.
      const rate = await sendRate(page, 3);
      testInfo.annotations.push({ type: 'blocks per second', description: rate.toFixed(3) });
      expect(rate).toBeGreaterThan(BLOCKS_PER_SECOND * 0.97);
      expect(rate).toBeLessThan(BLOCKS_PER_SECOND * 1.03);

      await expectHeldA4(page);
      expect(errors).toEqual([]);
    });
  }

  test('stop() releases notes, socket and audio context, and start() works again', async ({ page }) => {
    // Drives createAudioStream directly, which main.ts does not expose, by
    // importing the source module. Only the dev server serves that.
    const probe = await page.request.get('/src/capture/audioStream.ts');
    test.skip(
      !(probe.headers()['content-type'] ?? '').includes('javascript'),
      'needs the Vite dev server (imports /src/capture/audioStream.ts)',
    );
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await page.addInitScript(() => {
      // Keep every AudioContext the page makes, to check none is left open.
      window.__contexts = [];
      const RealContext = window.AudioContext;
      window.AudioContext = class extends RealContext {
        constructor(options?: AudioContextOptions) {
          super(options);
          window.__contexts.push(this);
        }
      };
    });
    await page.goto('/');
    await page.waitForLoadState('networkidle');

    await page.evaluate(async (serverUrl) => {
      const modulePath = '/src/capture/audioStream.ts';
      const module = (await import(/* @vite-ignore */ modulePath)) as typeof import('../src/capture/audioStream');
      const events: NoteEvent[] = [];
      const states: string[] = [];
      const audio = module.createAudioStream({
        serverUrl,
        onNote: (event) => events.push(event),
        onStatus: (s) => states.push(s.state),
      });
      const open = () => navigator.mediaDevices.getUserMedia({ audio: true });
      window.__lifecycle = { audio, events, states, open };
      await audio.start(await open());
    }, serverUrl(TONE_PORT));

    const life = () =>
      page.evaluate(() => ({
        status: window.__lifecycle.audio.status(),
        events: window.__lifecycle.events.map(({ kind, midi }) => `${kind} ${midi}`),
        states: window.__lifecycle.states.slice(),
      }));
    const connected = () => (toneServer.log.match(/client connected/g) ?? []).length;
    const disconnected = () => (toneServer.log.match(/client disconnected/g) ?? []).length;

    // Running: the tone is heard and held.
    await expect.poll(async () => (await life()).events, { timeout: 15_000 }).toContain('on 69');
    await page.waitForTimeout(1200); // past capture start-up, so the note is steady
    const running = await life();
    expect(running.status.state).toBe('streaming');
    expect(running.status.detector).toBe('tone');
    expect(running.events.length % 2).toBe(1); // currently on
    expect(running.states).toContain('connecting');
    expect(connected()).toBe(1);

    // Replacing the input while running keeps the same context and socket.
    await page.evaluate(async () => {
      const { audio, open } = window.__lifecycle;
      await audio.start(await open());
    });
    await page.waitForTimeout(500);
    expect((await life()).status.state).toBe('streaming');
    expect((await stats(page)).connections).toBe(1);
    expect(connected()).toBe(1);
    expect(disconnected()).toBe(0);
    const beforeStop = await life();
    expect(beforeStop.events.length % 2).toBe(1);

    // stop(): the held note is released, the socket closed, the context gone.
    await page.evaluate(() => window.__lifecycle.audio.stop());
    const stopped = await life();
    expect(stopped.events).toEqual([...beforeStop.events, 'off 69']);
    expect(stopped.status.state).toBe('idle');
    expect(stopped.status.level).toBe(0);
    expect(stopped.status.detector).toBeUndefined();
    expect(stopped.states[stopped.states.length - 1]).toBe('idle');
    expect((await stats(page)).contextSampleRate).toBeNull();
    await expect.poll(disconnected).toBe(1);
    // Nothing keeps running: no more status calls, no more blocks.
    const produced = (await stats(page)).blocksProduced;
    await page.waitForTimeout(700);
    const quiet = await life();
    expect(quiet.states.length).toBe(stopped.states.length);
    expect(quiet.events).toEqual(stopped.events);
    expect((await stats(page)).blocksProduced).toBe(produced);

    // start() again: a fresh context and connection, counting from zero.
    await page.evaluate(async () => {
      const { audio, open } = window.__lifecycle;
      await audio.start(await open());
    });
    await expect.poll(async () => (await life()).status.state, { timeout: 15_000 }).toBe('streaming');
    await expect.poll(connected).toBe(2);
    expect((await life()).status.blocksSent).toBeLessThan(produced);
    await expect
      .poll(async () => (await life()).events.length, { timeout: 15_000 })
      .toBeGreaterThan(stopped.events.length);
    expect((await life()).events[stopped.events.length]).toBe('on 69');

    // A stop() that lands while start() is still setting up wins: at once,
    // and part-way through (while the worklet module is loading).
    await page.evaluate(async () => {
      const { audio, open } = window.__lifecycle;
      audio.stop();
      const stream = await open();
      const immediately = audio.start(stream);
      audio.stop();
      await immediately;
      const midway = audio.start(stream);
      await new Promise((resolve) => setTimeout(resolve, 0));
      audio.stop();
      await midway;
    });
    await page.waitForTimeout(700);
    const final = await life();
    expect(final.status.state).toBe('idle');
    expect((await stats(page)).contextSampleRate).toBeNull();
    expect(final.events.filter((e) => e === 'on 69').length).toBe(
      final.events.filter((e) => e === 'off 69').length,
    );
    await expect.poll(disconnected).toBe(connected());
    // Every AudioContext that was ever created has been closed.
    const contexts = await page.evaluate(() => window.__contexts.map((context) => context.state));
    expect(contexts.length).toBeGreaterThanOrEqual(3);
    expect(new Set(contexts)).toEqual(new Set(['closed']));
    expect(errors).toEqual([]);
  });
});
