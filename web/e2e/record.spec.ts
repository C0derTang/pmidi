/**
 * Recording, end to end: press record in a real Chrome, take the file it
 * downloads, and look inside it with ffprobe and ffmpeg.
 *
 *  - the demo scene (no camera, no sound): container and codecs, size,
 *    length, frame rate, index; the bars appear without the pedal line
 *    and the key outline, readout and controls are not
 *  - the fake camera with a 440 Hz tone as the microphone and the scripted
 *    note server: the same, plus the sound
 *  - the recorder driven directly with a picture that flashes and a sound
 *    that beeps at the same instant, and a note "detected" 160 ms later:
 *    where flash, beep and bar land in the file
 *  - a microphone changed and then lost, and a picture that changes size,
 *    mid-recording
 *  - the frame rate of the page while it records at 1920x1080
 *
 * Files and pictures go to test-results/record/ for a human (or an agent)
 * to look at. Needs ffmpeg and ffprobe on the PATH; skips without them.
 * Starts the scripted note server on port 8774 unless one is already there.
 *
 * Run from web/:  PMIDI_WEB_PORT=5174 npx playwright test e2e/record.spec.ts
 */

import { execFileSync, spawn, spawnSync, type ChildProcess } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Download, type Page } from '@playwright/test';
import config from '../playwright.config';
import { homographyFromQuad, pixelsPerMetreAt, project, type Quad } from '../src/keyboard/homography';
import { keyFor } from '../src/keyboard/layout';
import type { RecorderOptions, RecorderState } from '../src/record/recorder';

/**
 * A recorder built in the page from the real modules, filming a canvas of
 * ours and listening to a sound of ours, so both can be made to do something
 * at a known instant. See `bench` below.
 */
interface Bench {
  recorder: import('../src/record/recorder').Recorder;
  bars: import('../src/render/bars').BarRenderer;
  /** Flash the picture and beep at the same instant; resolves with that instant. */
  strike(): Promise<number>;
  /** Replace the sound with a steady tone, or with nothing. */
  setTone(hz: number | null): void;
  /** Stop the current sound's track without offering another. */
  loseSound(): void;
  setPicture(width: number, height: number, colour: string): void;
  result: { durationMs: number; size: number } | null;
}

declare global {
  interface Window {
    __bench: Bench;
  }
}

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SERVER_DIR = path.resolve(HERE, '..', '..', 'server');
const OUT = 'test-results/record';
mkdirSync(OUT, { recursive: true });

const NOTE_SERVER_PORT = 8774;
const TONE_HZ = 440;
const TONE_WAV = path.join(HERE, 'fixtures', 'generated', 'record-tone440.wav');

const HAVE_FFMPEG =
  spawnSync('ffmpeg', ['-version']).status === 0 && spawnSync('ffprobe', ['-version']).status === 0;

/** A sine tone as a 48 kHz mono 16-bit WAV; long enough never to loop within a test. */
function writeToneWav(file: string, freq: number, amplitude: number, seconds: number): void {
  const rate = 48000;
  const count = rate * seconds;
  const data = Buffer.alloc(count * 2);
  for (let i = 0; i < count; i++) {
    data.writeInt16LE(Math.round(amplitude * 32767 * Math.sin((2 * Math.PI * freq * i) / rate)), i * 2);
  }
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + data.length, 4);
  header.write('WAVEfmt ', 8);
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
// Written when the file is loaded, so it exists before Chrome is launched.
writeToneWav(TONE_WAV, TONE_HZ, 0.4, 120);

test.use({
  acceptDownloads: true,
  launchOptions: {
    args: [
      ...(config.use?.launchOptions?.args ?? []).filter(arg => !arg.startsWith('--use-fake-device-for-media-stream')),
      // A 30 fps recording now requires 30 real input frames each second.
      '--use-fake-device-for-media-stream=fps=30',
      `--use-file-for-fake-audio-capture=${TONE_WAV}`,
    ],
  },
});

test.skip(!HAVE_FFMPEG, 'ffmpeg and ffprobe are needed to look inside the recordings');

// ---------------------------------------------------------------------------
// Looking inside a file

interface Stream {
  codec_type: 'video' | 'audio';
  codec_name: string;
  profile?: string;
  width?: number;
  height?: number;
  pix_fmt?: string;
  avg_frame_rate?: string;
  nb_frames?: string;
  duration?: string;
  sample_rate?: string;
  channels?: number;
  bit_rate?: string;
}

interface Probe {
  format: { format_name: string; duration: string; size: string; bit_rate: string };
  streams: Stream[];
  video: Stream;
  audio: Stream | undefined;
}

function ffprobe(file: string): Probe {
  const raw = execFileSync('ffprobe', [
    '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', file,
  ]).toString();
  const parsed = JSON.parse(raw) as Pick<Probe, 'format' | 'streams'>;
  const video = parsed.streams.find((s) => s.codec_type === 'video');
  if (!video) throw new Error('no video stream');
  return { ...parsed, video, audio: parsed.streams.find((s) => s.codec_type === 'audio') };
}

function ffmpegBytes(args: string[]): Buffer {
  return execFileSync('ffmpeg', ['-v', 'error', ...args], { maxBuffer: 1 << 30 });
}

/** Presentation time of every video frame, seconds. */
function frameTimes(file: string): number[] {
  return execFileSync('ffprobe', [
    '-v', 'error', '-select_streams', 'v', '-show_entries', 'frame=pts_time', '-of', 'csv=p=0', file,
  ])
    .toString()
    .split('\n')
    .map((line) => parseFloat(line))
    .filter((t) => Number.isFinite(t));
}

/** A still picture as rows of RGB. */
interface Picture {
  width: number;
  height: number;
  rgb: Buffer;
}

function decodePicture(input: string[], width: number, height: number): Picture {
  const rgb = ffmpegBytes([...input, '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']);
  expect(rgb.length).toBe(width * height * 3);
  return { width, height, rgb };
}

/** The frame showing at `seconds`, also saved as a PNG for looking at. */
function frameAt(file: string, seconds: number, width: number, height: number, name?: string): Picture {
  if (name) {
    ffmpegBytes(['-y', '-ss', String(seconds), '-i', file, '-frames:v', '1', `${OUT}/${name}.png`]);
  }
  return decodePicture(['-ss', String(seconds), '-i', file], width, height);
}

function pngPicture(file: string, width: number, height: number): Picture {
  return decodePicture(['-i', file], width, height);
}

function pixel(picture: Picture, x: number, y: number): [number, number, number] {
  const at = (Math.round(y) * picture.width + Math.round(x)) * 3;
  return [picture.rgb[at], picture.rgb[at + 1], picture.rgb[at + 2]];
}

interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** Mean absolute difference between two pictures over a region, per channel, 0..255. */
function difference(a: Picture, b: Picture, region: Region): number {
  let sum = 0;
  for (let y = region.y; y < region.y + region.height; y++) {
    for (let x = region.x; x < region.x + region.width; x++) {
      const at = (y * a.width + x) * 3;
      sum += Math.abs(a.rgb[at] - b.rgb[at]) + Math.abs(a.rgb[at + 1] - b.rgb[at + 1]) + Math.abs(a.rgb[at + 2] - b.rgb[at + 2]);
    }
  }
  return sum / (region.width * region.height * 3);
}

/**
 * ffmpeg arguments to read every frame of a file exactly once. Left to
 * itself it drops and repeats frames to even out their timing, and the
 * result would no longer line up with `frameTimes`.
 */
const EVERY_FRAME = (file: string): string[] => ['-i', file, '-fps_mode', 'passthrough'];

/** Mean brightness (0..255) of a region in every frame. */
function brightness(file: string, region: Region): number[] {
  const crop = `crop=${region.width}:${region.height}:${region.x}:${region.y},scale=1:1:flags=area`;
  const values = [...ffmpegBytes([...EVERY_FRAME(file), '-vf', crop, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'])];
  return values;
}

/** Times at which a series first rises above `threshold` after being below it. */
function onsets(times: number[], values: number[], threshold: number): number[] {
  expect(values.length).toBe(times.length);
  const out: number[] = [];
  for (let i = 1; i < values.length; i++) {
    if (values[i] > threshold && values[i - 1] <= threshold) out.push(times[i]);
  }
  return out;
}

const AUDIO_RATE = 48000;

/** The sound as mono samples in -1..1 at 48 kHz; empty when there is none. */
function audioSamples(file: string): Float32Array {
  const raw = ffmpegBytes(['-i', file, '-vn', '-ac', '1', '-ar', String(AUDIO_RATE), '-f', 's16le', '-']);
  const out = new Float32Array(raw.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = raw.readInt16LE(i * 2) / 32768;
  return out;
}

function rms(samples: Float32Array, fromS: number, toS: number): number {
  const a = Math.max(0, Math.floor(fromS * AUDIO_RATE));
  const b = Math.min(samples.length, Math.floor(toS * AUDIO_RATE));
  let sum = 0;
  for (let i = a; i < b; i++) sum += samples[i] * samples[i];
  return Math.sqrt(sum / Math.max(1, b - a));
}

/** Pitch of a steady tone between two times, from its zero crossings. */
function pitch(samples: Float32Array, fromS: number, toS: number): number {
  const a = Math.floor(fromS * AUDIO_RATE);
  const b = Math.min(samples.length, Math.floor(toS * AUDIO_RATE));
  let crossings = 0;
  for (let i = a + 1; i < b; i++) if (samples[i - 1] < 0 !== samples[i] < 0) crossings++;
  return crossings / 2 / ((b - a) / AUDIO_RATE);
}

/**
 * Clicks in a recording of a steady sine: places where a sample is not what
 * the two before it predict (s[i] = 2 cos(w) s[i-1] - s[i-2]). A dropped or
 * repeated block of sound shows up as one. Returns their times.
 */
function clicks(samples: Float32Array, hz: number): number[] {
  const c = 2 * Math.cos((2 * Math.PI * hz) / AUDIO_RATE);
  const out: number[] = [];
  for (let i = 2; i < samples.length; i++) {
    if (Math.abs(samples[i] - (c * samples[i - 1] - samples[i - 2])) < 0.02) continue;
    const t = i / AUDIO_RATE;
    if (out.length === 0 || t - out[out.length - 1] > 0.005) out.push(t);
    else out[out.length - 1] = t;
  }
  return out;
}

/** Times at which the sound comes up out of silence. */
function soundOnsets(samples: Float32Array): number[] {
  const out: number[] = [];
  const window = 48; // 1 ms
  let quietFor = Infinity;
  for (let i = 0; i + window <= samples.length; i += window) {
    let peak = 0;
    for (let j = i; j < i + window; j++) peak = Math.max(peak, Math.abs(samples[j]));
    if (peak > 0.2) {
      if (quietFor >= 20) out.push(i / AUDIO_RATE);
      quietFor = 0;
    } else if (peak < 0.05) {
      quietFor++;
    }
  }
  return out;
}

/** Types of the file's top-level MP4 boxes, in order. */
function topLevelBoxes(file: string): string[] {
  const data = readFileSync(file);
  const out: string[] = [];
  let at = 0;
  while (at + 8 <= data.length) {
    let size = data.readUInt32BE(at);
    if (size === 1) size = Number(data.readBigUInt64BE(at + 8));
    if (size < 8) break;
    out.push(data.toString('latin1', at + 4, at + 8));
    at += size;
  }
  expect(at).toBe(data.length);
  return out;
}

/** Checks every recording must pass: it is an ordinary MP4 a player can seek in. */
function expectPlayableMp4(file: string, probe: Probe): void {
  expect(probe.format.format_name).toContain('mp4');
  expect(probe.video.codec_name).toBe('h264');
  expect(probe.video.pix_fmt).toBe('yuv420p');
  const boxes = topLevelBoxes(file);
  // One index, at the front, and no fragments left for a player to trip on.
  expect(boxes.slice(0, 2)).toEqual(['ftyp', 'moov']);
  expect(boxes.filter((type) => type === 'moov')).toHaveLength(1);
  expect(boxes).not.toContain('moof');
  expect(boxes).toContain('mdat');
  // The index knows how many frames there are and how long they last.
  expect(Number(probe.video.nb_frames)).toBeGreaterThan(0);
  expect(Number(probe.video.duration)).toBeGreaterThan(0);
  // It decodes from start to end without complaint. (Frames keep the file's
  // own clock on the way out: counted in thirtieths of a second, two frames
  // 29 ms apart can land on one tick, and ffmpeg complains about that.)
  const decode = ['-v', 'error', ...EVERY_FRAME(file), '-enc_time_base:v', 'demux', '-f', 'null', '-'];
  const errors = spawnSync('ffmpeg', decode);
  expect(errors.stderr.toString()).toBe('');
  expect(errors.status).toBe(0);
  // ...and from a point near the end, which needs the index.
  const late = Math.max(0, Number(probe.format.duration) - 0.5);
  const seek = spawnSync('ffmpeg', ['-v', 'error', '-ss', String(late), '-i', file, '-frames:v', '1', '-f', 'null', '-']);
  expect(seek.stderr.toString()).toBe('');
}

function frameRate(probe: Probe): number {
  return Number(probe.video.nb_frames) / Number(probe.video.duration);
}

// ---------------------------------------------------------------------------
// Driving the page

function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() !== 'error') return;
    if (message.location().url.endsWith('/favicon.ico')) return;
    // The page keeps trying to reach a note server that some tests do not run.
    if (/WebSocket|ERR_CONNECTION_REFUSED/.test(message.text())) return;
    errors.push(message.text());
  });
  return errors;
}

type Told = Pick<RecorderState, 'recording' | 'error' | 'busy'> & {
  last?: { filename: string; mimeType: string; durationMs: number; size: number };
};

function recorderState(page: Page): Promise<Told> {
  return page.evaluate(() => {
    const s = window.__pmidi.recorder.state();
    return {
      recording: s.recording,
      error: s.error,
      busy: s.busy,
      last: s.last && {
        filename: s.last.filename,
        mimeType: s.last.mimeType,
        durationMs: s.last.durationMs,
        size: s.last.blob.size,
      },
    };
  });
}

async function saveDownload(download: Download, name: string): Promise<string> {
  const file = `${OUT}/${name}.mp4`;
  await download.saveAs(file);
  return file;
}

/** Press R, let `during` run, press R again; returns the downloaded file. */
async function recordWithR(
  page: Page,
  name: string,
  during: () => Promise<void>,
): Promise<{ file: string; download: Download; state: Told }> {
  await page.keyboard.press('r');
  await expect.poll(async () => (await recorderState(page)).recording).toBe(true);
  await during();
  const downloading = page.waitForEvent('download');
  await page.keyboard.press('r');
  const download = await downloading;
  const file = await saveDownload(download, name);
  await expect.poll(async () => (await recorderState(page)).busy).toBeUndefined();
  return { file, download, state: await recorderState(page) };
}

/** Where a key's bars are in the picture (up = screen up). */
function keyColumn(quad: Quad, midi: number) {
  const m = homographyFromQuad(quad);
  const key = keyFor(midi)!;
  const u = (key.u0 + key.u1) / 2;
  const base = project(m, u, 0);
  const pxPerM = pixelsPerMetreAt(m, u);
  return { base, pxPerM, above: (metres: number) => ({ x: base.x, y: base.y - metres * pxPerM }) };
}

const DEMO = { width: 1280, height: 720 };
/** Where the page's own furniture is at a 1280x720 viewport. */
const PANEL: Region = { x: 12, y: 12, width: 180, height: 130 };
const HUD: Region = { x: 1016, y: 14, width: 248, height: 56 };
/** The key tops, clear of the back edge (where the pedal line glows). */
const KEYS: Region = { x: 160, y: 590, width: 960, height: 64 };

async function openDemo(
  page: Page,
  query = 'demoScript=off&wireframeOpacity=1&pedalLine=1',
): Promise<Quad> {
  await page.goto(`/?demo=1&${query}`);
  await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
  await expect(page.locator('#record button')).toBeVisible();
  return (await page.evaluate(() => window.__pmidi.calibration()!.quad)) as Quad;
}

/** The demo keyboard exactly as drawn, with nothing over it. */
async function demoBackground(page: Page): Promise<Picture> {
  const dataUrl = await page.evaluate(() =>
    document.querySelector<HTMLCanvasElement>('#stage canvas:not(#bars)')!.toDataURL('image/png'),
  );
  const file = `${OUT}/demo-background.png`;
  writeFileSync(file, Buffer.from(dataUrl.split(',')[1], 'base64'));
  return pngPicture(file, DEMO.width, DEMO.height);
}

// ---------------------------------------------------------------------------
// The scripted note server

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

let noteServer: ChildProcess | null = null;

async function startNoteServer(): Promise<void> {
  if (await portOpen(NOTE_SERVER_PORT)) return; // someone is already running one
  // Its own process group, so stopping takes uv and the python under it.
  noteServer = spawn(
    'uv',
    ['run', 'python', '-m', 'pmidi_server.app', '--fake', '--port', String(NOTE_SERVER_PORT)],
    { cwd: SERVER_DIR, detached: true, stdio: 'ignore' },
  );
  const deadline = Date.now() + 60_000;
  while (!(await portOpen(NOTE_SERVER_PORT))) {
    if (Date.now() > deadline) throw new Error(`no note server on port ${NOTE_SERVER_PORT}`);
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
}

function stopNoteServer(): void {
  if (noteServer?.pid !== undefined) {
    try {
      process.kill(-noteServer.pid, 'SIGKILL');
    } catch {
      // Already gone.
    }
  }
  noteServer = null;
}

// ---------------------------------------------------------------------------

test.describe('the demo scene', () => {
  test('R records bars without the pedal line, outline, readout or controls', async ({
    page,
  }) => {
    const errors = watchErrors(page);
    const quad = await openDemo(page);
    const background = await demoBackground(page);
    // A held note and the pedal, so there is something known to look for.
    await page.evaluate(() => {
      const now = performance.now();
      window.__pmidi.injectNote({ kind: 'on', midi: 60, timeMs: now });
      window.__pmidi.injectPedal({ kind: 'on', timeMs: now });
    });

    const pressed = Date.now();
    const { file, download, state } = await recordWithR(page, 'demo', async () => {
      await page.waitForTimeout(1500);
      await expect(page.locator('#record button')).toHaveText('Stop');
      await expect(page.locator('#record .pmidi-record-time')).toHaveText('0:01');
      await page.screenshot({ path: `${OUT}/demo-page-while-recording.png` });
      await page.waitForTimeout(2500);
    });
    const wallS = (Date.now() - pressed) / 1000;

    // What the page says about it.
    expect(download.suggestedFilename()).toMatch(/^pmidi-\d{4}-\d\d-\d\d-\d{6}\.mp4$/);
    expect(state.recording).toBe(false);
    expect(state.error).toBeUndefined();
    expect(state.last?.filename).toBe(download.suggestedFilename());
    expect(state.last?.mimeType).toMatch(/^video\/mp4;\s*codecs="?avc1/);
    await expect(page.locator('#record button')).toHaveText('Record');
    const link = page.locator('#record .pmidi-record-last a');
    await expect(link).toHaveText(download.suggestedFilename());
    await expect(link).toHaveAttribute('download', download.suggestedFilename());

    // What the file says.
    const probe = ffprobe(file);
    console.log(
      `demo: ${probe.video.codec_name} ${probe.video.profile} ${probe.video.width}x${probe.video.height}, ` +
        `${probe.format.duration} s for ${wallS.toFixed(2)} s between key presses, ` +
        `${probe.video.nb_frames} frames (${frameRate(probe).toFixed(2)} fps), ${probe.format.bit_rate} bit/s`,
    );
    expectPlayableMp4(file, probe);
    expect(probe.streams).toHaveLength(1); // no sound in the demo
    expect(probe.video.profile).toBe('High');
    expect([probe.video.width, probe.video.height]).toEqual([DEMO.width, DEMO.height]);
    const seconds = Number(probe.format.duration);
    expect(Math.abs(seconds - state.last!.durationMs / 1000)).toBeLessThan(0.15);
    expect(seconds).toBeGreaterThan(wallS - 1.2);
    expect(seconds).toBeLessThan(wallS + 0.1);
    // 30 a second, less the frames lost while the screenshot was being
    // taken (it holds the page up for a few tenths of a second). The other
    // tests, which take none, check the rate properly.
    expect(frameRate(probe)).toBeGreaterThan(20);
    expect(frameRate(probe)).toBeLessThan(30.6);
    expect(state.last!.size).toBe(Number(probe.format.size));

    const frame = frameAt(file, 2.0, DEMO.width, DEMO.height, 'demo-frame');
    const shot = pngPicture(`${OUT}/demo-page-while-recording.png`, DEMO.width, DEMO.height);
    const c4 = keyColumn(quad, 60);

    // The bar is there: white, on C4, a couple of centimetres up.
    for (const channel of pixel(frame, c4.above(0.03).x, c4.above(0.03).y)) {
      expect(channel).toBeGreaterThan(200);
    }
    // The felt behind unplayed keys stays dark even with the pedal down.
    const felt = keyColumn(quad, 40).above(0.0015);
    const [, lineGreen, lineBlue] = pixel(frame, felt.x, felt.y);
    const [, feltGreen, feltBlue] = pixel(background, felt.x, felt.y);
    console.log(`pedal line: green/blue ${lineGreen}/${lineBlue} in the file, ${feltGreen}/${feltBlue} bare`);
    expect(Math.max(lineGreen, lineBlue)).toBeLessThan(80);
    expect(Math.max(feltGreen, feltBlue)).toBeLessThan(80);

    // The outline, the controls and the readout are on the page...
    const onPage = {
      keys: difference(shot, background, KEYS),
      panel: difference(shot, background, PANEL),
      hud: difference(shot, background, HUD),
    };
    // ...and not in the file, which there shows the bare keyboard and room.
    const inFile = {
      keys: difference(frame, background, KEYS),
      panel: difference(frame, background, PANEL),
      hud: difference(frame, background, HUD),
    };
    console.log('difference from the bare picture, page vs file:', onPage, inFile);
    expect(onPage.keys).toBeGreaterThan(8);
    expect(onPage.panel).toBeGreaterThan(8);
    expect(onPage.hud).toBeGreaterThan(3);
    expect(inFile.keys).toBeLessThan(3);
    expect(inFile.panel).toBeLessThan(2);
    expect(inFile.hud).toBeLessThan(2);
    expect(errors).toEqual([]);
  });

  test('unticking "Include the bars" records the picture alone', async ({ page }) => {
    const errors = watchErrors(page);
    const quad = await openDemo(page);
    const background = await demoBackground(page);
    await page.evaluate(() => {
      const now = performance.now();
      window.__pmidi.injectNote({ kind: 'on', midi: 60, timeMs: now });
      window.__pmidi.injectPedal({ kind: 'on', timeMs: now });
    });
    await page.locator('#record [data-option=bars]').uncheck();
    await expect(page.locator('#record [data-option=sync]')).toBeDisabled();

    const { file } = await recordWithR(page, 'demo-no-bars', async () => {
      await page.waitForTimeout(2000);
      await page.screenshot({ path: `${OUT}/demo-no-bars-page.png` });
    });
    const probe = ffprobe(file);
    expectPlayableMp4(file, probe);
    const frame = frameAt(file, 1.0, DEMO.width, DEMO.height, 'demo-no-bars-frame');
    const shot = pngPicture(`${OUT}/demo-no-bars-page.png`, DEMO.width, DEMO.height);

    // On the page the bar is plain to see; in the file the whole picture is
    // the bare keyboard.
    const c4 = keyColumn(quad, 60).above(0.03);
    expect(pixel(shot, c4.x, c4.y)[0]).toBeGreaterThan(200);
    expect(pixel(frame, c4.x, c4.y)[0]).toBeLessThan(60);
    const whole: Region = { x: 0, y: 0, width: DEMO.width, height: DEMO.height };
    expect(difference(frame, background, whole)).toBeLessThan(1.5);
    expect(errors).toEqual([]);
  });

  /**
   * Flash a marker in the picture at the instant a key is "struck", and
   * report the note the way the detector would: `lagMs` later, back-dated.
   */
  async function strikes(page: Page, midis: number[], lagMs: number): Promise<void> {
    await page.evaluate(
      async ({ midis, lagMs }) => {
        const picture = document.querySelector<HTMLCanvasElement>('#stage canvas:not(#bars)')!;
        const ctx = picture.getContext('2d')!;
        const frame = (): Promise<number> => new Promise((resolve) => requestAnimationFrame(resolve));
        const wait = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));
        for (const midi of midis) {
          await wait(700);
          const struck = await frame();
          ctx.fillStyle = '#fff';
          ctx.fillRect(40, 40, 80, 80);
          setTimeout(() => window.__pmidi.injectNote({ kind: 'on', midi, timeMs: struck }), lagMs);
          setTimeout(() => window.__pmidi.injectNote({ kind: 'off', midi, timeMs: struck + 250 }), lagMs + 250);
          await wait(200);
          ctx.fillStyle = '#000';
          ctx.fillRect(40, 40, 80, 80);
        }
        await wait(700);
      },
      { midis, lagMs },
    );
  }

  const MARKER: Region = { x: 50, y: 50, width: 60, height: 60 };

  /** For each strike: how long after the marker flashed the bar first showed, ms. */
  function barLags(file: string, quad: Quad, midis: number[]): number[] {
    const times = frameTimes(file);
    const flashes = onsets(times, brightness(file, MARKER), 128);
    expect(flashes).toHaveLength(midis.length);
    return midis.map((midi, i) => {
      const base = keyColumn(quad, midi).base;
      // Measure at the baseline. The tip takes more than one frame to
      // reach a sample centred five pixels above it at 0.12 m/s.
      const foot: Region = { x: Math.round(base.x) - 3, y: Math.round(base.y) - 2, width: 6, height: 2 };
      const appeared = onsets(times, brightness(file, foot), 100).find((t) => t > flashes[i] - 0.2);
      expect(appeared, `bar for strike ${i}`).toBeDefined();
      return Math.round(((appeared as number) - flashes[i]) * 1000);
    });
  }

  const STRUCK = [48, 60, 72, 84];
  const DETECTION_LAG_MS = 160;

  test('with "Start each bar on its note", bars begin on the strike', async ({ page }) => {
    const errors = watchErrors(page);
    const quad = await openDemo(page, 'demoScript=off&pedalLine=1');
    await expect(page.locator('#record [data-option=sync]')).toBeChecked();
    const { file, state } = await recordWithR(page, 'demo-in-time', () => strikes(page, STRUCK, DETECTION_LAG_MS));
    const probe = ffprobe(file);
    expectPlayableMp4(file, probe);
    // The file covers key press to key press, though it is made half a second late.
    expect(Math.abs(Number(probe.format.duration) - state.last!.durationMs / 1000)).toBeLessThan(0.15);
    expect(frameRate(probe)).toBeGreaterThan(27);

    const lags = barLags(file, quad, STRUCK);
    console.log(`bars in time: bar appears ${lags.join(', ')} ms after the strike is seen`);
    // Within a frame either way.
    for (const lag of lags) expect(Math.abs(lag)).toBeLessThanOrEqual(40);
    expect(errors).toEqual([]);
  });

  test('without it, bars begin when the note was detected', async ({ page }) => {
    const errors = watchErrors(page);
    const quad = await openDemo(page, 'demoScript=off&pedalLine=1');
    await page.locator('#record [data-option=sync]').uncheck();
    const { file } = await recordWithR(page, 'demo-live-bars', () => strikes(page, STRUCK, DETECTION_LAG_MS));
    expectPlayableMp4(file, ffprobe(file));
    const lags = barLags(file, quad, STRUCK);
    console.log(`bars as live: bar appears ${lags.join(', ')} ms after the strike is seen`);
    for (const lag of lags) {
      expect(lag).toBeGreaterThanOrEqual(DETECTION_LAG_MS - 50);
      expect(lag).toBeLessThanOrEqual(DETECTION_LAG_MS + 90);
    }
    expect(errors).toEqual([]);
  });

  test('the button and the last-recording link work, and a second recording replaces the first', async ({
    page,
  }) => {
    const errors = watchErrors(page);
    await openDemo(page);
    const button = page.locator('#record button');
    await button.click();
    await expect(button).toHaveText('Stop');
    await expect(button).toHaveAttribute('aria-pressed', 'true');
    await page.waitForTimeout(1200);
    const first = page.waitForEvent('download');
    await button.click();
    const firstFile = await saveDownload(await first, 'demo-button-1');
    await expect(button).toHaveText('Record');
    const firstState = await recorderState(page);

    // The link saves the same file again.
    const again = page.waitForEvent('download');
    await page.locator('#record .pmidi-record-last a').click();
    const copy = await saveDownload(await again, 'demo-button-1-again');
    expect(readFileSync(copy).equals(readFileSync(firstFile))).toBe(true);

    // W still only hides the outline; it has nothing to do with recording.
    await page.keyboard.press('w');
    expect((await recorderState(page)).recording).toBe(false);

    // Recordings made a second apart get different names; the old link goes.
    await page.waitForTimeout(1100);
    const { state } = await recordWithR(page, 'demo-button-2', () => page.waitForTimeout(1000));
    expect(state.last!.filename).not.toBe(firstState.last!.filename);
    await expect(page.locator('#record .pmidi-record-last a')).toHaveCount(1);
    await expect(page.locator('#record .pmidi-record-last a')).toHaveText(state.last!.filename);
    expect(errors).toEqual([]);
  });

  test('the controls only show in the play phase', async ({ page }) => {
    await page.goto('/');
    await expect(page.locator('body')).toHaveAttribute('data-phase', 'setup');
    await expect(page.locator('#record')).toBeHidden();
    await page.keyboard.press('r');
    await page.waitForTimeout(300);
    expect(await recorderState(page)).toMatchObject({ recording: false });
    expect((await recorderState(page)).busy).toBeUndefined();
    // The panel does not change width as the time counts up.
    await openDemo(page);
    const width = () => page.locator('#panel').evaluate((el) => el.getBoundingClientRect().width);
    const before = await width();
    await page.keyboard.press('r');
    await page.waitForTimeout(1300);
    expect(await width()).toBe(before);
    const downloading = page.waitForEvent('download');
    await page.keyboard.press('r');
    await downloading;
  });
});

// ---------------------------------------------------------------------------

test.describe('camera and microphone', () => {
  test.beforeAll(startNoteServer);
  test.afterAll(stopNoteServer);

  const CAMERA = { width: 1920, height: 1080 };
  const QUAD: Quad = [
    { x: 192, y: 810 },
    { x: 1728, y: 810 },
    { x: 1786, y: 972 },
    { x: 134, y: 972 },
  ];

  async function openCamera(page: Page): Promise<void> {
    await page.setViewportSize(CAMERA);
    await page.goto(`/?server=ws://localhost:${NOTE_SERVER_PORT}/ws&hands=0&wireframeOpacity=1&pedalLine=1`);
    await page.locator('#start').click();
    await expect(page.locator('body')).not.toHaveAttribute('data-phase', 'setup', { timeout: 15_000 });
    const size = await page.evaluate(() => {
      const video = document.querySelector<HTMLVideoElement>('#video')!;
      return { width: video.videoWidth, height: video.videoHeight };
    });
    expect(size).toEqual(CAMERA);
    await page.evaluate((quad) => window.__pmidi.applyCalibration(quad), QUAD);
    await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
    // Notes are arriving from the scripted server.
    await expect.poll(() => page.evaluate(() => window.__pmidi.noteLog.length), { timeout: 15_000 }).toBeGreaterThan(4);
  }

  test('records 1920x1080 with microphone and bars, ignoring legacy pedal line flags', async ({
    page,
  }) => {
    const errors = watchErrors(page);
    await openCamera(page);
    const pressed = Date.now();
    const { file, state } = await recordWithR(page, 'camera', async () => {
      await page.waitForTimeout(3000);
      await page.screenshot({ path: `${OUT}/camera-page-while-recording.png` });
      await page.waitForTimeout(3000);
    });
    const wallS = (Date.now() - pressed) / 1000;
    expect(state.error).toBeUndefined();
    // A note server with a second-pass detector (the fake one has one) makes
    // the recording run refineDelayMs behind instead of syncDelayMs, and it is
    // finished that much later after stop. Must match DEFAULT_RECORD_SETTINGS.
    const refining = await page.evaluate(() => typeof window.__pmidiCapture?.status().refine === 'string');
    const extraDelayS = refining ? (2500 - 500) / 1000 : 0;

    const probe = ffprobe(file);
    console.log(
      `camera: ${probe.video.codec_name} ${probe.video.profile} ${probe.video.width}x${probe.video.height} ` +
        `${probe.video.nb_frames} frames in ${probe.video.duration} s (${frameRate(probe).toFixed(2)} fps), ` +
        `${probe.audio?.codec_name} ${probe.audio?.profile} ${probe.audio?.sample_rate} Hz x${probe.audio?.channels} ` +
        `${probe.audio?.duration} s, ${wallS.toFixed(2)} s between key presses, ${probe.format.bit_rate} bit/s`,
    );
    expectPlayableMp4(file, probe);
    expect(probe.streams).toHaveLength(2);
    expect([probe.video.width, probe.video.height]).toEqual([CAMERA.width, CAMERA.height]);
    expect(probe.video.profile).toBe('High');
    expect(probe.audio?.codec_name).toBe('aac');
    expect(state.last?.mimeType).toMatch(/mp4a/);
    // The microphone's own rate (Chrome's stand-in gives 44.1 kHz), not the
    // 16 kHz the note server is sent.
    expect(Number(probe.audio?.sample_rate)).toBeGreaterThanOrEqual(44100);

    // Picture and sound both run from key press to key press.
    const seconds = Number(probe.format.duration);
    expect(Math.abs(seconds - state.last!.durationMs / 1000)).toBeLessThan(0.15);
    // (The wall time includes this test's own two round trips to the page.)
    expect(seconds).toBeGreaterThan(wallS - extraDelayS - 1.2);
    expect(seconds).toBeLessThan(wallS + 0.1);
    expect(Math.abs(Number(probe.audio?.duration) - Number(probe.video.duration))).toBeLessThan(0.15);
    expect(frameRate(probe)).toBeGreaterThan(25);
    expect(frameRate(probe)).toBeLessThan(30.6);

    // The sound is the tone, all the way through, at its true pitch.
    const sound = audioSamples(file);
    expect(Math.abs(sound.length / AUDIO_RATE - seconds)).toBeLessThan(0.2);
    for (const from of [0.3, seconds / 2, seconds - 1.2]) {
      expect(rms(sound, from, from + 1), `level at ${from.toFixed(1)} s`).toBeGreaterThan(0.1);
      expect(Math.abs(pitch(sound, from, from + 1) - TONE_HZ), `pitch at ${from.toFixed(1)} s`).toBeLessThan(3);
    }
    // It fades in over the first sixth of a second, and after that not a
    // sample is dropped, repeated or out of place.
    expect(rms(sound, 0, 0.05)).toBeLessThan(0.02);
    const clicked = clicks(sound, TONE_HZ);
    console.log(`clicks in ${seconds.toFixed(1)} s of tone: ${clicked.length}`, clicked.map((t) => t.toFixed(3)));
    expect(clicked).toEqual([]);

    // C4 lights up. The unplayed far left edge stays green for the whole take.
    const times = frameTimes(file);
    const c4 = keyColumn(QUAD, 60).above(0.02);
    const barFoot: Region = { x: Math.round(c4.x) - 3, y: Math.round(c4.y) - 3, width: 6, height: 6 };
    const edge = keyColumn(QUAD, 24).base;
    const line: Region = { x: Math.round(edge.x) - 20, y: Math.round(edge.y) - 1, width: 40, height: 2 };
    const redOf = (region: Region): number[] => {
      const crop = `crop=${region.width}:${region.height}:${region.x}:${region.y},scale=1:1:flags=area`;
      const rgb = ffmpegBytes([...EVERY_FRAME(file), '-vf', crop, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']);
      expect(rgb.length).toBe(times.length * 3);
      return times.map((_, i) => rgb[i * 3]);
    };
    const barRed = redOf(barFoot);
    const lineRed = redOf(line);
    expect(Math.max(...barRed)).toBeGreaterThan(200);
    expect(Math.min(...barRed)).toBeLessThan(130);
    expect(Math.max(...lineRed)).toBeLessThan(80);

    // A frame with bars in it, for looking at; and the outline is not in it.
    const withBar = times[barRed.indexOf(Math.max(...barRed))];
    const frame = frameAt(file, withBar, CAMERA.width, CAMERA.height, 'camera-frame');
    const shot = pngPicture(`${OUT}/camera-page-while-recording.png`, CAMERA.width, CAMERA.height);
    // Between two key outlines on the front part of the keys there is, on the
    // page, a white line every few pixels; in the file only flat green.
    const strip: Region = { x: 400, y: 930, width: 1100, height: 4 };
    const spread = (picture: Picture): number => {
      let low = 255;
      let high = 0;
      for (let x = strip.x; x < strip.x + strip.width; x++) {
        const red = pixel(picture, x, strip.y + 2)[0];
        low = Math.min(low, red);
        high = Math.max(high, red);
      }
      return high - low;
    };
    console.log(`red across the keys: varies by ${spread(shot)} on the page, ${spread(frame)} in the file`);
    expect(spread(shot)).toBeGreaterThan(120);
    expect(spread(frame)).toBeLessThan(40);
    expect(errors).toEqual([]);
  });

  test('the page still draws 60 frames a second while recording 1920x1080', async ({ page }) => {
    const errors = watchErrors(page);
    await openCamera(page);

    /** Frame intervals over `ms`, and the time spent inside recorder.frame. */
    const measure = (ms: number) =>
      page.evaluate(
        (duration) =>
          new Promise<{ fps: number; median: number; p95: number; worst: number; slow: number; recorderMs: number }>(
            (resolve) => {
              const recorder = window.__pmidi.recorder;
              const original = recorder.frame;
              let spent = 0;
              let calls = 0;
              recorder.frame = (now: number) => {
                const before = performance.now();
                original(now);
                spent += performance.now() - before;
                calls++;
              };
              const stamps: number[] = [];
              const step = (t: number): void => {
                stamps.push(t);
                if (t - stamps[0] < duration) {
                  requestAnimationFrame(step);
                  return;
                }
                recorder.frame = original;
                const gaps = stamps.slice(1).map((v, i) => v - stamps[i]).sort((a, b) => a - b);
                const at = (q: number): number => gaps[Math.min(gaps.length - 1, Math.floor(q * gaps.length))];
                resolve({
                  fps: (1000 * gaps.length) / (stamps[stamps.length - 1] - stamps[0]),
                  median: at(0.5),
                  p95: at(0.95),
                  worst: gaps[gaps.length - 1],
                  slow: gaps.filter((gap) => gap > 25).length,
                  recorderMs: spent / Math.max(1, calls),
                });
              };
              requestAnimationFrame(step);
            },
          ),
        ms,
      );
    const describe = (label: string, m: Awaited<ReturnType<typeof measure>>): void =>
      console.log(
        `${label}: ${m.fps.toFixed(1)} fps, median ${m.median.toFixed(1)} ms, 95% ${m.p95.toFixed(1)} ms, ` +
          `worst ${m.worst.toFixed(1)} ms, ${m.slow} frames over 25 ms, recorder ${m.recorderMs.toFixed(2)} ms per frame`,
      );

    const idle = await measure(4000);
    describe('not recording          ', idle);
    const modes: [string, { includeBars: boolean; syncBars?: boolean }][] = [
      ['recording, bars in time', { includeBars: true, syncBars: true }],
      ['recording, bars as live', { includeBars: true, syncBars: false }],
      ['recording, no bars     ', { includeBars: false }],
    ];
    for (const [label, options] of modes) {
      await page.evaluate((o) => window.__pmidi.recorder.start(o), options);
      await page.waitForTimeout(800);
      const during = await measure(5000);
      describe(label, during);
      const downloading = page.waitForEvent('download');
      await page.evaluate(() => window.__pmidi.recorder.stop().then(() => undefined));
      const file = await saveDownload(await downloading, `camera-fps-${label.trim().replace(/[ ,]+/g, '-')}`);
      const probe = ffprobe(file);
      console.log(`  file: ${probe.video.nb_frames} frames, ${frameRate(probe).toFixed(2)} fps`);
      // The screen's rate is kept (60 Hz here), with at most the odd late frame.
      expect(during.fps).toBeGreaterThan(idle.fps - 3);
      expect(during.median).toBeLessThan(idle.median + 1.5);
      expect(during.slow).toBeLessThanOrEqual(idle.slow + 5);
      expect(during.recorderMs).toBeLessThan(4);
      // 30 a second. On a busy machine the video encoder can take a few
      // tenths of a second to get going and drops frames until it has.
      expect(frameRate(probe)).toBeGreaterThan(27);
      expect(frameRate(probe)).toBeLessThan(30.6);
    }
    expect(errors).toEqual([]);
  });
});

// ---------------------------------------------------------------------------

test.describe('the recorder on its own', () => {
  async function bench(page: Page, mode: 'beeps' | 'tones'): Promise<void> {
    await page.goto('/?demo=1&demoScript=off');
    await expect(page.locator('body')).toHaveAttribute('data-phase', 'play');
    await page.evaluate(async (benchMode) => {
      const load = (path: string): Promise<unknown> => import(/* @vite-ignore */ path);
      const { createRecorder } = (await load('/src/record/recorder.ts')) as typeof import('../src/record/recorder');
      const { createBarRenderer } = (await load('/src/render/bars.ts')) as typeof import('../src/render/bars');

      const world = { width: 1280, height: 720 };
      let picture = document.createElement('canvas');
      let flashUntil = 0;
      let colour = '#101418';
      const paint = (now: number): void => {
        const ctx = picture.getContext('2d')!;
        ctx.fillStyle = colour;
        ctx.fillRect(0, 0, picture.width, picture.height);
        if (now < flashUntil) {
          ctx.fillStyle = '#fff';
          ctx.fillRect(40, 40, 160, 160);
        }
      };
      const setPicture = (width: number, height: number, next: string): void => {
        picture = document.createElement('canvas');
        picture.width = world.width = width;
        picture.height = world.height = height;
        colour = next;
        paint(0);
      };
      setPicture(1280, 720, '#101418');

      const barsCanvas = document.createElement('canvas');
      barsCanvas.style.cssText = 'position:fixed;left:0;top:0;width:640px;height:360px;z-index:99';
      document.body.append(barsCanvas);
      const bars = createBarRenderer(barsCanvas, 1280, 720, { riseSpeedMps: 0.12, fadeHeightM: 0.55, barDepthM: 0.02 });
      bars.setCalibration(window.__pmidi.calibration()!);

      // The "microphone": our own AudioContext, running well before any recording.
      const audio = new AudioContext();
      await audio.resume();
      let track: MediaStreamTrack | null = null;
      let gain: GainNode | null = null;
      const setTone = (hz: number | null): void => {
        track?.stop();
        track = null;
        gain = null;
        if (hz === null) return;
        const oscillator = audio.createOscillator();
        oscillator.frequency.value = hz;
        gain = audio.createGain();
        gain.gain.value = benchMode === 'beeps' ? 0 : 0.5;
        const out = audio.createMediaStreamDestination();
        oscillator.connect(gain).connect(out);
        oscillator.start();
        track = out.stream.getAudioTracks()[0];
      };
      setTone(benchMode === 'beeps' ? 1000 : 440);
      await new Promise((resolve) => setTimeout(resolve, 600));

      const options: RecorderOptions = {
        picture: () => picture,
        barsCanvas,
        size: () => world,
        audioTrack: () => track,
        bars: () => bars,
        fps: 30,
      };
      const recorder = createRecorder(options);
      let strikeAt: ((now: number) => void) | null = null;
      const tick = (now: number): void => {
        if (strikeAt) {
          // Picture and sound change in this same frame.
          flashUntil = now + 120;
          if (gain) {
            gain.gain.setValueAtTime(0.8, audio.currentTime);
            gain.gain.setValueAtTime(0, audio.currentTime + 0.12);
          }
          strikeAt(now);
          strikeAt = null;
        }
        paint(now);
        bars.frame(now);
        recorder.frame(now);
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);

      const bench: Bench = {
        recorder,
        bars,
        strike: () => new Promise((resolve) => (strikeAt = resolve)),
        setTone,
        loseSound: () => track?.stop(),
        setPicture,
        result: null,
      };
      window.__bench = bench;
    }, mode);
  }

  const FLASH: Region = { x: 60, y: 60, width: 120, height: 120 };
  const STRUCK = [50, 62, 74, 86];

  /** Record four strikes whose notes are reported 160 ms late; returns the file. */
  async function recordStrikes(page: Page, name: string, syncBars: boolean): Promise<string> {
    const downloading = page.waitForEvent('download');
    await page.evaluate(
      async ({ midis, sync }) => {
        const bench = window.__bench;
        const wait = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));
        await bench.recorder.start({ includeBars: true, syncBars: sync });
        for (const midi of midis) {
          await wait(800);
          const struck = await bench.strike();
          setTimeout(() => bench.bars.noteOn(midi, struck), 160);
          setTimeout(() => bench.bars.noteOff(midi, struck + 200), 360);
        }
        await wait(800);
        const result = await bench.recorder.stop();
        bench.result = result && { durationMs: result.durationMs, size: result.blob.size };
      },
      { midis: STRUCK, sync: syncBars },
    );
    return saveDownload(await downloading, name);
  }

  function landings(file: string, quad: Quad): { beep: number[]; bar: number[] } {
    const times = frameTimes(file);
    const flashes = onsets(times, brightness(file, FLASH), 128);
    const beeps = soundOnsets(audioSamples(file));
    expect(flashes).toHaveLength(STRUCK.length);
    expect(beeps).toHaveLength(STRUCK.length);
    const bar = STRUCK.map((midi, i) => {
      const base = keyColumn(quad, midi).base;
      // Measure at the baseline. The tip takes more than one frame to
      // reach a sample centred five pixels above it at 0.12 m/s.
      const foot: Region = { x: Math.round(base.x) - 3, y: Math.round(base.y) - 2, width: 6, height: 2 };
      const appeared = onsets(times, brightness(file, foot), 100).find((t) => t > flashes[i] - 0.2);
      expect(appeared, `bar for strike ${i}`).toBeDefined();
      return Math.round(((appeared as number) - flashes[i]) * 1000);
    });
    return { beep: beeps.map((t, i) => Math.round((t - flashes[i]) * 1000)), bar };
  }

  test('in time: the flash, the beep and the start of the bar land together', async ({ page }) => {
    const errors = watchErrors(page);
    await bench(page, 'beeps');
    const quad = (await page.evaluate(() => window.__pmidi.calibration()!.quad)) as Quad;
    const file = await recordStrikes(page, 'bench-in-time', true);
    const probe = ffprobe(file);
    expectPlayableMp4(file, probe);
    expect(probe.audio?.codec_name).toBe('aac');
    const { beep, bar } = landings(file, quad);
    console.log(`in time: beep ${beep.join(', ')} ms and bar ${bar.join(', ')} ms after the flash`);
    // A frame of the recording is 33 ms: all three are in the same one or the next.
    for (const ms of beep) expect(Math.abs(ms)).toBeLessThanOrEqual(45);
    for (const ms of bar) expect(Math.abs(ms)).toBeLessThanOrEqual(40);
    // Start to stop was 4 x 0.8 s and a bit; the file is that long, sound included.
    const result = await page.evaluate(() => window.__bench.result);
    expect(Math.abs(Number(probe.format.duration) - result!.durationMs / 1000)).toBeLessThan(0.15);
    expect(Math.abs(Number(probe.audio?.duration) - Number(probe.video.duration))).toBeLessThan(0.15);
    expect(errors).toEqual([]);
  });

  test('as live: flash and beep together, the bar a detection time later', async ({ page }) => {
    const errors = watchErrors(page);
    await bench(page, 'beeps');
    const quad = (await page.evaluate(() => window.__pmidi.calibration()!.quad)) as Quad;
    const file = await recordStrikes(page, 'bench-as-live', false);
    const probe = ffprobe(file);
    expectPlayableMp4(file, probe);
    const { beep, bar } = landings(file, quad);
    console.log(`as live: beep ${beep.join(', ')} ms and bar ${bar.join(', ')} ms after the flash`);
    for (const ms of beep) expect(Math.abs(ms)).toBeLessThanOrEqual(45);
    for (const ms of bar) {
      expect(ms).toBeGreaterThanOrEqual(110);
      expect(ms).toBeLessThanOrEqual(250);
    }
    expect(errors).toEqual([]);
  });

  test('a changed microphone, a lost one and a picture of another size do not end the file', async ({
    page,
  }) => {
    const errors = watchErrors(page);
    await bench(page, 'tones');
    const downloading = page.waitForEvent('download');
    const told = await page.evaluate(async () => {
        const bench = window.__bench;
        const wait = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));
        const errorsSeen: (string | undefined)[] = [];
        await bench.recorder.start({ syncBars: false });
        // A second start is harmless.
        await bench.recorder.start({ syncBars: false });
        await wait(2000);
        // Another microphone is chosen (the page stops the old track and
        // offers a new one), and the camera changes to a 4:3 one.
        bench.setTone(880);
        bench.setPicture(640, 480, '#c02020');
        await wait(2000);
        errorsSeen.push(bench.recorder.state().error);
        // Then the microphone goes altogether.
        bench.loseSound();
        await wait(2000);
        errorsSeen.push(bench.recorder.state().error);
        const stillRecording = bench.recorder.state().recording;
        // And a third is plugged in.
        bench.setTone(1320);
        await wait(2000);
        errorsSeen.push(bench.recorder.state().error);
        const result = await bench.recorder.stop();
        const afterwards = await bench.recorder.stop();
        return {
          errorsSeen,
          stillRecording,
          durationMs: result?.durationMs,
          stoppedTwice: afterwards,
        };
    });
    const file = await saveDownload(await downloading, 'bench-changes');
    expect(told.errorsSeen[0]).toBeUndefined();
    expect(told.errorsSeen[1]).toMatch(/microphone stopped/);
    expect(told.errorsSeen[2]).toBeUndefined();
    expect(told.stillRecording).toBe(true);
    expect(told.stoppedTwice).toBeNull();

    const probe = ffprobe(file);
    expectPlayableMp4(file, probe);
    // One size from start to end, whatever the camera did.
    expect([probe.video.width, probe.video.height]).toEqual([1280, 720]);
    const seconds = Number(probe.format.duration);
    expect(Math.abs(seconds - told.durationMs! / 1000)).toBeLessThan(0.15);
    expect(seconds).toBeGreaterThan(7.9);
    // The sound runs the whole length of the picture, silence included.
    expect(Math.abs(Number(probe.audio?.duration) - Number(probe.video.duration))).toBeLessThan(0.15);

    // First microphone, second microphone, silence, third microphone: each
    // where it happened, so the silence did not shift what came after it.
    const sound = audioSamples(file);
    expect(Math.abs(pitch(sound, 0.6, 1.7) - 440)).toBeLessThan(3);
    expect(Math.abs(pitch(sound, 2.4, 3.7) - 880)).toBeLessThan(5);
    expect(rms(sound, 2.4, 3.7)).toBeGreaterThan(0.2);
    expect(rms(sound, 4.4, 5.8)).toBeLessThan(0.002);
    expect(rms(sound, 5.0, 5.9)).toBeLessThan(0.002);
    expect(Math.abs(pitch(sound, 6.5, 7.8) - 1320)).toBeLessThan(8);
    expect(rms(sound, 6.5, 7.8)).toBeGreaterThan(0.2);

    // The first picture fills the frame; the 4:3 one sits in the middle with black at the sides.
    const early = frameAt(file, 1.0, 1280, 720, 'bench-changes-early');
    const late = frameAt(file, 5.0, 1280, 720, 'bench-changes-late');
    expect(pixel(early, 60, 360)[0]).toBeLessThan(40);
    expect(pixel(early, 640, 360)[2]).toBeGreaterThan(pixel(early, 640, 360)[0] + 4); // bluish grey
    expect(pixel(late, 640, 360)[0]).toBeGreaterThan(150); // red
    expect(pixel(late, 640, 360)[1]).toBeLessThan(80);
    for (const x of [40, 120, 1160, 1240]) {
      for (const channel of pixel(late, x, 360)) expect(channel).toBeLessThan(24);
    }
    expect(pixel(late, 200, 360)[0]).toBeGreaterThan(150); // 4:3 starts at x = 160
    expect(errors).toEqual([]);
  });
});
