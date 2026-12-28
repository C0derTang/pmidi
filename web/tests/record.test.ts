// @vitest-environment jsdom
/**
 * The recorder's logic with the browser's media machinery replaced by
 * stand-ins: what is painted and in what order, when the MediaRecorder is
 * started and stopped, what happens to the sound, and what goes wrong
 * gracefully. That a real file comes out is checked in e2e/record.spec.ts.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { BarPastView, BarRenderer } from '../src/render/bars';
import {
  chooseMimeType,
  createRecorder,
  fitInside,
  formatElapsed,
  mountRecordControls,
  recordingFilename,
  videoBitsPerSecond,
  type Recorder,
  type RecorderOptions,
  type RecorderState,
} from '../src/record/recorder';

// ------------------------------------------------------------ stand-ins

/** Every paint on every 2D canvas, in order. */
let paints: { target: HTMLCanvasElement; op: string; source?: unknown; args: number[] }[] = [];

class FakeTrack {
  readyState: 'live' | 'ended' = 'live';
  clones: FakeTrack[] = [];
  constructor(
    readonly kind: 'audio' | 'video',
    readonly settings: MediaTrackSettings = {},
    readonly cloneOf: FakeTrack | null = null,
  ) {}
  stop(): void {
    this.readyState = 'ended';
  }
  clone(): FakeTrack {
    const copy = new FakeTrack(this.kind, this.settings, this);
    this.clones.push(copy);
    return copy;
  }
  getSettings(): MediaTrackSettings {
    return this.settings;
  }
}

class FakeStream {
  constructor(readonly tracks: FakeTrack[] = []) {}
  getTracks(): FakeTrack[] {
    return this.tracks;
  }
  getVideoTracks(): FakeTrack[] {
    return this.tracks.filter((t) => t.kind === 'video');
  }
  getAudioTracks(): FakeTrack[] {
    return this.tracks.filter((t) => t.kind === 'audio');
  }
}

class FakeNode {
  connections: FakeNode[] = [];
  connect(to: FakeNode): FakeNode {
    this.connections.push(to);
    return to;
  }
  disconnect(): void {
    this.connections = [];
  }
}

class FakeSource extends FakeNode {
  constructor(readonly stream: FakeStream) {
    super();
  }
}

class FakeGain extends FakeNode {
  /** [value, time] of everything scheduled on the gain. */
  schedule: [string, number, number][] = [];
  gain = {
    setValueAtTime: (value: number, time: number) => void this.schedule.push(['set', value, time]),
    linearRampToValueAtTime: (value: number, time: number) =>
      void this.schedule.push(['ramp', value, time]),
  };
}

class FakeConstant extends FakeNode {
  offset = { value: 1 };
  started = false;
  stopped = false;
  start(): void {
    this.started = true;
  }
  stop(): void {
    this.stopped = true;
  }
}

class FakeDelay extends FakeNode {
  delayTime = { value: 0 };
  constructor(readonly maxDelay: number) {
    super();
  }
}

class FakeDestination extends FakeNode {
  channelCount = 2;
  channelCountMode = 'explicit';
  stream = new FakeStream([new FakeTrack('audio')]);
}

class FakeAudioContext {
  static made: FakeAudioContext[] = [];
  /** False makes the context look as if its audio device never opens. */
  static flows = true;
  state: 'running' | 'suspended' | 'closed' = 'running';
  sampleRate: number;
  sources: FakeSource[] = [];
  delays: FakeDelay[] = [];
  destinations: FakeDestination[] = [];
  constants: FakeConstant[] = [];
  gains: FakeGain[] = [];
  private clock = 0;
  constructor(options?: { sampleRate?: number }) {
    this.sampleRate = options?.sampleRate ?? 48000;
    FakeAudioContext.made.push(this);
  }
  get currentTime(): number {
    if (FakeAudioContext.flows) this.clock += 0.01;
    return this.clock;
  }
  async resume(): Promise<void> {}
  async close(): Promise<void> {
    this.state = 'closed';
  }
  createMediaStreamSource(stream: FakeStream): FakeSource {
    const node = new FakeSource(stream);
    this.sources.push(node);
    return node;
  }
  createDelay(maxDelay: number): FakeDelay {
    const node = new FakeDelay(maxDelay);
    this.delays.push(node);
    return node;
  }
  createGain(): FakeGain {
    const node = new FakeGain();
    this.gains.push(node);
    return node;
  }
  createConstantSource(): FakeConstant {
    const node = new FakeConstant();
    this.constants.push(node);
    return node;
  }
  createMediaStreamDestination(): FakeDestination {
    const node = new FakeDestination();
    this.destinations.push(node);
    return node;
  }
}

class FakeMediaRecorder extends EventTarget {
  static made: FakeMediaRecorder[] = [];
  static supported: (type: string) => boolean = () => true;
  static isTypeSupported(type: string): boolean {
    return FakeMediaRecorder.supported(type);
  }
  state: 'inactive' | 'recording' = 'inactive';
  mimeType: string;
  timeslice: number | undefined;
  /** What the next stop hands over; null hands over nothing. */
  finalChunk: string | null = 'recorded-bytes';
  constructor(
    readonly stream: FakeStream,
    readonly options: MediaRecorderOptions,
  ) {
    super();
    this.mimeType = options.mimeType ?? '';
    FakeMediaRecorder.made.push(this);
  }
  start(timeslice?: number): void {
    if (this.state !== 'inactive') throw new Error('already started');
    this.state = 'recording';
    this.timeslice = timeslice;
  }
  emit(text: string): void {
    const event = new Event('dataavailable') as Event & { data: Blob };
    event.data = new Blob([text]);
    this.dispatchEvent(event);
  }
  stop(): void {
    if (this.state === 'inactive') throw new Error('not recording');
    this.state = 'inactive';
    // As in a browser: the last data and the stop event come later.
    queueMicrotask(() => {
      if (this.finalChunk !== null) this.emit(this.finalChunk);
      this.dispatchEvent(new Event('stop'));
    });
  }
  /** The encoder gives up: an error event, then the recorder stops itself. */
  fail(): void {
    this.dispatchEvent(new Event('error'));
  }
}

interface FakeBars {
  renderer: BarRenderer;
  views: { reachMs: number; canvas: HTMLCanvasElement; drawn: number[]; closed: boolean }[];
  refuse: boolean;
}

function fakeBars(): FakeBars {
  const out: FakeBars = { renderer: null as unknown as BarRenderer, views: [], refuse: false };
  out.renderer = {
    openPastView(reachMs: number): BarPastView {
      if (out.refuse) throw new Error('no more WebGL contexts');
      const canvas = document.createElement('canvas');
      canvas.width = 1280;
      canvas.height = 720;
      canvas.dataset.role = 'past-view';
      const view = { reachMs, canvas, drawn: [] as number[], closed: false };
      out.views.push(view);
      return {
        canvas,
        draw: (timeMs) => void view.drawn.push(timeMs),
        close: () => void (view.closed = true),
      };
    },
  } as unknown as BarRenderer;
  return out;
}

interface Rig {
  recorder: Recorder;
  options: RecorderOptions;
  picture: HTMLCanvasElement;
  barsCanvas: HTMLCanvasElement;
  bars: FakeBars;
  states: RecorderState[];
  downloads: { href: string; download: string }[];
  /** Set to change what the page offers the recorder. */
  world: {
    picture: HTMLCanvasElement | HTMLVideoElement | null;
    size: { width: number; height: number };
    track: FakeTrack | null;
    bars: BarRenderer | null;
  };
  /** Feed frames at the screen's rate for `ms`, starting after the last one fed. */
  run(ms: number, hz?: number): void;
  nowMs: number;
  media(): FakeMediaRecorder;
  /** Paints on the recording's own canvas (the one being captured). */
  output(): typeof paints;
}

let captured: HTMLCanvasElement[] = [];
let revoked: string[] = [];
let rigs: Rig[] = [];

function makeCanvas(width: number, height: number, role: string): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  canvas.dataset.role = role;
  return canvas;
}

function rig(overrides: Partial<RecorderOptions> = {}): Rig {
  const picture = makeCanvas(1280, 720, 'picture');
  const barsCanvas = makeCanvas(2560, 1440, 'bars');
  document.body.append(barsCanvas);
  const bars = fakeBars();
  const states: RecorderState[] = [];
  const downloads: Rig['downloads'] = [];
  const world: Rig['world'] = {
    picture,
    size: { width: 1280, height: 720 },
    track: null,
    bars: bars.renderer,
  };
  const options: RecorderOptions = {
    picture: () => world.picture,
    barsCanvas,
    size: () => world.size,
    audioTrack: () => world.track as unknown as MediaStreamTrack | null,
    bars: () => world.bars,
    fps: 30,
    onState: (state) => states.push(state),
    ...overrides,
  };
  const recorder = createRecorder(options);
  const out: Rig = {
    recorder,
    options,
    picture,
    barsCanvas,
    bars,
    states,
    downloads,
    world,
    nowMs: performance.now() + 10,
    run(ms, hz = 60) {
      const step = 1000 / hz;
      const end = out.nowMs + ms;
      while (out.nowMs < end - 1e-6) {
        recorder.frame(out.nowMs);
        out.nowMs += step;
      }
    },
    media: () => FakeMediaRecorder.made[FakeMediaRecorder.made.length - 1],
    output: () => paints.filter((p) => captured.includes(p.target)),
  };
  rigs.push(out);
  return out;
}

beforeEach(() => {
  paints = [];
  captured = [];
  revoked = [];
  rigs = [];
  FakeMediaRecorder.made = [];
  FakeMediaRecorder.supported = () => true;
  FakeAudioContext.made = [];
  FakeAudioContext.flows = true;
  vi.stubGlobal('MediaRecorder', FakeMediaRecorder);
  vi.stubGlobal('MediaStream', FakeStream);
  vi.stubGlobal('AudioContext', FakeAudioContext);
  let urls = 0;
  vi.spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:fake/${++urls}`);
  vi.spyOn(URL, 'revokeObjectURL').mockImplementation((url) => void revoked.push(url));
  vi.spyOn(console, 'warn').mockImplementation(() => {});

  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
    this: HTMLCanvasElement,
  ) {
    const target = this;
    return {
      fillStyle: '',
      fillRect: (...args: number[]) => void paints.push({ target, op: 'fill', args }),
      drawImage: (source: unknown, ...args: number[]) =>
        void paints.push({ target, op: 'draw', source, args }),
    } as unknown as CanvasRenderingContext2D;
  } as unknown as typeof HTMLCanvasElement.prototype.getContext);
  (HTMLCanvasElement.prototype as { captureStream?: unknown }).captureStream = function (
    this: HTMLCanvasElement,
  ) {
    captured.push(this);
    return new FakeStream([new FakeTrack('video')]);
  };
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
    this: HTMLAnchorElement,
  ) {
    if (this.download) rigs[rigs.length - 1]?.downloads.push({ href: this.href, download: this.download });
  });
});

afterEach(() => {
  for (const r of rigs) r.recorder.destroy();
  document.body.replaceChildren();
  document.head.replaceChildren();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  delete (HTMLCanvasElement.prototype as { captureStream?: unknown }).captureStream;
});

const roleOf = (source: unknown): string => (source as HTMLCanvasElement).dataset?.role ?? '?';

// ---------------------------------------------------------------- helpers

describe('helpers', () => {
  it('names files by local date and time', () => {
    expect(recordingFilename(new Date(2026, 11, 12, 20, 30, 15), 'mp4')).toBe('pmidi-2026-12-12-203015.mp4');
    expect(recordingFilename(new Date(2027, 0, 3, 4, 5, 6), 'webm')).toBe('pmidi-2027-01-03-040506.webm');
  });

  it('prefers MP4 with H.264 and AAC, then WebM', () => {
    expect(chooseMimeType(true, () => true)).toEqual({
      mimeType: 'video/mp4;codecs="avc1.640028,mp4a.40.2"',
      extension: 'mp4',
    });
    expect(chooseMimeType(false, () => true)).toEqual({
      mimeType: 'video/mp4;codecs="avc1.640028"',
      extension: 'mp4',
    });
    const noMp4 = (type: string): boolean => !type.startsWith('video/mp4');
    expect(chooseMimeType(true, noMp4)).toEqual({ mimeType: 'video/webm;codecs="vp9,opus"', extension: 'webm' });
    expect(chooseMimeType(false, noMp4)?.mimeType).toBe('video/webm;codecs="vp9"');
    expect(chooseMimeType(true, (type) => type === 'video/webm')?.extension).toBe('webm');
    expect(chooseMimeType(true, () => false)).toBeNull();
  });

  it('asks for 8 Mbit/s at 1080p30 and scales sensibly', () => {
    expect(videoBitsPerSecond(1920, 1080, 30)).toBe(8_000_000);
    const hd = videoBitsPerSecond(1280, 720, 30);
    expect(hd).toBeGreaterThan(4_000_000);
    expect(hd).toBeLessThan(5_000_000);
    expect(videoBitsPerSecond(1920, 1080, 60)).toBeGreaterThan(10_000_000);
    expect(videoBitsPerSecond(160, 90, 30)).toBe(2_000_000);
    expect(videoBitsPerSecond(7680, 4320, 60)).toBe(24_000_000);
  });

  it('fits one picture inside another', () => {
    expect(fitInside(1920, 1080, 1920, 1080)).toEqual({ x: 0, y: 0, width: 1920, height: 1080 });
    expect(fitInside(1280, 720, 1920, 1080)).toEqual({ x: 0, y: 0, width: 1920, height: 1080 });
    expect(fitInside(640, 480, 1920, 1080)).toEqual({ x: 240, y: 0, width: 1440, height: 1080 });
    expect(fitInside(1920, 800, 1280, 720)).toEqual({ x: 0, y: 94, width: 1280, height: 533 });
    expect(fitInside(0, 0, 100, 50)).toEqual({ x: 0, y: 0, width: 100, height: 50 });
  });

  it('formats elapsed time', () => {
    expect(formatElapsed(0)).toBe('0:00');
    expect(formatElapsed(7_900)).toBe('0:07');
    expect(formatElapsed(760_000)).toBe('12:40');
    expect(formatElapsed(3_723_000)).toBe('1:02:03');
    expect(formatElapsed(-5)).toBe('0:00');
  });
});

// --------------------------------------------------------------- recorder

describe('recording as things happen', () => {
  const live = { syncBars: false };

  it('paints the picture and then the bars, and nothing else', async () => {
    const r = rig();
    await r.recorder.start(live);
    expect(r.recorder.state().recording).toBe(true);
    expect(captured).toHaveLength(1);
    expect([captured[0].width, captured[0].height]).toEqual([1280, 720]);
    // The canvas being recorded is not in the page.
    expect(captured[0].isConnected).toBe(false);

    r.run(100);
    const output = r.output();
    expect(output.length).toBeGreaterThanOrEqual(6);
    for (let i = 0; i < output.length; i += 2) {
      expect(roleOf(output[i].source)).toBe('picture');
      expect(output[i].args).toEqual([0, 0, 1280, 720]);
      expect(roleOf(output[i + 1].source)).toBe('bars');
      // Scaled from the bars canvas's own size to the picture's.
      expect(output[i + 1].args).toEqual([0, 0, 1280, 720]);
    }
    expect(r.bars.views).toHaveLength(0);
  });

  it('leaves the bars out when asked', async () => {
    const r = rig();
    await r.recorder.start({ includeBars: false });
    r.run(200);
    expect(r.output().length).toBeGreaterThan(3);
    expect(r.output().every((p) => roleOf(p.source) === 'picture')).toBe(true);
    expect(r.bars.views).toHaveLength(0);
  });

  it('records at its own frame rate whatever the screen does', async () => {
    for (const hz of [60, 120, 50]) {
      const r = rig();
      await r.recorder.start({ includeBars: false });
      r.run(2000, hz);
      const count = r.output().length;
      expect(count, `${hz} Hz`).toBeGreaterThanOrEqual(hz === 50 ? 49 : 59);
      expect(count, `${hz} Hz`).toBeLessThanOrEqual(61);
      r.recorder.destroy();
      paints = [];
      captured = [];
    }
  });

  it('starts the MediaRecorder with the first painted frame', async () => {
    const r = rig();
    await r.recorder.start(live);
    const media = r.media();
    expect(media.state).toBe('inactive');
    expect(media.options.mimeType).toBe('video/mp4;codecs="avc1.640028"');
    expect(media.options.videoBitsPerSecond).toBe(videoBitsPerSecond(1280, 720, 30));
    expect(media.stream.getVideoTracks()).toHaveLength(1);
    expect(media.stream.getAudioTracks()).toHaveLength(0);
    r.run(20);
    expect(media.state).toBe('recording');
    expect(media.timeslice).toBe(1000);
  });

  it('waits for a picture that is not ready, without recording blanks', async () => {
    const r = rig();
    await r.recorder.start(live);
    r.world.picture = null;
    r.run(100);
    expect(r.media().state).toBe('inactive');
    expect(r.output()).toHaveLength(0);
    r.world.picture = r.picture;
    r.run(40);
    expect(r.media().state).toBe('recording');
  });

  it('stop gives the file, downloads it and keeps it as the last recording', async () => {
    const r = rig();
    await r.recorder.start(live);
    r.run(100);
    r.media().emit('first-');
    const result = await r.recorder.stop();
    expect(result).not.toBeNull();
    expect(await result!.blob.text()).toBe('first-recorded-bytes');
    expect(result!.filename).toMatch(/^pmidi-\d{4}-\d\d-\d\d-\d{6}\.mp4$/);
    expect(result!.mimeType).toContain('video/mp4');
    expect(result!.durationMs).toBeGreaterThanOrEqual(0);
    expect(result!.url).toBe('blob:fake/1');
    expect(r.downloads).toEqual([{ href: 'blob:fake/1', download: result!.filename }]);

    const state = r.recorder.state();
    expect(state.recording).toBe(false);
    expect(state.elapsedMs).toBe(0);
    expect(state.last).toBe(result);
    expect(state.error).toBeUndefined();
    expect(state.busy).toBeUndefined();
    // Not a valid MP4 here, so it is kept as recorded (and that is logged).
    expect(console.warn).toHaveBeenCalled();
    // The recording's canvas is given up.
    expect(captured[0].width).toBe(0);
  });

  it('reports each change of state', async () => {
    const r = rig();
    await r.recorder.start(live);
    r.run(50);
    await r.recorder.stop();
    const seen = r.states.map((s) => (s.recording ? 'recording' : (s.busy ?? 'idle')));
    expect(seen).toEqual(['starting', 'recording', 'saving', 'idle']);
    expect(r.states[r.states.length - 1].last).toBeDefined();
  });

  it('counts elapsed time while recording', async () => {
    const r = rig();
    expect(r.recorder.state()).toEqual({ recording: false, elapsedMs: 0 });
    await r.recorder.start(live);
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(r.recorder.state().elapsedMs).toBeGreaterThanOrEqual(25);
    expect(r.recorder.state().elapsedMs).toBeLessThan(500);
  });

  it('start while recording changes nothing; stop while idle gives null', async () => {
    const r = rig();
    expect(await r.recorder.stop()).toBeNull();
    const first = r.recorder.start(live);
    const second = r.recorder.start(live);
    await Promise.all([first, second]);
    await r.recorder.start(live);
    expect(FakeMediaRecorder.made).toHaveLength(1);
    r.run(50);

    const a = r.recorder.stop();
    const b = r.recorder.stop();
    expect(await a).toBe(await b);
    expect(await r.recorder.stop()).toBeNull();
    expect(r.downloads).toHaveLength(1);
  });

  it('a start asked for while the last file is being saved waits for it', async () => {
    const r = rig();
    await r.recorder.start(live);
    r.run(50);
    const stopping = r.recorder.stop();
    const next = r.recorder.start(live);
    await next;
    expect((await stopping)?.filename).toBeDefined();
    expect(FakeMediaRecorder.made).toHaveLength(2);
    expect(r.recorder.state().recording).toBe(true);
    // The previous file's URL went when the new recording began.
    expect(revoked).toEqual(['blob:fake/1']);
    expect(r.recorder.state().last).toBeUndefined();
  });

  it('says why when there is no picture', async () => {
    const r = rig();
    r.world.picture = null;
    await expect(r.recorder.start()).rejects.toThrow(/no picture/);
    expect(r.recorder.state()).toMatchObject({ recording: false });
    expect(r.recorder.state().error).toMatch(/Start the camera/);
    expect(FakeMediaRecorder.made).toHaveLength(0);

    // A video with nothing decoded yet counts as no picture.
    const video = document.createElement('video');
    Object.defineProperties(video, {
      videoWidth: { value: 1920 },
      videoHeight: { value: 1080 },
      readyState: { value: 1 },
    });
    r.world.picture = video;
    await expect(r.recorder.start()).rejects.toThrow(/no picture/);

    // And the next good start clears the message.
    r.world.picture = r.picture;
    await r.recorder.start(live);
    expect(r.recorder.state().error).toBeUndefined();
  });

  it('says so when the browser cannot record', async () => {
    const r = rig();
    FakeMediaRecorder.supported = () => false;
    await expect(r.recorder.start()).rejects.toThrow(/Use Chrome/);
    vi.stubGlobal('MediaRecorder', undefined);
    await expect(r.recorder.start()).rejects.toThrow(/Use Chrome/);
    expect(r.recorder.state().recording).toBe(false);
    // Nothing is left open from the failed attempts.
    expect(r.bars.views.every((view) => view.closed)).toBe(true);
  });

  it('falls back to WebM where MP4 cannot be recorded', async () => {
    const r = rig();
    FakeMediaRecorder.supported = (type) => type.startsWith('video/webm');
    await r.recorder.start(live);
    r.run(50);
    const result = await r.recorder.stop();
    expect(result!.filename).toMatch(/\.webm$/);
    expect(result!.mimeType).toBe('video/webm;codecs="vp9"');
    // WebM is saved as recorded: no attempt to rewrite it as MP4.
    expect(console.warn).not.toHaveBeenCalled();
  });

  it('keeps the size of the file when the picture changes size', async () => {
    const r = rig();
    await r.recorder.start(live);
    r.run(50);
    paints = [];
    // A 4:3 camera takes over.
    r.world.picture = makeCanvas(640, 480, 'picture');
    r.world.size = { width: 640, height: 480 };
    r.run(50);
    expect([captured[0].width, captured[0].height]).toEqual([1280, 720]);
    const output = r.output();
    expect(output[0]).toMatchObject({ op: 'fill', args: [0, 0, 1280, 720] });
    expect(output[1]).toMatchObject({ op: 'draw', args: [160, 0, 960, 720] });
    expect(roleOf(output[1].source)).toBe('picture');
    // The bars go exactly over the picture.
    expect(roleOf(output[2].source)).toBe('bars');
    expect(output[2].args).toEqual([160, 0, 960, 720]);
  });

  it('rounds an odd picture size down to even', async () => {
    const r = rig();
    r.world.picture = makeCanvas(853, 481, 'picture');
    r.world.size = { width: 853, height: 481 };
    await r.recorder.start(live);
    expect([captured[0].width, captured[0].height]).toEqual([852, 480]);
  });

  it('saves what there is when the encoder fails', async () => {
    const r = rig();
    await r.recorder.start(live);
    r.run(50);
    r.media().emit('before-the-failure-');
    r.media().fail();
    await vi.waitFor(() => expect(r.recorder.state().last).toBeDefined());
    const state = r.recorder.state();
    expect(state.recording).toBe(false);
    expect(state.error).toMatch(/encoder failed/);
    expect(await state.last!.blob.text()).toBe('before-the-failure-recorded-bytes');
    expect(r.downloads).toHaveLength(1);
    expect(await r.recorder.stop()).toBeNull();
  });

  it('copes with the recorder stopping of its own accord', async () => {
    const r = rig();
    await r.recorder.start(live);
    r.run(50);
    r.media().emit('some-');
    r.media().stop();
    await vi.waitFor(() => expect(r.recorder.state().last).toBeDefined());
    expect(r.recorder.state().error).toMatch(/stopped early/);
    expect(r.recorder.state().recording).toBe(false);
  });

  it('says so when nothing was recorded', async () => {
    const r = rig();
    await r.recorder.start(live);
    // No frame was ever painted, so the MediaRecorder never started.
    const result = await r.recorder.stop();
    expect(result).toBeNull();
    expect(r.recorder.state().error).toMatch(/Nothing was recorded/);
    expect(r.downloads).toHaveLength(0);

    await r.recorder.start(live);
    r.run(50);
    r.media().finalChunk = null;
    expect(await r.recorder.stop()).toBeNull();
    expect(r.recorder.state().error).toMatch(/Nothing was recorded/);
  });

  it('destroy abandons a recording without saving it', async () => {
    const r = rig();
    await r.recorder.start(live);
    r.run(50);
    const first = await r.recorder.stop();
    await r.recorder.start(live);
    r.run(50);
    const stopping = r.recorder.stop();
    r.recorder.destroy();
    expect(await stopping).toBeNull();
    expect(r.downloads).toHaveLength(1);
    expect(revoked).toContain(first!.url);
    expect(r.recorder.state()).toEqual({ recording: false, elapsedMs: 0 });
    await expect(r.recorder.start()).rejects.toThrow(/destroyed/);
    r.recorder.frame(performance.now());
    r.recorder.destroy();
  });
});

describe('recording with the bars in time', () => {
  it('shows each picture half a second late, with the bars of its own moment', async () => {
    const r = rig();
    await r.recorder.start();
    expect(r.bars.views).toHaveLength(1);
    expect(r.bars.views[0].reachMs).toBeGreaterThan(500);
    const t0 = r.nowMs;

    // For the first half second pictures are only remembered.
    r.run(480);
    expect(r.output()).toHaveLength(0);
    expect(r.media().state).toBe('inactive');
    expect(r.bars.views[0].drawn).toHaveLength(0);
    const remembered = paints.filter((p) => roleOf(p.source) === 'picture');
    expect(remembered.length).toBeGreaterThanOrEqual(14);
    expect(new Set(remembered.map((p) => p.target)).size).toBe(remembered.length);

    r.run(60);
    expect(r.media().state).toBe('recording');
    const output = r.output();
    // A remembered picture, then the past view's bars.
    expect(output[0].op).toBe('draw');
    expect(output[0].source).toBe(remembered[0].target);
    expect(roleOf(output[1].source)).toBe('past-view');
    // The first picture in the file is the one from when record was pressed.
    expect(r.bars.views[0].drawn[0]).toBeCloseTo(t0, 6);

    r.run(1000);
    const drawn = r.bars.views[0].drawn;
    // Each frame's bars are drawn for the moment its picture was taken:
    // half a second (to within half a frame) before it goes into the file.
    const shown = r.output().filter((p) => roleOf(p.source) === 'past-view').length;
    expect(shown).toBe(drawn.length);
    expect(drawn.length).toBeGreaterThanOrEqual(31);
    for (let i = 1; i < drawn.length; i++) {
      expect(drawn[i] - drawn[i - 1]).toBeCloseTo(1000 / 30, 3);
    }
    // The live bars canvas is never used.
    expect(paints.some((p) => roleOf(p.source) === 'bars')).toBe(false);
  });

  it('carries on after stop until the pictures up to that moment are in', async () => {
    const r = rig();
    await r.recorder.start();
    r.run(1000);
    const stopping = r.recorder.stop();
    expect(r.recorder.state()).toMatchObject({ recording: false, busy: 'saving' });
    expect(r.media().state).toBe('recording');
    const taken = paints.filter((p) => roleOf(p.source) === 'picture').length;
    const before = r.bars.views[0].drawn.length;

    r.run(400);
    expect(r.media().state).toBe('recording');
    r.run(200);
    expect(r.media().state).toBe('inactive');
    const result = await stopping;
    expect(result).not.toBeNull();
    // No new pictures were taken after stop; every one taken was shown.
    expect(paints.filter((p) => roleOf(p.source) === 'picture')).toHaveLength(taken);
    expect(r.bars.views[0].drawn.length).toBe(taken);
    expect(r.bars.views[0].drawn.length - before).toBeGreaterThanOrEqual(14);
    expect(r.bars.views[0].closed).toBe(true);
    expect(r.recorder.state().busy).toBeUndefined();
  });

  it('finishes on a timer when frames stop coming', async () => {
    const r = rig();
    await r.recorder.start();
    r.run(800);
    const started = performance.now();
    const result = await r.recorder.stop(); // no frames fed
    expect(result).not.toBeNull();
    expect(performance.now() - started).toBeGreaterThanOrEqual(700);
    expect(performance.now() - started).toBeLessThan(2000);
  });

  it('follows the scene being mounted again', async () => {
    const r = rig();
    await r.recorder.start();
    r.run(700);
    const replacement = fakeBars();
    r.world.bars = replacement.renderer;
    r.run(100);
    expect(r.bars.views[0].closed).toBe(true);
    expect(replacement.views).toHaveLength(1);
    expect(replacement.views[0].drawn.length).toBeGreaterThan(0);
    // With no renderer at all the picture still records.
    r.world.bars = null;
    paints = [];
    r.run(100);
    expect(replacement.views[0].closed).toBe(true);
    expect(r.output().length).toBeGreaterThan(0);
    expect(r.output().every((p) => roleOf(p.source) !== 'past-view')).toBe(true);
  });

  it('records the bars as they appear live when it cannot get a second view', async () => {
    const r = rig();
    r.bars.refuse = true;
    await r.recorder.start();
    r.run(100);
    expect(r.media().state).toBe('recording');
    expect(r.output().some((p) => roleOf(p.source) === 'bars')).toBe(true);
    expect(console.warn).toHaveBeenCalled();
  });

  it('is not used without the bars, or when turned off', async () => {
    for (const options of [{ includeBars: false }, { syncBars: false }]) {
      const r = rig();
      await r.recorder.start(options);
      r.run(50);
      expect(r.bars.views).toHaveLength(0);
      expect(r.media().state).toBe('recording');
      r.recorder.destroy();
    }
  });
});

describe('sound', () => {
  const mic = (): FakeTrack => new FakeTrack('audio', { sampleRate: 44100, channelCount: 1 });

  it('goes through a context at the microphone rate, from a clone of the track', async () => {
    const r = rig();
    const track = mic();
    r.world.track = track;
    await r.recorder.start({ syncBars: false });
    expect(FakeAudioContext.made).toHaveLength(1);
    const context = FakeAudioContext.made[0];
    expect(context.sampleRate).toBe(44100);
    expect(track.clones).toHaveLength(1);
    expect(context.sources[0].stream.getTracks()).toEqual([track.clones[0]]);
    // To the output through nothing but its fade-in: no delay asked for.
    expect(context.delays).toHaveLength(0);
    expect(context.sources[0].connections).toEqual([context.gains[0]]);
    expect(context.gains[0].connections).toEqual([context.destinations[0]]);
    // Silent while the source settles, then up to full and left there.
    const [first, hold, ramp] = context.gains[0].schedule;
    expect(first.slice(0, 2)).toEqual(['set', 0]);
    expect(hold.slice(0, 2)).toEqual(['set', 0]);
    expect(ramp.slice(0, 2)).toEqual(['ramp', 1]);
    expect(ramp[2] - first[2]).toBeGreaterThan(0.1);
    expect(ramp[2] - first[2]).toBeLessThan(0.25);
    expect(context.destinations[0].channelCount).toBe(1);

    const media = r.media();
    expect(media.options.mimeType).toBe('video/mp4;codecs="avc1.640028,mp4a.40.2"');
    expect(media.stream.getAudioTracks()).toEqual(context.destinations[0].stream.getTracks());
    expect(media.options.audioBitsPerSecond).toBe(128_000);

    // Silence is always fed to the output, so the sound never has a hole in it.
    expect(context.constants).toHaveLength(1);
    expect(context.constants[0]).toMatchObject({ started: true, offset: { value: 0 } });
    expect(context.constants[0].connections).toEqual([context.destinations[0]]);

    r.run(50);
    await r.recorder.stop();
    expect(context.constants[0].stopped).toBe(true);
    // Its own clone is stopped; the page's track is left alone.
    expect(track.clones[0].readyState).toBe('ended');
    expect(track.readyState).toBe('live');
    expect(context.state).toBe('running');
  });

  it('is delayed by as much as the picture when the bars are in time', async () => {
    const r = rig();
    r.world.track = new FakeTrack('audio', { sampleRate: 48000, channelCount: 2 });
    await r.recorder.start();
    const context = FakeAudioContext.made[0];
    expect(context.delays).toHaveLength(1);
    expect(context.delays[0].delayTime.value).toBeCloseTo(0.5, 9);
    expect(context.delays[0].maxDelay).toBeGreaterThan(0.5);
    expect(context.sources[0].connections).toEqual([context.gains[0]]);
    expect(context.gains[0].connections).toEqual([context.delays[0]]);
    expect(context.delays[0].connections).toEqual([context.destinations[0]]);
    expect(context.destinations[0].channelCount).toBe(2);
    expect(r.media().options.audioBitsPerSecond).toBe(192_000);
  });

  it('reuses one context for every recording and closes it on destroy', async () => {
    const r = rig();
    r.world.track = mic();
    await r.recorder.start({ syncBars: false });
    r.run(50);
    await r.recorder.stop();
    await r.recorder.start({ syncBars: false });
    expect(FakeAudioContext.made).toHaveLength(1);
    r.recorder.destroy();
    expect(FakeAudioContext.made[0].state).toBe('closed');
  });

  it('gets the context running ahead of time once there is a microphone', () => {
    const r = rig();
    r.run(1000);
    expect(FakeAudioContext.made).toHaveLength(0);
    r.world.track = mic();
    r.run(1000);
    expect(FakeAudioContext.made).toHaveLength(1);
    expect(r.world.track.clones).toHaveLength(0);
  });

  it('does not start if the sound never flows', async () => {
    const r = rig();
    r.world.track = mic();
    FakeAudioContext.flows = false;
    await expect(r.recorder.start()).rejects.toThrow(/sound could not be started/);
    expect(r.recorder.state().recording).toBe(false);
    expect(FakeMediaRecorder.made).toHaveLength(0);
    expect(r.bars.views.every((view) => view.closed)).toBe(true);
  }, 10_000);

  it('follows a change of microphone mid-recording', async () => {
    const r = rig();
    const first = mic();
    r.world.track = first;
    await r.recorder.start({ syncBars: false });
    r.run(300);
    const second = mic();
    first.stop(); // as the page does when another microphone is chosen
    r.world.track = second;
    r.run(300);
    const context = FakeAudioContext.made[0];
    expect(first.clones[0].readyState).toBe('ended');
    expect(second.clones).toHaveLength(1);
    expect(context.sources).toHaveLength(2);
    expect(context.sources[0].connections).toEqual([]);
    expect(context.gains[0].connections).toEqual([]);
    expect(context.sources[1].connections).toEqual([context.gains[1]]);
    expect(context.gains[1].connections).toEqual([context.destinations[0]]);
    // Same MediaRecorder, same output track: the file carries on.
    expect(FakeMediaRecorder.made).toHaveLength(1);
    expect(r.recorder.state().error).toBeUndefined();
    expect(r.recorder.state().recording).toBe(true);
  });

  it('carries on without sound, and says so, when the microphone is lost', async () => {
    const r = rig();
    const track = mic();
    r.world.track = track;
    await r.recorder.start({ syncBars: false });
    r.run(300);
    track.stop();
    r.run(300);
    expect(r.recorder.state().recording).toBe(true);
    expect(r.recorder.state().error).toMatch(/microphone stopped/);
    expect(track.clones[0].readyState).toBe('ended');
    expect(r.media().state).toBe('recording');

    // It comes back: the message goes.
    const back = mic();
    r.world.track = back;
    r.run(300);
    expect(r.recorder.state().error).toBeUndefined();
    expect(back.clones).toHaveLength(1);

    r.world.track = null;
    r.run(300);
    expect(r.recorder.state().error).toMatch(/microphone stopped/);
    const result = await r.recorder.stop();
    expect(result).not.toBeNull();
    // The message stays with the finished recording.
    expect(r.recorder.state().error).toMatch(/microphone stopped/);
  });

  it('records video only when there is no sound to record', async () => {
    const r = rig();
    const ended = mic();
    ended.stop();
    r.world.track = ended;
    await r.recorder.start({ syncBars: false });
    expect(FakeAudioContext.made).toHaveLength(0);
    expect(r.media().stream.getAudioTracks()).toHaveLength(0);
    expect(r.media().options.mimeType).toBe('video/mp4;codecs="avc1.640028"');
  });
});

// --------------------------------------------------------------- controls

describe('record controls', () => {
  function mounted(): { r: Rig; container: HTMLElement; q: <T extends HTMLElement>(s: string) => T } {
    const r = rig();
    const container = document.createElement('div');
    container.id = 'record';
    document.body.append(container);
    mountRecordControls(container, r.recorder);
    const q = <T extends HTMLElement>(selector: string): T => {
      const el = container.querySelector<T>(selector);
      if (!el) throw new Error(`no ${selector}`);
      return el;
    };
    return { r, container, q };
  }

  const press = (key: string, init: KeyboardEventInit = {}, target: EventTarget = window): KeyboardEvent => {
    const event = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
    target.dispatchEvent(event);
    return event;
  };

  const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 60));

  it('shows a record button, both choices ticked, and no time yet', () => {
    const { q, container } = mounted();
    expect(q('button').textContent).toBe('Record');
    expect(q('button').getAttribute('aria-pressed')).toBe('false');
    expect(q<HTMLInputElement>('[data-option=bars]').checked).toBe(true);
    expect(q<HTMLInputElement>('[data-option=sync]').checked).toBe(true);
    expect(q('.pmidi-record-time').textContent).toBe('0:00');
    expect(container.querySelector('.pmidi-record-last')?.textContent).toBe('');
    expect(document.getElementById('pmidi-record-style')).not.toBeNull();
  });

  it('records and stops from the button, passing the choices on', async () => {
    const { r, q } = mounted();
    const start = vi.spyOn(r.recorder, 'start');
    q<HTMLInputElement>('[data-option=sync]').click();
    q('button').click();
    expect(start).toHaveBeenCalledWith({ includeBars: true, syncBars: false });
    await settle();
    expect(q('button').textContent).toBe('Stop');
    expect(q('button').getAttribute('aria-pressed')).toBe('true');
    // The choices cannot be changed mid-recording.
    expect(q<HTMLInputElement>('[data-option=bars]').disabled).toBe(true);
    expect(q<HTMLInputElement>('[data-option=sync]').disabled).toBe(true);

    r.run(50);
    q('button').click();
    await vi.waitFor(() => expect(r.recorder.state().last).toBeDefined());
    expect(q('button').textContent).toBe('Record');
    expect(q<HTMLInputElement>('[data-option=bars]').disabled).toBe(false);
    const link = q<HTMLAnchorElement>('.pmidi-record-last a');
    expect(link.getAttribute('href')).toBe('blob:fake/1');
    expect(link.download).toBe(r.recorder.state().last!.filename);
    expect(link.textContent).toBe(link.download);
    expect(q('.pmidi-record-last').textContent).toMatch(/\(0:00, 0\.0 MB\)/);
  });

  it('without the bars there is nothing to put in time', async () => {
    const { r, q } = mounted();
    const start = vi.spyOn(r.recorder, 'start');
    const bars = q<HTMLInputElement>('[data-option=bars]');
    bars.click();
    expect(q<HTMLInputElement>('[data-option=sync]').disabled).toBe(true);
    q('button').click();
    expect(start).toHaveBeenCalledWith({ includeBars: false, syncBars: true });
    await settle();
    expect(r.bars.views).toHaveLength(0);
  });

  it('shows the time going by, in a fixed-width readout', async () => {
    const { r, q } = mounted();
    q('button').click();
    await settle();
    const real = r.recorder.state.bind(r.recorder);
    vi.spyOn(r.recorder, 'state').mockImplementation(() => ({ ...real(), elapsedMs: 83_400 }));
    await new Promise((resolve) => setTimeout(resolve, 250));
    expect(q('.pmidi-record-time').textContent).toBe('1:23');
    const css = document.getElementById('pmidi-record-style')?.textContent ?? '';
    expect(css).toMatch(/\.pmidi-record-time\s*{[^}]*tabular-nums[^}]*min-width/);
  });

  it('shows why a recording could not start', async () => {
    const { r, q } = mounted();
    r.world.picture = null;
    q('button').click();
    await settle();
    expect(q('.pmidi-record-error').textContent).toMatch(/Start the camera/);
    expect(q('button').textContent).toBe('Record');
    expect(q<HTMLButtonElement>('button').disabled).toBe(false);
  });

  it('R starts and stops', async () => {
    const { r, q } = mounted();
    const event = press('r');
    expect(event.defaultPrevented).toBe(true);
    await settle();
    expect(r.recorder.state().recording).toBe(true);
    expect(q('button').textContent).toBe('Stop');
    r.run(700);
    press('R'); // caps lock
    r.run(700);
    await vi.waitFor(() => expect(r.recorder.state().last).toBeDefined(), { timeout: 3000 });
    expect(r.recorder.state().recording).toBe(false);
  });

  it('R is left alone with a modifier, when held down, or while typing', async () => {
    const { r } = mounted();
    for (const init of [{ metaKey: true }, { ctrlKey: true }, { altKey: true }, { shiftKey: true }, { repeat: true }]) {
      expect(press('r', init).defaultPrevented).toBe(false);
    }
    const text = document.createElement('input');
    const area = document.createElement('textarea');
    const select = document.createElement('select');
    document.body.append(text, area, select);
    for (const target of [text, area, select]) press('r', {}, target);
    press('t');
    await settle();
    expect(r.recorder.state().recording).toBe(false);
    expect(r.recorder.state().busy).toBeUndefined();
    expect(FakeMediaRecorder.made).toHaveLength(0);

    // A ticked box is not typing.
    const box = document.createElement('input');
    box.type = 'checkbox';
    document.body.append(box);
    press('r', {}, box);
    await settle();
    expect(r.recorder.state().recording).toBe(true);
  });

  it('R does not start a recording while the controls are hidden, but can stop one', async () => {
    const { r, container } = mounted();
    container.style.display = 'none'; // as outside the play phase
    press('r');
    await settle();
    expect(r.recorder.state().recording).toBe(false);

    container.style.display = '';
    press('r');
    await settle();
    expect(r.recorder.state().recording).toBe(true);
    r.run(700);
    container.style.display = 'none';
    press('r');
    r.run(700);
    await vi.waitFor(() => expect(r.recorder.state().last).toBeDefined(), { timeout: 3000 });
  });

  it('follows a recording started some other way, and lets go on destroy', async () => {
    const r = rig();
    const container = document.createElement('div');
    document.body.append(container);
    const controls = mountRecordControls(container, r.recorder);
    await r.recorder.start({ syncBars: false });
    expect(container.querySelector('button')?.textContent).toBe('Stop');
    controls.destroy();
    expect(container.children).toHaveLength(0);
    press('r');
    await settle();
    expect(r.recorder.state().recording).toBe(true);
  });
});
