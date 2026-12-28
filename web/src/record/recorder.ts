/**
 * Records the picture (with or without the bars, never the key wireframe,
 * the readout or the controls) and the sound to a video file.
 *
 * The exported names and signatures are the contract with main.ts.
 *
 * How it fits together:
 *
 *   picture + bars -> 2D canvas -> captureStream ─┐
 *                                                 ├─> MediaRecorder -> MP4
 *   audio track -> Web Audio (delay) -> stream ───┘
 *
 * Every `frame` that falls due, the picture and then the bars are painted
 * on a canvas of the picture's size that is not in the page; only what is
 * painted there can reach the file.
 *
 * The sound goes through an AudioContext rather than straight to the
 * recorder, for three reasons: the recorder needs one unbroken stream of
 * sound for its timing to be right (it counts sound from the first sample it
 * is given, so a late start would put the sound ahead of the picture);
 * the microphone can then be changed or lost mid-recording without ending
 * the file; and it can be delayed. The context runs at the microphone's own
 * sample rate and nothing in it alters the sound, apart from a fade in over
 * the first sixth of a second after a microphone is connected.
 *
 * Bars in time: live, a bar can only appear once its note has been detected,
 * a moment after the key was struck. With `syncBars` (the default when the
 * bars are included) the recording runs `syncDelayMs` behind: pictures wait
 * in a short queue, the sound in a delay line, and each picture gets the
 * bars as they should have been at its own moment, drawn with what has been
 * learned since (`BarRenderer.openPastView`). The file still begins at the
 * moment record was pressed and ends at the moment stop was; it is only
 * finished half a second later.
 *
 * Corrections: when the server has a second-pass detector (`refining`), it
 * retracts and adds notes a second or two after the fact. The recording then
 * runs `refineDelayMs` behind instead. The past view applies corrections
 * before the attack is drawn. Later changes cannot redraw encoded frames.
 *
 * The file: MP4 (H.264 + AAC) where the browser can, else WebM. Chrome
 * writes MP4 in fragments with no length or index, so the finished file is
 * passed through `finalizeMp4`, which gives it both.
 */

import { endingOpacity, type Framing } from '../framing';
import { config, overridesFromUrl } from '../config';
import type { BarPastView, BarRenderer } from '../render/bars';
import { CaptureCadence } from './cadence';
import { finalizeMp4 } from './mp4';

export type RecordPicture = HTMLVideoElement | HTMLCanvasElement;

export interface RecordingResult {
  blob: Blob;
  /** Object URL for `blob`; stays valid until the next recording starts. */
  url: string;
  filename: string;
  mimeType: string;
  durationMs: number;
}

export interface RecorderState {
  recording: boolean;
  /** Time since the recording began, in ms; 0 when not recording. */
  elapsedMs: number;
  /** Human-readable reason the last start or recording failed. */
  error?: string;
  /** The most recent finished recording. */
  last?: RecordingResult;
  /** Set while a recording is being got ready or being finished and saved. */
  busy?: 'starting' | 'saving';
}

export interface RecorderOptions {
  /** What is behind the bars right now: the camera video, or the demo keyboard. */
  picture(): RecordPicture | null;
  /** A shared, calibrated crop for the picture and overlay. */
  framing?(): Framing | null;
  /** The canvas the bars are drawn on (WebGL, transparent, same size as the picture). */
  barsCanvas: HTMLCanvasElement;
  /** Size of the picture in video pixels. */
  size(): { width: number; height: number };
  /** The audio being listened to, or null when there is none (demo). */
  audioTrack(): MediaStreamTrack | null;
  /** The bar renderer, or null before the scene is mounted. */
  bars(): BarRenderer | null;
  /**
   * True when the note server has a second-pass detector that corrects notes
   * late; recordings then run `refineDelayMs` behind. Asked at each start.
   */
  refining?(): boolean;
  /** Frames per second of the recording. */
  fps?: number;
  /** Called on every change of `RecorderState` other than `elapsedMs` ticking. */
  onState?(state: RecorderState): void;
}

export interface RecordStartOptions {
  /** False records the picture and audio alone. Default true. */
  includeBars?: boolean;
  /**
   * Record a moment behind so that each bar starts exactly when its key is
   * struck instead of when the note was detected. Default true; has no
   * effect without the bars.
   */
  syncBars?: boolean;
}

export interface Recorder {
  /** Begin recording. `includeBars` false records the picture and audio alone. */
  start(options?: RecordStartOptions): Promise<void>;
  /** Finish and return the file; null when nothing was being recorded. */
  stop(): Promise<RecordingResult | null>;
  /** Call once per animation frame, straight after `BarRenderer.frame(nowMs)`. */
  frame(nowMs: number): void;
  state(): RecorderState;
  /** Be told of every change `onState` would be. Returns a function that ends it. */
  subscribe?(listener: (state: RecorderState) => void): () => void;
  destroy(): void;
}

/** All numbers, so each can be set from the URL as `?record.<name>=<value>`. */
export type RecordSettings = {
  /**
   * How far behind a recording with `syncBars` runs, ms. It has to cover the
   * time from a key being struck to its note reaching the page. 0 turns
   * `syncBars` off.
   */
  syncDelayMs: number;
  /**
   * How far behind a recording with `syncBars` runs when the note server has
   * a second-pass detector, ms (if more than `syncDelayMs`). It has to cover
   * the time from a key being struck to that detector's corrections reaching
   * the page, so that the file shows the corrected notes. 0 ignores the
   * second-pass detector.
   */
  refineDelayMs: number;
};

export const DEFAULT_RECORD_SETTINGS: RecordSettings = {
  syncDelayMs: 500,
  refineDelayMs: 2500,
};

/** Longest a recording may run behind, ms. */
export const MAX_RECORD_DELAY_MS = 5000;

/**
 * How far behind a recording with synced bars runs, ms: `syncDelayMs`, or
 * `refineDelayMs` when the server corrects notes late and that is longer.
 * 0 (`syncDelayMs` 0) records as live.
 */
export function recordDelayMs(settings: RecordSettings, refining: boolean): number {
  const sync = Number.isFinite(settings.syncDelayMs) ? Math.max(0, settings.syncDelayMs) : 0;
  if (sync === 0) return 0;
  const refine = refining && Number.isFinite(settings.refineDelayMs) ? Math.max(0, settings.refineDelayMs) : 0;
  return Math.min(Math.max(sync, refine), MAX_RECORD_DELAY_MS);
}

const DEFAULT_FPS = 30;
/** How often the recorder hands over what it has, ms. */
const TIMESLICE_MS = 1000;
const KEYFRAME_INTERVAL_MS = 2000;
/** How long to wait for the sound to start flowing before giving up, ms. */
const AUDIO_START_TIMEOUT_MS = 3000;
/** How often the microphone is checked for having been changed or lost, ms. */
const AUDIO_CHECK_MS = 250;

const MESSAGES = {
  unsupported: 'This browser cannot record video. Use Chrome.',
  noPicture: 'There is no picture to record yet. Start the camera first.',
  noSound:
    'The sound could not be started, so nothing was recorded. ' +
    'Click the page and press record again.',
  micLost:
    'The microphone stopped, so the recording carries on without sound. ' +
    'Check that the iPhone is still connected, or choose another microphone.',
  encoder:
    'The recording stopped early because the video encoder failed. ' +
    'What was recorded up to then has been saved.',
  empty: 'Nothing was recorded. Press record again; if it keeps happening, reload the page.',
} as const;

// ------------------------------------------------------------ small helpers

/** `pmidi-2026-12-12-203015.mp4`, in local time. */
export function recordingFilename(when: Date, extension: string): string {
  const two = (n: number): string => String(n).padStart(2, '0');
  const date = `${when.getFullYear()}-${two(when.getMonth() + 1)}-${two(when.getDate())}`;
  const time = `${two(when.getHours())}${two(when.getMinutes())}${two(when.getSeconds())}`;
  return `pmidi-${date}-${time}.${extension}`;
}

/** The best container and codecs this browser can record, or null if none. */
export function chooseMimeType(
  withAudio: boolean,
  isSupported: (type: string) => boolean,
): { mimeType: string; extension: 'mp4' | 'webm' } | null {
  const candidates: [string, 'mp4' | 'webm'][] = withAudio
    ? [
        ['video/mp4;codecs="avc1.640028,mp4a.40.2"', 'mp4'],
        ['video/mp4;codecs="avc1.42E028,mp4a.40.2"', 'mp4'],
        ['video/webm;codecs="vp9,opus"', 'webm'],
        ['video/webm;codecs="vp8,opus"', 'webm'],
        ['video/webm', 'webm'],
      ]
    : [
        ['video/mp4;codecs="avc1.640028"', 'mp4'],
        ['video/mp4;codecs="avc1.42E028"', 'mp4'],
        ['video/webm;codecs="vp9"', 'webm'],
        ['video/webm;codecs="vp8"', 'webm'],
        ['video/webm', 'webm'],
      ];
  for (const [mimeType, extension] of candidates) {
    if (isSupported(mimeType)) return { mimeType, extension };
  }
  return null;
}

/**
 * Video bit rate: 8 Mbit/s for 1920x1080 at 30 frames a second, a little
 * more generous per pixel for smaller pictures, between 2 and 24 Mbit/s.
 */
export function videoBitsPerSecond(width: number, height: number, fps: number): number {
  const pixels = (width * height) / (1920 * 1080);
  const rate = 8_000_000 * Math.pow(pixels, 0.75) * Math.sqrt(fps / 30);
  return Math.round(Math.min(24_000_000, Math.max(2_000_000, rate)));
}

/** Where a picture of one size sits, whole and centred, inside another. */
export function fitInside(
  width: number,
  height: number,
  boxWidth: number,
  boxHeight: number,
): { x: number; y: number; width: number; height: number } {
  if (!(width > 0) || !(height > 0)) return { x: 0, y: 0, width: boxWidth, height: boxHeight };
  const scale = Math.min(boxWidth / width, boxHeight / height);
  const w = Math.round(width * scale);
  const h = Math.round(height * scale);
  return {
    x: Math.round((boxWidth - w) / 2),
    y: Math.round((boxHeight - h) / 2),
    width: w,
    height: h,
  };
}

function pictureSize(picture: RecordPicture): { width: number; height: number } {
  return 'videoWidth' in picture
    ? { width: picture.videoWidth, height: picture.videoHeight }
    : { width: picture.width, height: picture.height };
}

function pictureReady(picture: RecordPicture): boolean {
  const { width, height } = pictureSize(picture);
  if (!(width > 0) || !(height > 0)) return false;
  // HAVE_CURRENT_DATA: there is a frame to draw.
  return !('readyState' in picture) || picture.readyState >= 2;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Wait until an AudioContext is really producing sound. A new context says
 * it is running at once, but its clock stands still for a few hundred ms
 * while the audio device opens, and nothing flows until it moves.
 */
async function audioFlowing(context: AudioContext, timeoutMs: number): Promise<boolean> {
  const deadline = performance.now() + timeoutMs;
  void context.resume().catch(() => {});
  let last = context.currentTime;
  let advances = 0;
  while (performance.now() < deadline) {
    await delay(15);
    const now = context.currentTime;
    if (context.state === 'running' && now > last) {
      if (++advances >= 2) return true;
    }
    last = now;
  }
  return false;
}

// -------------------------------------------------------------------- sound

/** The recorder's own end of the sound: stays the same track whatever is plugged in. */
interface Sound {
  /** What the source is connected to: the delay line, or the output itself. */
  input: AudioNode;
  delay: DelayNode | null;
  output: MediaStreamAudioDestinationNode;
  /** Silence, always connected; see `openSound`. */
  silence: ConstantSourceNode;
  /** The track `clone` was cloned from, to notice it being replaced or stopped. */
  original: MediaStreamTrack | null;
  clone: MediaStreamTrack | null;
  source: MediaStreamAudioSourceNode | null;
  /** Lets a newly connected source in quietly; see `plugIn`. */
  fade: GainNode | null;
  lastCheckMs: number;
}

/**
 * A source that has just been connected clicks a few times in its first
 * tenth of a second, while the browser settles how much of it to buffer. It
 * is kept silent for that long and then faded in.
 */
const SOURCE_SETTLE_S = 0.1;
const SOURCE_FADE_S = 0.06;

function unplug(sound: Sound): void {
  sound.source?.disconnect();
  sound.fade?.disconnect();
  sound.clone?.stop();
  sound.source = null;
  sound.fade = null;
  sound.clone = null;
  sound.original = null;
}

function plugIn(context: AudioContext, sound: Sound, track: MediaStreamTrack): void {
  unplug(sound);
  // A clone, so that stopping it here never silences the page's own listening.
  const clone = track.clone();
  const source = context.createMediaStreamSource(new MediaStream([clone]));
  const fade = context.createGain();
  const now = context.currentTime;
  fade.gain.setValueAtTime(0, now);
  fade.gain.setValueAtTime(0, now + SOURCE_SETTLE_S);
  fade.gain.linearRampToValueAtTime(1, now + SOURCE_SETTLE_S + SOURCE_FADE_S);
  source.connect(fade);
  fade.connect(sound.input);
  sound.original = track;
  sound.clone = clone;
  sound.source = source;
  sound.fade = fade;
}

function closeSound(sound: Sound): void {
  unplug(sound);
  try {
    sound.silence.stop();
  } catch {
    // Never started.
  }
  sound.silence.disconnect();
  sound.delay?.disconnect();
  sound.output.disconnect();
  sound.output.stream.getTracks().forEach((track) => track.stop());
}

// ------------------------------------------------------------------ session

/** A remembered picture, waiting for its moment in a delayed recording. */
interface Held {
  canvas: HTMLCanvasElement;
  context: CanvasRenderingContext2D;
  timeMs: number;
}

/** One recording, from record being pressed to the file being ready. */
interface Session {
  framing: Framing | null;
  includeBars: boolean;
  /** How far behind the recording runs, ms; 0 records things as they happen. */
  delayMs: number;
  width: number;
  height: number;
  canvas: HTMLCanvasElement;
  context: CanvasRenderingContext2D;
  media: MediaRecorder;
  capture: CanvasCaptureMediaStreamTrack;
  mediaStarted: boolean;
  chunks: Blob[];
  mimeType: string;
  extension: 'mp4' | 'webm';
  startedAt: Date;
  /** `performance.now()` when record was pressed, and when stop was. */
  startedMs: number;
  stopMs: number | null;
  cadence: CaptureCadence;
  sound: Sound | null;
  /** Pictures waiting to be shown, oldest first, and spare canvases. */
  held: Held[];
  spare: Held[];
  view: BarPastView | null;
  viewOf: BarRenderer | null;
  /** Ends the recording once the last picture is in; set by `stop`. */
  finish: (() => void) | null;
  finishing: boolean;
  /** False once the session has been thrown away (`destroy`). */
  alive: boolean;
  done: Promise<RecordingResult | null>;
  settle: (result: RecordingResult | null) => void;
}

function make2d(doc: Document, width: number, height: number): Held | null {
  const canvas = doc.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d', { alpha: false });
  return context ? { canvas, context, timeMs: 0 } : null;
}

export function createRecorder(options: RecorderOptions): Recorder {
  const settings = overridesFromUrl('record.', DEFAULT_RECORD_SETTINGS);
  const fps = options.fps && options.fps > 0 ? Math.min(options.fps, 120) : DEFAULT_FPS;
  const frameMs = 1000 / fps;
  const doc = options.barsCanvas.ownerDocument;

  let session: Session | null = null;
  let starting: Promise<void> | null = null;
  let error: string | undefined;
  let last: RecordingResult | undefined;
  let busy: RecorderState['busy'];
  let audioContext: AudioContext | null = null;
  let lastWarmCheckMs = -Infinity;
  let destroyed = false;
  const listeners = new Set<(state: RecorderState) => void>();

  function state(): RecorderState {
    const recording = session !== null && session.stopMs === null && session.alive;
    const out: RecorderState = {
      recording,
      elapsedMs: recording && session ? Math.max(0, performance.now() - session.startedMs) : 0,
    };
    if (error !== undefined) out.error = error;
    if (last) out.last = last;
    if (busy) out.busy = busy;
    return out;
  }

  function changed(): void {
    const now = state();
    options.onState?.(now);
    for (const listener of [...listeners]) listener(now);
  }

  // ------------------------------------------------------------- sound

  function contextFor(track: MediaStreamTrack): AudioContext {
    if (audioContext && audioContext.state !== 'closed') return audioContext;
    // At the microphone's own rate, so the sound is not resampled.
    const sampleRate = track.getSettings?.().sampleRate;
    try {
      audioContext = sampleRate ? new AudioContext({ sampleRate }) : new AudioContext();
    } catch {
      audioContext = new AudioContext();
    }
    return audioContext;
  }

  /**
   * Have the AudioContext running before record is pressed, so that the
   * first recording starts at once instead of after the audio device has
   * opened. Only once there is something to listen to and the page has been
   * clicked (a context made before that would not be allowed to run).
   */
  function warmUp(nowMs: number): void {
    if (audioContext || nowMs - lastWarmCheckMs < 500) return;
    lastWarmCheckMs = nowMs;
    if (typeof AudioContext === 'undefined') return;
    if (navigator.userActivation && !navigator.userActivation.hasBeenActive) return;
    const track = options.audioTrack();
    if (!track || track.readyState !== 'live') return;
    try {
      void contextFor(track).resume().catch(() => {});
    } catch {
      // start() will say so if it still cannot be made then.
    }
  }

  function openSound(context: AudioContext, track: MediaStreamTrack, delayMs: number): Sound {
    const output = context.createMediaStreamDestination();
    const channels = track.getSettings?.().channelCount === 1 ? 1 : 2;
    output.channelCount = channels;
    output.channelCountMode = 'explicit';
    let delayNode: DelayNode | null = null;
    if (delayMs > 0) {
      delayNode = context.createDelay(delayMs / 1000 + 0.5);
      delayNode.delayTime.value = delayMs / 1000;
      delayNode.connect(output);
    }
    // With nothing connected the output produces no samples at all, and the
    // file's sound would simply be shorter than its picture (and late from
    // then on if a microphone came back). A source of silence keeps it going.
    const silence = context.createConstantSource();
    silence.offset.value = 0;
    silence.connect(output);
    silence.start();
    const sound: Sound = {
      input: delayNode ?? output,
      delay: delayNode,
      output,
      silence,
      original: null,
      clone: null,
      source: null,
      fade: null,
      lastCheckMs: -Infinity,
    };
    plugIn(context, sound, track);
    return sound;
  }

  /** Follow the microphone being changed, and say so if it has gone. */
  function checkSound(current: Session, nowMs: number): void {
    const sound = current.sound;
    if (!sound || !audioContext || nowMs - sound.lastCheckMs < AUDIO_CHECK_MS) return;
    sound.lastCheckMs = nowMs;
    const track = options.audioTrack();
    const live = track && track.readyState === 'live' ? track : null;
    if (live === sound.original) return;
    if (live) {
      plugIn(audioContext, sound, live);
      if (error === MESSAGES.micLost) {
        error = undefined;
        changed();
      }
    } else if (sound.original) {
      unplug(sound);
      error = MESSAGES.micLost;
      changed();
    }
  }

  // ----------------------------------------------------------- painting

  /** Paint the picture onto `context`, whole and centred. False if there is none to paint. */
  function paintPicture(current: Session, context: CanvasRenderingContext2D, nowMs: number): boolean {
    const picture = options.picture();
    if (!picture || !pictureReady(picture)) return false;
    // Read and draw the very same decoded frame. currentTime advances even
    // while a camera is stalled. Do not hold camera buffers across ticks.
    let frame: VideoFrame | undefined;
    if ('videoWidth' in picture && typeof VideoFrame !== 'undefined') {
      try {
        frame = new VideoFrame(picture);
      } catch {
        // Older browsers may only support drawing the video element.
      }
    }
    try {
      if (!current.cadence.take(nowMs, frame?.timestamp)) return false;
      return paintSource(current, context, frame ?? picture, pictureSize(picture));
    } finally {
      frame?.close();
    }
  }

  // Crop in source coordinates. The WebGL canvas can be a different
  // resolution from the video, so both use the same source fractions.
  function drawFramed(
    context: CanvasRenderingContext2D, source: CanvasImageSource,
    width: number, height: number, box: ReturnType<typeof fitInside>, crop: Framing | null,
  ): void {
    if (!crop) {
      context.drawImage(source, box.x, box.y, box.width, box.height);
      return;
    }
    context.drawImage(source, crop.x * width, crop.y * height, crop.span * width, crop.span * height,
      box.x, box.y, box.width, box.height);
  }

  function paintSource(
    current: Session,
    context: CanvasRenderingContext2D,
    picture: CanvasImageSource,
    { width, height }: { width: number; height: number },
  ): boolean {
    const box = fitInside(width, height, current.width, current.height);
    if (box.width !== current.width || box.height !== current.height) {
      // The camera changed shape mid-recording: keep the file's size and
      // put black around the new picture.
      context.fillStyle = '#000';
      context.fillRect(0, 0, current.width, current.height);
    }
    try {
      drawFramed(context, picture, width, height, box, current.framing);
    } catch {
      return false; // a video with nothing decoded yet
    }
    return true;
  }

  /** Paint a bars canvas over the picture already on the recording's canvas. */
  function paintBars(current: Session, bars: HTMLCanvasElement): void {
    if (!(bars.width > 0) || !(bars.height > 0)) return;
    // The bars cover the picture exactly, whatever size they were drawn at.
    const size = options.size();
    const box = fitInside(size.width, size.height, current.width, current.height);
    try {
      drawFramed(current.context, bars, bars.width, bars.height, box, current.framing);
    } catch {
      // A lost WebGL context has nothing to give; the picture still records.
    }
  }

  function pastView(current: Session): BarPastView | null {
    const renderer = options.bars();
    if (renderer === current.viewOf) return current.view;
    // The scene was mounted again (a new camera or picture size).
    current.view?.close();
    current.view = null;
    current.viewOf = renderer;
    if (renderer) {
      try {
        current.view = renderer.openPastView(current.delayMs + 4 * frameMs + 250);
      } catch (cause) {
        console.warn('pmidi: recording without bars from here on:', cause);
      }
    }
    return current.view;
  }

  /** Paint what happens now. */
  function composeLive(current: Session, nowMs: number): boolean {
    if (!paintPicture(current, current.context, nowMs)) return false;
    if (current.includeBars) paintBars(current, options.barsCanvas);
    return true;
  }

  /**
   * Remember the picture as it is now, and paint the one from `delayMs` ago
   * with the bars of that same moment. False until there is one that old.
   */
  function composeDelayed(current: Session, nowMs: number): boolean {
    // Once stop has been pressed there is nothing new to remember.
    if (current.stopMs === null) {
      // With every canvas in use (frames came faster than expected), the
      // oldest picture gives way.
      const slot = current.spare.pop() ?? current.held.shift();
      if (slot) {
        if (paintPicture(current, slot.context, nowMs)) {
          slot.timeMs = nowMs;
          current.held.push(slot);
        } else {
          current.spare.push(slot);
        }
      }
    }
    // Drain independently of capture, including ticks with no new camera
    // picture. A slightly late display tick must not drop a queued frame.
    // Only shed backlog when a real stall puts us behind by a full frame.
    const dueMs = nowMs - current.delayMs + 4;
    while (current.held.length > 1 && current.held[1].timeMs <= dueMs - frameMs) {
      current.spare.push(current.held.shift() as Held);
    }
    const shown = current.held[0];
    if (!shown || shown.timeMs > dueMs) return false;
    current.held.shift();
    current.spare.push(shown);
    current.context.drawImage(shown.canvas, 0, 0);
    const view = pastView(current);
    if (view) {
      view.draw(shown.timeMs);
      // The delay lets us finish fading the overlay before the last frame.
      if (current.stopMs !== null) {
        current.context.globalAlpha = endingOpacity(current.stopMs - shown.timeMs, current.delayMs);
      }
      paintBars(current, view.canvas);
      current.context.globalAlpha = 1;
    }
    return true;
  }

  // ---------------------------------------------------------- lifecycle

  function release(current: Session): void {
    current.alive = false;
    current.view?.close();
    current.view = null;
    if (current.sound) closeSound(current.sound);
    current.sound = null;
    current.capture.stop();
    current.canvas.width = 0;
    current.canvas.height = 0;
    for (const slot of [...current.held, ...current.spare]) {
      slot.canvas.width = 0;
      slot.canvas.height = 0;
    }
    current.held.length = 0;
    current.spare.length = 0;
  }

  /** Stop the MediaRecorder; its `stop` event does the rest. */
  function endMedia(current: Session): void {
    if (current.finishing) return;
    current.finishing = true;
    if (current.stopMs === null) current.stopMs = performance.now();
    if (current.mediaStarted && current.media.state !== 'inactive') {
      try {
        current.media.stop();
        return;
      } catch {
        // Fall through and finish with what has arrived.
      }
    }
    void finalize(current);
  }

  async function finalize(current: Session): Promise<void> {
    if (!current.alive) return;
    const durationMs = Math.max(0, (current.stopMs ?? performance.now()) - current.startedMs);
    const chunks = current.chunks;
    release(current);

    let result: RecordingResult | null = null;
    const size = chunks.reduce((sum, chunk) => sum + chunk.size, 0);
    if (size > 0) {
      let blob = new Blob(chunks, { type: current.mimeType });
      if (current.extension === 'mp4') {
        try {
          blob = await finalizeMp4(blob, { videoFps: fps });
        } catch (cause) {
          // Still a playable file, only without its index.
          console.warn('pmidi: saving the recording as the browser wrote it:', cause);
        }
      }
      if (!destroyed) {
        result = {
          blob,
          url: URL.createObjectURL(blob),
          filename: recordingFilename(current.startedAt, current.extension),
          mimeType: current.mimeType,
          durationMs,
        };
      }
    } else if (error === undefined) {
      error = MESSAGES.empty;
    }

    if (session === current) session = null;
    busy = undefined;
    if (result) {
      last = result;
      download(result);
    }
    changed();
    current.settle(result);
  }

  function download(result: RecordingResult): void {
    const link = doc.createElement('a');
    link.href = result.url;
    link.download = result.filename;
    link.style.display = 'none';
    doc.body.appendChild(link);
    link.click();
    link.remove();
  }

  async function begin(startOptions: RecordStartOptions): Promise<void> {
    error = undefined;
    if (typeof MediaRecorder === 'undefined') throw new Error(MESSAGES.unsupported);
    const picture = options.picture();
    if (!picture || !pictureReady(picture)) throw new Error(MESSAGES.noPicture);

    const stated = options.size();
    const natural = stated.width > 0 && stated.height > 0 ? stated : pictureSize(picture);
    // H.264 wants even dimensions.
    const width = Math.max(2, Math.floor(natural.width / 2) * 2);
    const height = Math.max(2, Math.floor(natural.height / 2) * 2);

    const includeBars = startOptions.includeBars !== false;
    const renderer = options.bars();
    let delayMs =
      includeBars && startOptions.syncBars !== false && renderer
        ? recordDelayMs(settings, options.refining?.() ?? false)
        : 0;
    let view: BarPastView | null = null;
    if (delayMs > 0 && renderer) {
      try {
        view = renderer.openPastView(delayMs + 4 * frameMs + 250);
      } catch (cause) {
        console.warn('pmidi: recording the bars as they appear live:', cause);
        delayMs = 0;
      }
    }

    const output = make2d(doc, width, height);
    const captureStream = output?.canvas.captureStream?.bind(output.canvas);
    if (!output || !captureStream) {
      view?.close();
      throw new Error(MESSAGES.unsupported);
    }

    let sound: Sound | null = null;
    let media: MediaRecorder;
    let capture: CanvasCaptureMediaStreamTrack | undefined;
    let chosen: ReturnType<typeof chooseMimeType>;
    const held: Held[] = [];
    const spare: Held[] = [];
    try {
      const track = options.audioTrack();
      const liveTrack = track && track.readyState === 'live' ? track : null;
      if (liveTrack) {
        const context = contextFor(liveTrack);
        const flowing = await audioFlowing(context, AUDIO_START_TIMEOUT_MS);
        if (!flowing) throw new Error(MESSAGES.noSound);
        // `barOffsetMs` is how much later the picture of a moment arrives
        // than its sound; holding the sound back by as much lines them up in
        // the file, as it does the bars on screen.
        const soundDelayMs = Math.max(0, Math.min(delayMs + config.barOffsetMs, delayMs + 2000));
        sound = openSound(context, liveTrack, soundDelayMs);
      }

      chosen = chooseMimeType(sound !== null, (type) => MediaRecorder.isTypeSupported(type));
      if (!chosen) throw new Error(MESSAGES.unsupported);

      if (delayMs > 0) {
        // Enough canvases for every picture taken during the delay.
        const count = Math.ceil(delayMs / frameMs) + 3;
        for (let i = 0; i < count; i++) {
          const slot = make2d(doc, width, height);
          if (!slot) throw new Error(MESSAGES.unsupported);
          spare.push(slot);
        }
      }

      // Request exactly one capture per finished composite, including at
      // startup. Automatic capture can emit a second copy a millisecond later.
      const manual = typeof CanvasCaptureMediaStreamTrack !== 'undefined' &&
        typeof CanvasCaptureMediaStreamTrack.prototype.requestFrame === 'function';
      capture = captureStream(manual ? 0 : undefined).getVideoTracks()[0] as CanvasCaptureMediaStreamTrack;
      const stream = new MediaStream([
        capture,
        ...(sound ? sound.output.stream.getAudioTracks() : []),
      ]);
      const recorderOptions: MediaRecorderOptions & { videoKeyFrameIntervalDuration?: number } = {
        mimeType: chosen.mimeType,
        videoBitsPerSecond: videoBitsPerSecond(width, height, fps),
        audioBitsPerSecond: sound && sound.output.channelCount === 1 ? 128_000 : 192_000,
        videoKeyFrameIntervalDuration: KEYFRAME_INTERVAL_MS,
      };
      try {
        media = new MediaRecorder(stream, recorderOptions);
      } catch {
        throw new Error(MESSAGES.unsupported);
      }
    } catch (cause) {
      view?.close();
      capture?.stop();
      if (sound) closeSound(sound);
      for (const slot of spare) slot.canvas.width = 0;
      output.canvas.width = 0;
      throw cause;
    }

    if (last) {
      URL.revokeObjectURL(last.url);
      last = undefined;
    }

    let settle: (result: RecordingResult | null) => void = () => {};
    const done = new Promise<RecordingResult | null>((resolve) => {
      settle = resolve;
    });
    const current: Session = {
      framing: options.framing?.() ?? null,
      includeBars,
      delayMs,
      width,
      height,
      canvas: output.canvas,
      context: output.context,
      media,
      capture,
      mediaStarted: false,
      chunks: [],
      mimeType: media.mimeType || chosen.mimeType,
      extension: chosen.extension,
      startedAt: new Date(),
      startedMs: performance.now(),
      stopMs: null,
      cadence: new CaptureCadence(frameMs),
      sound,
      held,
      spare,
      view,
      viewOf: renderer,
      finish: null,
      finishing: false,
      alive: true,
      done,
      settle,
    };

    media.addEventListener('dataavailable', (event) => {
      if (current.alive && event.data && event.data.size > 0) current.chunks.push(event.data);
    });
    media.addEventListener('error', () => {
      if (!current.alive) return;
      error = MESSAGES.encoder;
      busy = 'saving';
      changed();
      endMedia(current);
    });
    media.addEventListener('stop', () => {
      // Also reached when the recorder stops of its own accord.
      if (!current.finishing) {
        current.finishing = true;
        if (current.stopMs === null) current.stopMs = performance.now();
        if (error === undefined) error = MESSAGES.encoder;
        busy = 'saving';
        changed();
      }
      void finalize(current);
    });

    session = current;
  }

  function startMedia(current: Session): void {
    current.mediaStarted = true;
    try {
      current.media.start(TIMESLICE_MS);
      // What the browser settled on, with the codecs filled in.
      if (current.media.mimeType) current.mimeType = current.media.mimeType;
    } catch (cause) {
      console.warn('pmidi: MediaRecorder would not start:', cause);
      error = MESSAGES.encoder;
      busy = 'saving';
      changed();
      endMedia(current);
    }
  }

  return {
    start(startOptions = {}) {
      if (destroyed) return Promise.reject(new Error('the recorder has been destroyed'));
      // Already recording, or about to be: that is what was asked for.
      if (starting) return starting;
      if (session && session.stopMs === null) return Promise.resolve();
      // A recording that is still being saved finishes first.
      const previous = session?.done;
      const attempt = (async () => {
        if (previous) await previous;
        if (destroyed) throw new Error('the recorder has been destroyed');
        busy = 'starting';
        changed();
        await begin(startOptions);
      })().then(
        () => {
          starting = null;
          busy = undefined;
          changed();
        },
        (cause: unknown) => {
          starting = null;
          busy = undefined;
          error = cause instanceof Error ? cause.message : String(cause);
          changed();
          throw cause;
        },
      );
      starting = attempt;
      return attempt;
    },

    async stop() {
      if (starting) {
        try {
          await starting;
        } catch {
          return null;
        }
      }
      const current = session;
      if (!current) return null;
      if (current.stopMs === null) {
        current.stopMs = performance.now();
        busy = 'saving';
        changed();
        if (current.delayMs > 0) {
          // The pictures and sound up to this moment are still on their way
          // through the delay. `frame` ends the recording when the last one
          // is in; the timer is for when frames are not coming (a hidden tab).
          current.finish = () => endMedia(current);
          setTimeout(() => endMedia(current), current.delayMs + 300);
        } else {
          endMedia(current);
        }
      }
      return current.done;
    },

    frame(nowMs) {
      const current = session;
      if (!current) {
        if (!destroyed) warmUp(nowMs);
        return;
      }
      if (!current.alive || current.finishing) return;
      checkSound(current, nowMs);
      const painted = current.delayMs > 0 ? composeDelayed(current, nowMs) : composeLive(current, nowMs);
      // Started only once there is a picture on the canvas, so the file's
      // first frame and first sound belong to the same moment.
      if (painted) {
        if (!current.mediaStarted) startMedia(current);
        current.capture.requestFrame?.();
      }
      // One frame after the last picture went in, so that it is in the file.
      if (current.finish && !painted && current.held.length === 0) current.finish();
    },

    state,

    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },

    destroy() {
      if (destroyed) return;
      destroyed = true;
      const current = session;
      session = null;
      if (current) {
        const { media } = current;
        release(current);
        try {
          if (media.state !== 'inactive') media.stop();
        } catch {
          // Already stopped.
        }
        current.settle(null);
      }
      if (last) URL.revokeObjectURL(last.url);
      last = undefined;
      busy = undefined;
      void audioContext?.close().catch(() => {});
      audioContext = null;
      listeners.clear();
    },
  };
}

// ----------------------------------------------------------------- controls

const STYLE_ID = 'pmidi-record-style';
const STYLE = `
.pmidi-record { display: flex; flex-direction: column; gap: 6px; }
.pmidi-record-row { display: flex; align-items: center; gap: 10px; }
.pmidi-record-button { display: inline-flex; align-items: center; gap: 7px; min-width: 6.2em; }
.pmidi-record-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #ff4d4d;
  flex: none;
}
.pmidi-record-button[aria-pressed='true'] .pmidi-record-dot {
  border-radius: 2px;
  background: #fff;
}
.pmidi-record-time {
  font-variant-numeric: tabular-nums;
  font-feature-settings: 'tnum';
  min-width: 4ch;
  text-align: right;
  opacity: 0.45;
}
.pmidi-record[data-state='recording'] .pmidi-record-time { opacity: 1; color: #ff6b6b; }
.pmidi-record-note { font-size: 12px; opacity: 0.75; }
.pmidi-record-option {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  opacity: 0.85;
  cursor: pointer;
}
.pmidi-record-option input { margin: 0; accent-color: #fff; }
.pmidi-record-option:has(input:disabled) { opacity: 0.4; cursor: default; }
.pmidi-record-last, .pmidi-record-error { margin: 0; font-size: 12px; line-height: 1.35; }
.pmidi-record-last { opacity: 0.85; overflow-wrap: anywhere; }
.pmidi-record-last a { color: #fff; }
.pmidi-record-error { color: #ff8a80; }
.pmidi-record-last:empty, .pmidi-record-error:empty, .pmidi-record-note:empty { display: none; }
`;

function ensureStyle(doc: Document): void {
  if (doc.getElementById(STYLE_ID)) return;
  const style = doc.createElement('style');
  style.id = STYLE_ID;
  style.textContent = STYLE;
  doc.head.appendChild(style);
}

/** `0:07`, `12:40`, `1:02:03`. */
export function formatElapsed(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const seconds = String(total % 60).padStart(2, '0');
  const minutes = Math.floor(total / 60) % 60;
  const hours = Math.floor(total / 3600);
  return hours > 0
    ? `${hours}:${String(minutes).padStart(2, '0')}:${seconds}`
    : `${minutes}:${seconds}`;
}

function formatSize(bytes: number): string {
  const mb = bytes / 1_000_000;
  return mb >= 10 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
}

/** Kinds of <input> that take no typing. */
const NOT_TYPED_INTO = ['checkbox', 'radio', 'button', 'submit', 'reset', 'range', 'file', 'color'];

/** True when a key press is meant for the thing that has focus, not for a shortcut. */
function typingInto(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el || typeof el.tagName !== 'string') return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName.toLowerCase();
  if (tag === 'textarea' || tag === 'select') return true;
  if (tag !== 'input') return false;
  const type = (el as HTMLInputElement).type;
  return !NOT_TYPED_INTO.includes(type);
}

/**
 * Put the record button, the "include the bars" choice, the elapsed time
 * and a link to the last recording into `container`.
 */
export function mountRecordControls(
  container: HTMLElement,
  recorder: Recorder,
): { destroy(): void } {
  const doc = container.ownerDocument;
  const view = doc.defaultView;
  ensureStyle(doc);

  const root = doc.createElement('div');
  root.className = 'pmidi-record';

  const row = doc.createElement('div');
  row.className = 'pmidi-record-row';
  const button = doc.createElement('button');
  button.type = 'button';
  button.className = 'pmidi-record-button';
  button.title = 'Record or stop (R)';
  const dot = doc.createElement('span');
  dot.className = 'pmidi-record-dot';
  const buttonText = doc.createElement('span');
  button.append(dot, buttonText);
  const time = doc.createElement('span');
  time.className = 'pmidi-record-time';
  const note = doc.createElement('span');
  note.className = 'pmidi-record-note';
  row.append(button, time, note);

  function option(text: string, title: string, name: string): HTMLInputElement {
    const label = doc.createElement('label');
    label.className = 'pmidi-record-option';
    label.title = title;
    const input = doc.createElement('input');
    input.type = 'checkbox';
    input.checked = true;
    input.dataset.option = name;
    label.append(input, doc.createTextNode(text));
    root.appendChild(label);
    return input;
  }

  root.appendChild(row);
  const barsOption = option(
    'Include the bars',
    'Unticked, the recording is the picture and sound alone. The key outline is never recorded.',
    'bars',
  );
  const syncOption = option(
    'Start each bar on its note',
    'Buffer the recording to align bars with strikes and apply note corrections before they appear.',
    'sync',
  );
  const lastEl = doc.createElement('p');
  lastEl.className = 'pmidi-record-last';
  const errorEl = doc.createElement('p');
  errorEl.className = 'pmidi-record-error';
  errorEl.setAttribute('role', 'alert');
  root.append(lastEl, errorEl);

  let shownLast: RecordingResult | undefined;
  let timer: ReturnType<typeof setInterval> | null = null;

  function render(state: RecorderState): void {
    const mode = state.recording ? 'recording' : (state.busy ?? 'idle');
    root.dataset.state = mode;
    button.setAttribute('aria-pressed', String(state.recording));
    button.disabled = state.busy !== undefined && !state.recording;
    buttonText.textContent = state.recording ? 'Stop' : 'Record';
    time.textContent = formatElapsed(state.elapsedMs);
    note.textContent = mode === 'saving' ? 'Saving…' : mode === 'starting' ? 'Starting…' : '';
    const locked = mode !== 'idle';
    barsOption.disabled = locked;
    syncOption.disabled = locked || !barsOption.checked;
    errorEl.textContent = state.error ?? '';

    if (state.last !== shownLast) {
      shownLast = state.last;
      lastEl.replaceChildren();
      if (state.last) {
        const link = doc.createElement('a');
        link.href = state.last.url;
        link.download = state.last.filename;
        link.textContent = state.last.filename;
        link.title = 'Save the last recording again';
        const length = formatElapsed(state.last.durationMs);
        const facts = `${length}, ${formatSize(state.last.blob.size)}`;
        lastEl.append('Saved ', link, ` (${facts})`);
      }
    }

    if (state.recording && timer === null) {
      timer = setInterval(() => {
        time.textContent = formatElapsed(recorder.state().elapsedMs);
      }, 200);
    } else if (!state.recording && timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  }

  function toggle(): void {
    const state = recorder.state();
    if (state.recording) {
      void recorder.stop();
    } else if (!state.busy) {
      // The reason for a failure is shown from the recorder's state.
      void recorder
        .start({ includeBars: barsOption.checked, syncBars: syncOption.checked })
        .catch(() => {});
    }
    render(recorder.state());
  }

  button.addEventListener('click', toggle);
  barsOption.addEventListener('change', () => render(recorder.state()));

  function onKey(event: KeyboardEvent): void {
    if (event.key !== 'r' && event.key !== 'R') return;
    if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey || event.repeat) return;
    if (typingInto(event.target)) return;
    // Starting is only offered while the controls are (the play phase);
    // a recording under way can always be stopped.
    const shown = view?.getComputedStyle(container).display !== 'none';
    if (!shown && !recorder.state().recording) return;
    event.preventDefault();
    toggle();
  }
  view?.addEventListener('keydown', onKey);

  const unsubscribe = recorder.subscribe?.(render);
  container.replaceChildren(root);
  render(recorder.state());

  return {
    destroy() {
      unsubscribe?.();
      view?.removeEventListener('keydown', onKey);
      if (timer !== null) clearInterval(timer);
      timer = null;
      root.remove();
    },
  };
}
