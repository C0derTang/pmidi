/**
 * Microphone -> 16 kHz mono blocks -> note server -> note events.
 *
 * Owned by the feat/capture branch. The exported names and signatures are
 * the contract with main.ts.
 *
 * How it fits together:
 *
 *   MediaStream -> MediaStreamAudioSourceNode -> AudioWorkletNode -> gain 0 -> destination
 *
 * The AudioContext is asked to run at SAMPLE_RATE, so the browser does the
 * resampling. The worklet (public/pmidi-block-worklet.js) mixes nothing and
 * plays nothing: it posts BLOCK-sample chunks with the context frame number
 * of their first sample. The zero-gain path to the destination exists only
 * so the graph is pulled; the microphone is never audible. If the browser
 * gives the context some other rate, the chunks go through StreamResampler
 * here before being cut into blocks.
 *
 * Block timestamps: each block's start is known exactly on the audio
 * context's sample clock (the worklet's `currentFrame`). AudioClock turns
 * that into `performance.now()` using the earliest recent chunk arrival as
 * the anchor, so main-thread jitter does not reach the timestamps. The
 * track's reported input latency is then subtracted. What remains unknown is
 * the capture path the browser cannot see (driver, the browser's capture
 * FIFO, and Continuity Camera's own transport): timestamps are late by that
 * constant amount, which `config.barOffsetMs` exists to trim.
 *
 * Corrections: a server with a second-pass detector (hello's `refine`) may
 * send notes dated a second or two in the past, end notes in the past, and
 * retract notes it reported earlier. SeqTimeline keeps the times of the last
 * 1024 blocks (about 33 s), so every such seq still resolves to the time of
 * its own block; a retract is passed on with the time of the note it takes
 * back (see noteTracker.ts).
 */

import {
  BLOCK,
  BLOCK_MS,
  SAMPLE_RATE,
  encodeBlock,
  type NoteEvent,
  type NoteMessage,
  type PedalEvent,
  type PedalMessage,
  type RetractMessage,
} from '../protocol';
import { BlockAccumulator, rms } from './blocks';
import { NoteLink } from './noteLink';
import { createNoteTracker } from './noteTracker';
import { createSilenceGate } from './silence';
import { StreamResampler } from './resampler';
import { AudioClock, ONLINE_AMT_DELAY_MS, SeqTimeline } from './timeline';

export interface AudioStreamStatus {
  state: 'idle' | 'connecting' | 'streaming' | 'error';
  /** Detector name from the server's hello message. */
  detector?: string;
  /** Pedal detector name from hello; null when the server has none. */
  pedal?: string | null;
  /**
   * Second-pass detector name from hello; null when the server has none.
   * With one, notes may be retracted or added a second or two late.
   */
  refine?: string | null;
  blocksSent: number;
  /** Input level of the most recent block, RMS in 0..1. */
  level: number;
  /** Time from sending a block to receiving a note it caused, in ms. */
  lastRoundTripMs?: number;
  /** Human-readable reason when `state` is 'error'. */
  error?: string;
}

export interface AudioStreamOptions {
  serverUrl: string;
  /**
   * Note events: 'on', 'off', and 'retract' for an 'on' the server takes
   * back (its `timeMs` is the one that 'on' was delivered with).
   */
  onNote(event: NoteEvent): void;
  /** Sustain pedal down ('on') and up ('off'). Always ends with the pedal up. */
  onPedal?(event: PedalEvent): void;
  /** Called on state changes and a few times a second while streaming. */
  onStatus?(status: AudioStreamStatus): void;
}

export interface AudioStream {
  /** Begin streaming. A file track reaching its end drains normally. */
  start(stream: MediaStream, filePlayback?: boolean): Promise<void>;
  stop(): void;
  status(): AudioStreamStatus;
}

/** Numbers for tests and for diagnosing timing from the console. */
export interface CaptureStats {
  /** Rate the AudioContext actually runs at; null when stopped. */
  contextSampleRate: number | null;
  /** True when the context is not at SAMPLE_RATE and we resample ourselves. */
  resampling: boolean;
  /** Blocks produced since start (sent or not). The next `seq`. */
  blocksProduced: number;
  /** Blocks not sent because the link was down or backed up. */
  blocksDropped: number;
  /** Note-offs we made up because the link dropped or the stream stopped. */
  notesReleased: number;
  /** Times the context's frame counter jumped between chunks. Once at start-up is usual. */
  inputGaps: number;
  /** Times the link has come up. */
  connections: number;
  /** Input latency reported by the track and subtracted from timestamps. */
  inputLatencyMs: number;
  /** `performance.now()` minus context time, as estimated by AudioClock. */
  clockOffsetMs: number | null;
  /**
   * The same offset worked out a second way, from
   * AudioContext.getOutputTimestamp() and outputLatency, minus
   * `clockOffsetMs`. A cross-check: it should be a few ms and steady.
   */
  outputTimestampDeltaMs: number | null;
}

export interface CaptureDebug {
  status(): AudioStreamStatus;
  stats(): CaptureStats;
}

declare global {
  interface Window {
    /** Set by createAudioStream; for tests and console poking. */
    __pmidiCapture?: CaptureDebug;
  }
}

const WORKLET_NAME = 'pmidi-block';
const WORKLET_URL = `${import.meta.env.BASE_URL}pmidi-block-worklet.js`;
const STATUS_INTERVAL_MS = 250;
/** The level reads zero when no block has arrived for this long. */
const LEVEL_STALE_MS = 500;
const RESUME_WAIT_MS = 1500;
/** Let the worklet feed silence past EOF for the pedal and second pass. */
const FILE_TAIL_MS = 5000;
const MAX_INPUT_GAP_MS = 4 * BLOCK_MS;
const MAX_LIVE_BACKLOG_MS = 1000;

const SUSPENDED_MESSAGE =
  'The browser has paused audio for this page. Click anywhere on the page to resume listening.';
const TRACK_ENDED_MESSAGE =
  'The microphone stopped. If it is the iPhone, make sure it is nearby and unlocked, then choose the microphone again.';

interface Chunk {
  samples: Float32Array;
  frame: number;
}

interface Graph {
  ctx: AudioContext;
  node: AudioWorkletNode;
  sink: GainNode;
  source: MediaStreamAudioSourceNode | null;
  track: MediaStreamTrack | null;
  resampler: StreamResampler | null;
  /** Context frame of the resampler's input position 0. */
  resamplerOrigin: number | null;
  accumulator: BlockAccumulator;
  clock: AudioClock;
  expectedFrame: number | null;
  inputLatencyMs: number;
}

/**
 * `?audioContextRate=48000` forces the context to another rate, to exercise
 * the resampling path that browsers honouring 16 kHz never take.
 */
function requestedContextRate(): number {
  const raw = new URLSearchParams(location.search).get('audioContextRate');
  const rate = raw === null ? NaN : Number(raw);
  return Number.isFinite(rate) && rate >= 3000 && rate <= 768000 ? rate : SAMPLE_RATE;
}

function createContext(rate: number): AudioContext {
  try {
    return new AudioContext({ sampleRate: rate, latencyHint: 'interactive' });
  } catch {
    // Some browsers reject unusual rates outright. Take theirs and resample.
    return new AudioContext({ latencyHint: 'interactive' });
  }
}

function trackLatencyMs(track: MediaStreamTrack): number {
  const latency = (track.getSettings() as { latency?: unknown }).latency;
  if (typeof latency !== 'number' || !Number.isFinite(latency)) return 0;
  return Math.min(500, Math.max(0, latency * 1000));
}

function unreachableHint(): string | undefined {
  const host = location.hostname;
  if (host === 'localhost' || host === '127.0.0.1') return undefined;
  return 'The server only accepts pages opened from http://localhost or http://127.0.0.1.';
}

export function createAudioStream(options: AudioStreamOptions): AudioStream {
  let graph: Graph | null = null;
  let link: NoteLink | null = null;
  let ticker: ReturnType<typeof setInterval> | null = null;
  let filePlayback = false;
  let tailTimer: ReturnType<typeof setTimeout> | null = null;
  /** Bumped by stop() so that a start() still in flight gives up. */
  let epoch = 0;
  let queue: Promise<void> = Promise.resolve();

  let linkState: 'idle' | 'connecting' | 'up' | 'down' = 'idle';
  let linkError: string | undefined;
  let startError: string | undefined;
  let suspendedError: string | undefined;
  let trackError: string | undefined;
  let detector: string | undefined;
  let pedalDetector: string | null | undefined;
  let refineDetector: string | null | undefined;
  let pedalDown = false;

  let nextSeq = 0;
  let blocksSent = 0;
  let blocksDropped = 0;
  let notesReleased = 0;
  let inputGaps = 0;
  let connections = 0;
  let level = 0;
  let lastBlockAt = -Infinity;
  let lastStartMs = -Infinity;
  let lastRoundTripMs: number | undefined;
  let lastEmitted = '';

  const timeline = new SeqTimeline();
  /** No notes while the input is silent (-∞ dB on the meter). */
  const silence = createSilenceGate(undefined, undefined, BLOCK_MS);
  /** Pairs on and off, keeps notes out of silence, resolves retracts. */
  const notes = createNoteTracker((timeMs) => silence.allowsOn(timeMs));

  function snapshot(): AudioStreamStatus {
    const inputError = trackError ?? suspendedError;
    let state: AudioStreamStatus['state'];
    let error: string | undefined;
    if (linkState === 'idle') {
      state = startError ? 'error' : 'idle';
      error = startError;
    } else if (inputError) {
      state = 'error';
      error = inputError;
    } else if (linkState === 'down') {
      state = 'error';
      error = linkError;
    } else {
      state = linkState === 'up' ? 'streaming' : 'connecting';
    }
    const stale = performance.now() - lastBlockAt > LEVEL_STALE_MS;
    const status: AudioStreamStatus = { state, blocksSent, level: stale ? 0 : level };
    if (detector !== undefined) status.detector = detector;
    if (pedalDetector !== undefined) status.pedal = pedalDetector;
    if (refineDetector !== undefined) status.refine = refineDetector;
    if (lastRoundTripMs !== undefined) status.lastRoundTripMs = lastRoundTripMs;
    if (error !== undefined) status.error = error;
    return status;
  }

  function emit(): void {
    const status = snapshot();
    lastEmitted = `${status.state}|${status.detector ?? ''}|${status.error ?? ''}`;
    options.onStatus?.(status);
  }

  /** Emit only if the state, detector or error text is different. */
  function emitIfChanged(): void {
    const status = snapshot();
    if (`${status.state}|${status.detector ?? ''}|${status.error ?? ''}` !== lastEmitted) emit();
  }

  function deliver(event: NoteEvent): void {
    try {
      options.onNote(event);
    } catch (error) {
      console.error(error);
    }
  }

  function deliverPedal(event: PedalEvent): void {
    try {
      options.onPedal?.(event);
    } catch (error) {
      console.error(error);
    }
  }

  function handlePedal(message: PedalMessage): void {
    const down = message.kind === 'on';
    if (down === pedalDown) return;
    pedalDown = down;
    deliverPedal({ kind: message.kind, timeMs: timeline.startTime(message.seq, performance.now()) });
  }

  /** Turn off everything that is still on, so no bar is left hanging. */
  function releaseAll(): void {
    const timeMs = performance.now();
    if (pedalDown) {
      pedalDown = false;
      deliverPedal({ kind: 'off', timeMs });
    }
    for (const event of notes.drain(timeMs)) {
      notesReleased++;
      deliver(event);
    }
  }

  function handleNote(message: NoteMessage): void {
    const now = performance.now();
    // The block that triggered the reply can differ from the one it describes.
    const sentMs = timeline.get(message.decisionSeq ?? message.seq)?.sentMs;
    if (sentMs != null) {
      lastRoundTripMs = Math.max(0, now - sentMs);
      // A full TCP receive queue is invisible to WebSocket.bufferedAmount.
      // Only explicit decision stamps can distinguish it from a late correction.
      if (
        !filePlayback &&
        detector === 'online_amt' &&
        message.decisionSeq !== undefined &&
        lastRoundTripMs > MAX_LIVE_BACKLOG_MS
      ) {
        link?.interrupt('Note processing fell behind. Reconnecting.');
        return;
      }
    }
    // A speculative attack refers to the next block, which is usually still
    // being captured. Keep its seq for the matching confirmation or retract.
    const previous = message.early ? timeline.get((message.seq - 1) >>> 0) : undefined;
    const stamp = previous ? previous.startMs + BLOCK_MS : timeline.startTime(message.seq, now);
    const timeMs = stamp - (detector === 'online_amt' ? ONLINE_AMT_DELAY_MS : 0);
    // A note-on heard in silence is noise: the tracker leaves it out, and its
    // note-off with it.
    const event = notes.note(message.kind, message.midi, message.seq, timeMs);
    if (!event) return;
    if (message.early) event.early = true;
    else if (event.kind === 'on' && message.decisionSeq !== undefined && message.decisionSeq !== message.seq) {
      event.historical = true;
    }
    deliver(event);
  }

  function handleRetract(message: RetractMessage): void {
    const event = notes.retract(message.midi, message.seq);
    if (event) deliver(event);
  }

  function handleBlock(g: Graph, samples: Float32Array, startFrame: number): void {
    const now = performance.now();
    const seq = nextSeq;
    nextSeq = (nextSeq + 1) >>> 0;
    level = rms(samples);
    lastBlockAt = now;

    const contextMs = (startFrame / g.ctx.sampleRate) * 1000;
    const rendered = g.clock.toPerformance(contextMs) ?? now - BLOCK_MS;
    // Never in the future, and never earlier than the block before.
    const startMs = Math.max(lastStartMs, Math.min(now, rendered - g.inputLatencyMs));
    lastStartMs = startMs;

    silence.block(level, startMs);
    if (silence.releaseDue()) {
      for (const event of notes.drain(startMs)) {
        notesReleased++;
        deliver(event);
      }
    }

    const sent = link?.send(encodeBlock(seq, samples)) ?? false;
    timeline.record(seq, startMs, sent ? now : null);
    if (sent) blocksSent++;
    else {
      blocksDropped++;
      if (detector === 'online_amt') link?.interrupt('Audio transmission interrupted. Reconnecting.');
    }
  }

  function resetInput(g: Graph): void {
    g.clock.reset();
    g.resampler?.reset();
    g.resamplerOrigin = null;
    g.accumulator.reset();
    g.expectedFrame = null;
    if (detector === 'online_amt') link?.interrupt('Audio input interrupted. Reconnecting.');
  }

  function handleChunk(g: Graph, chunk: Chunk): void {
    if (g !== graph) return;
    const { samples, frame } = chunk;
    const rate = g.ctx.sampleRate;
    if (g.expectedFrame !== null && frame !== g.expectedFrame) {
      // The context's frame counter moved on without the worklet being run.
      // Chrome does this for a render quantum or two when the graph is being
      // rewired (seen right after the microphone is connected) and when a
      // render callback comes late. Allow those small shifts, but treat a
      // larger gap or a rewind as a new stream for the recurrent detector.
      inputGaps++;
      const gap = frame - g.expectedFrame;
      if (gap < 0 || (gap / rate) * 1000 > MAX_INPUT_GAP_MS) resetInput(g);
      else if (g.resamplerOrigin !== null) g.resamplerOrigin += gap;
    }
    // A burst can start at the first chunk if the page was busy at startup.
    // Anchor to the current render cursor only for a whole queued chunk.
    // At graph wiring Chrome can skip a quantum *inside* the first chunk,
    // so a fractional lead here doesn't necessarily imply a delivery delay.
    const end = (frame + samples.length) / rate;
    const cursor = g.ctx.currentTime;
    const rendered = cursor - end >= samples.length / rate ? cursor : end;
    g.clock.observe(rendered * 1000, performance.now());
    g.expectedFrame = frame + samples.length;

    const emitBlock = (block: Float32Array, startFrame: number): void =>
      handleBlock(g, block, startFrame);
    if (g.resampler) {
      g.resamplerOrigin ??= frame;
      const first = g.resamplerOrigin + g.resampler.produced * g.resampler.ratio;
      const converted = g.resampler.process(samples);
      if (converted.length > 0) g.accumulator.push(converted, first, emitBlock);
    } else {
      g.accumulator.push(samples, frame, emitBlock);
    }
  }

  function resumeOnGesture(): void {
    const ctx = graph?.ctx;
    if (ctx && ctx.state !== 'running') void ctx.resume().catch(() => {});
  }

  function watchGestures(on: boolean): void {
    for (const type of ['pointerdown', 'keydown'] as const) {
      if (on) window.addEventListener(type, resumeOnGesture, true);
      else window.removeEventListener(type, resumeOnGesture, true);
    }
  }

  function onContextState(g: Graph): void {
    if (g !== graph) return;
    if (g.ctx.state === 'running') {
      if (suspendedError !== undefined) {
        // The sample clock stood still while suspended.
        if (g.expectedFrame === null) g.clock.reset();
        else resetInput(g);
        suspendedError = undefined;
        watchGestures(false);
      }
    } else if (g.ctx.state !== 'closed') {
      suspendedError = SUSPENDED_MESSAGE;
      watchGestures(true);
      void g.ctx.resume().catch(() => {});
    }
    emitIfChanged();
  }

  async function ensureRunning(g: Graph): Promise<void> {
    if (g.ctx.state === 'running') return;
    await Promise.race([
      g.ctx.resume().catch(() => {}),
      new Promise<void>((resolve) => setTimeout(resolve, RESUME_WAIT_MS)),
    ]);
    onContextState(g);
  }

  async function buildGraph(): Promise<Graph> {
    const ctx = createContext(requestedContextRate());
    try {
      await ctx.audioWorklet.addModule(WORKLET_URL);
    } catch (cause) {
      void ctx.close().catch(() => {});
      throw new Error(`Could not load the audio worklet from ${WORKLET_URL}. Reload the page.`, {
        cause,
      });
    }
    const node = new AudioWorkletNode(ctx, WORKLET_NAME, {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      // Mix whatever the microphone delivers down to one channel.
      channelCount: 1,
      channelCountMode: 'explicit',
      channelInterpretation: 'speakers',
      processorOptions: { blockSize: BLOCK },
    });
    const sink = ctx.createGain();
    sink.gain.value = 0;
    node.connect(sink).connect(ctx.destination);

    const resampler =
      ctx.sampleRate === SAMPLE_RATE ? null : new StreamResampler(ctx.sampleRate, SAMPLE_RATE);
    const g: Graph = {
      ctx,
      node,
      sink,
      source: null,
      track: null,
      resampler,
      resamplerOrigin: null,
      accumulator: new BlockAccumulator(BLOCK, resampler?.ratio ?? 1),
      clock: new AudioClock(),
      expectedFrame: null,
      inputLatencyMs: 0,
    };
    node.port.onmessage = (event: MessageEvent<Chunk>) => handleChunk(g, event.data);
    ctx.onstatechange = () => onContextState(g);
    return g;
  }

  function onTrackEnded(): void {
    if (filePlayback) {
      tailTimer ??= setTimeout(stop, FILE_TAIL_MS);
      return;
    }
    trackError = TRACK_ENDED_MESSAGE;
    emitIfChanged();
  }

  function attachInput(g: Graph, stream: MediaStream, track: MediaStreamTrack): void {
    g.track?.removeEventListener('ended', onTrackEnded);
    g.source?.disconnect();
    g.source = g.ctx.createMediaStreamSource(stream);
    g.source.connect(g.node);
    g.track = track;
    g.inputLatencyMs = trackLatencyMs(track);
    track.addEventListener('ended', onTrackEnded);
    trackError = undefined;
    if (track.readyState === 'ended') onTrackEnded();
  }

  function teardown(g: Graph): void {
    g.track?.removeEventListener('ended', onTrackEnded);
    g.ctx.onstatechange = null;
    g.node.port.onmessage = null;
    try {
      g.node.port.postMessage('stop');
    } catch {
      // Port already closed.
    }
    g.source?.disconnect();
    g.node.disconnect();
    g.sink.disconnect();
    void g.ctx.close().catch(() => {});
  }

  function startLink(): void {
    linkState = 'connecting';
    linkError = undefined;
    link = new NoteLink({
      url: options.serverUrl,
      unreachableHint: unreachableHint(),
      onUp(name, pedalName, refineName) {
        connections++;
        detector = name;
        pedalDetector = pedalName;
        refineDetector = refineName;
        linkState = 'up';
        linkError = undefined;
        emit();
      },
      onNote: handleNote,
      onPedal: handlePedal,
      onRetract: handleRetract,
      onDown(message) {
        releaseAll();
        notes.reset();
        silence.reset();
        timeline.clear();
        detector = undefined;
        pedalDetector = undefined;
        refineDetector = undefined;
        lastRoundTripMs = undefined;
        linkState = 'down';
        linkError = message;
        emit();
      },
    });
    link.start();
  }

  async function run(stream: MediaStream, myEpoch: number, isFile: boolean): Promise<void> {
    if (myEpoch !== epoch) return;
    const track = stream.getAudioTracks()[0];
    if (!track) throw new Error('That input has no audio track. Choose another microphone.');

    // A different input needs new recurrent state and a fresh clock. Retire
    // the worklet and socket together so neither can reply across the switch.
    if (graph && graph.track !== track && (detector === 'online_amt' || filePlayback || isFile)) {
      closeSession();
    }
    filePlayback = isFile;
    if (!graph) {
      startError = undefined;
      let built: Graph;
      try {
        built = await buildGraph();
      } catch (error) {
        if (myEpoch === epoch) {
          startError = error instanceof Error ? error.message : String(error);
          emit();
        }
        throw error;
      }
      if (myEpoch !== epoch) {
        teardown(built);
        return;
      }
      graph = built;
      nextSeq = 0;
      blocksSent = 0;
      blocksDropped = 0;
      lastStartMs = -Infinity;
      lastRoundTripMs = undefined;
      timeline.clear();
      silence.reset();
      notes.reset();
      startLink();
      ticker = setInterval(emit, STATUS_INTERVAL_MS);
    }

    const g = graph;
    attachInput(g, stream, track);
    emit();
    await ensureRunning(g);
  }

  function stop(): void {
    epoch++;
    closeSession();
  }

  function closeSession(): void {
    if (tailTimer !== null) clearTimeout(tailTimer);
    tailTimer = null;
    filePlayback = false;
    link?.stop();
    link = null;
    releaseAll();
    if (ticker !== null) clearInterval(ticker);
    ticker = null;
    watchGestures(false);
    if (graph) teardown(graph);
    graph = null;
    linkState = 'idle';
    linkError = startError = suspendedError = trackError = undefined;
    detector = undefined;
    pedalDetector = undefined;
    refineDetector = undefined;
    level = 0;
    emit();
  }

  function stats(): CaptureStats {
    const ctx = graph?.ctx;
    const clockOffsetMs = graph?.clock.offsetMs ?? null;
    let outputTimestampDeltaMs: number | null = null;
    if (ctx && clockOffsetMs !== null && typeof ctx.getOutputTimestamp === 'function') {
      const { contextTime, performanceTime } = ctx.getOutputTimestamp();
      if (contextTime && performanceTime) {
        const latency = Number.isFinite(ctx.outputLatency) ? ctx.outputLatency : 0;
        outputTimestampDeltaMs = performanceTime - (contextTime + latency) * 1000 - clockOffsetMs;
      }
    }
    return {
      contextSampleRate: ctx?.sampleRate ?? null,
      resampling: graph?.resampler != null,
      blocksProduced: nextSeq,
      blocksDropped,
      notesReleased,
      inputGaps,
      connections,
      inputLatencyMs: graph?.inputLatencyMs ?? 0,
      clockOffsetMs,
      outputTimestampDeltaMs,
    };
  }

  window.__pmidiCapture = { status: snapshot, stats };

  return {
    start(stream, isFile = false) {
      const myEpoch = epoch;
      const result = queue.then(() => run(stream, myEpoch, isFile));
      queue = result.catch(() => {});
      return result;
    },
    stop,
    status: snapshot,
  };
}
