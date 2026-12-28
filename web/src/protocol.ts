/**
 * Wire protocol between the page and the note-detection server.
 *
 * FROZEN CONTRACT. Mirror of server/pmidi_server/protocol.py; change both or
 * neither.
 *
 * Page -> server (binary): uint32 LE sequence number + BLOCK float32 LE
 * samples of mono audio at SAMPLE_RATE.
 *
 * Server -> page (JSON text): HelloMessage | NoteMessage | RetractMessage |
 * PedalMessage.
 *
 * `seq` on a note message is the sequence number of the audio block the
 * event is dated at. For notes from the live detector that is the block whose
 * processing produced the event. When the server runs a refiner (`refine` in
 * hello names it; null when there is none), it also corrects what it said
 * earlier, a second or two late:
 *   - with ?predict=1, a provisional 'on' can name the next block.
 *     'early' marks it, 'decisionSeq' identifies the block actually processed.
 *     The next block confirms it silently or retracts that same identity.
 *   - a late add is an ordinary 'on' and later 'off' whose seq is a past
 *     block (where the refiner places the note);
 *   - a late end is an ordinary 'off' whose seq is a past block;
 *   - 'retract' means the note-on of key `midi` with this `seq` never
 *     happened: remove its bar, whether it is still on or has already ended.
 *     No 'off' follows a retracted note-on. `seq` is the one the 'on' carried.
 *
 * Stream invariants, per key: 'on' only while the key is off, 'off' only
 * while it is on, every 'on' eventually followed by 'off' or 'retract', and
 * 'retract' only for an 'on' that was sent and not already retracted. `seq`
 * on a pedal message is the block during which the sustain pedal went down
 * ('on') or came up ('off'). `pedal` in hello names the pedal detector, or is
 * null when there is none.
 */

export const SAMPLE_RATE = 16000;
export const BLOCK = 512;
export const MIN_MIDI = 21; // A0
export const MAX_MIDI = 108; // C8
export const BLOCK_BYTES = 4 + BLOCK * 4;
/** Duration of one audio block in milliseconds (32 ms). */
export const BLOCK_MS = (BLOCK / SAMPLE_RATE) * 1000;

export type NoteKind = 'on' | 'off';

export interface HelloMessage {
  type: 'hello';
  sampleRate: number;
  block: number;
  detector: string;
  /** Name of the server's sustain-pedal detector, or null when it has none. */
  pedal: string | null;
  /**
   * Name of the server's second-pass detector, or null when it has none.
   * With one, notes may later be retracted or added in the past.
   */
  refine: string | null;
}

export interface NoteMessage {
  type: 'note';
  kind: NoteKind;
  midi: number;
  /** Provisional attack, dated one block ahead of the decision. */
  early?: boolean;
  /** Input block that actually produced a prediction or historical correction. */
  decisionSeq?: number;
  /** Sequence of the event on the detector's timeline. */
  seq: number;
}

export interface PedalMessage {
  type: 'pedal';
  /** 'on' = the sustain pedal went down, 'off' = it came up. */
  kind: NoteKind;
  /** Sequence number of the audio block during which the pedal moved. */
  seq: number;
}

/** An earlier note-on that never happened: remove its bar. No 'off' follows. */
export interface RetractMessage {
  type: 'retract';
  midi: number;
  /** The `seq` of the 'on' being taken back. */
  seq: number;
}

export type ServerMessage = HelloMessage | NoteMessage | PedalMessage | RetractMessage;

/**
 * A note event as the rest of the page sees it: the wire message with `seq`
 * already resolved to a wall-clock time.
 */
export interface NoteEvent {
  /**
   * 'on' and 'off' as on the wire. 'retract' takes back an 'on' already
   * passed along: the note never happened, its bar (still held or already
   * ended) goes, and no 'off' follows for it.
   */
  kind: NoteEventKind;
  early?: boolean;
  /** The second pass supplied this attack for an earlier audio block. */
  historical?: boolean;
  midi: number;
  /**
   * `performance.now()` timestamp, in ms, of when the audio that caused this
   * event was captured. Renderers use it to backdate bars by the detection
   * delay. For a 'retract' it is exactly the `timeMs` of the 'on' it takes
   * back, which is how that note is found.
   */
  timeMs: number;
}

export type NoteEventKind = NoteKind | 'retract';

/** A sustain-pedal change, with `seq` resolved to a time like NoteEvent. */
export interface PedalEvent {
  /** 'on' = pedal down, 'off' = pedal up. */
  kind: NoteKind;
  /** `performance.now()` timestamp, in ms, of the audio in which the pedal moved. */
  timeMs: number;
}

export function encodeBlock(seq: number, samples: Float32Array): ArrayBuffer {
  if (samples.length !== BLOCK) {
    throw new Error(`expected ${BLOCK} samples, got ${samples.length}`);
  }
  const buffer = new ArrayBuffer(BLOCK_BYTES);
  const view = new DataView(buffer);
  view.setUint32(0, seq >>> 0, true);
  for (let i = 0; i < BLOCK; i++) {
    view.setFloat32(4 + i * 4, samples[i], true);
  }
  return buffer;
}

function isMidi(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= MIN_MIDI && value <= MAX_MIDI;
}

function isSeq(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= 0xffffffff;
}

/** Returns null for anything that is not a well-formed server message. */
export function parseServerMessage(text: string): ServerMessage | null {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof data !== 'object' || data === null) return null;
  const m = data as Record<string, unknown>;
  if (
    m.type === 'hello' &&
    typeof m.sampleRate === 'number' &&
    typeof m.block === 'number' &&
    typeof m.detector === 'string'
  ) {
    return {
      type: 'hello',
      sampleRate: m.sampleRate,
      block: m.block,
      detector: m.detector,
      pedal: typeof m.pedal === 'string' ? m.pedal : null,
      refine: typeof m.refine === 'string' ? m.refine : null,
    };
  }
  if (m.type === 'pedal' && (m.kind === 'on' || m.kind === 'off') && isSeq(m.seq)) {
    return { type: 'pedal', kind: m.kind, seq: m.seq };
  }
  if (m.type === 'retract' && isMidi(m.midi) && isSeq(m.seq)) {
    return { type: 'retract', midi: m.midi, seq: m.seq };
  }
  if (
    m.type === 'note' &&
    (m.kind === 'on' || m.kind === 'off') &&
    typeof m.midi === 'number' &&
    Number.isInteger(m.midi) &&
    m.midi >= MIN_MIDI &&
    m.midi <= MAX_MIDI &&
    isSeq(m.seq)
  ) {
    if (m.decisionSeq !== undefined && !isSeq(m.decisionSeq)) return null;
    if (m.early !== undefined && typeof m.early !== 'boolean') return null;
    if (m.early && (m.kind !== 'on' || !isSeq(m.decisionSeq) || ((m.decisionSeq + 1) >>> 0) !== m.seq)) {
      return null;
    }
    return {
      type: 'note', kind: m.kind, midi: m.midi, seq: m.seq,
      ...(m.early ? { early: true } : {}),
      ...(isSeq(m.decisionSeq) ? { decisionSeq: m.decisionSeq } : {}),
    };
  }
  return null;
}

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

/** 60 -> "C4". */
export function noteName(midi: number): string {
  return `${NOTE_NAMES[midi % 12]}${Math.floor(midi / 12) - 1}`;
}
