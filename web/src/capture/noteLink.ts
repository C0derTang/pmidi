/**
 * The WebSocket to the note server: handshake, sending with back-pressure,
 * and reconnecting. Knows nothing about audio. The socket constructor is
 * injectable, so the whole state machine runs under vitest with fake timers.
 */

import {
  BLOCK,
  BLOCK_BYTES,
  SAMPLE_RATE,
  parseServerMessage,
  type NoteMessage,
  type PedalMessage,
  type RetractMessage,
} from '../protocol';

export interface NoteLinkTuning {
  /** Wait before the first reconnect attempt. Doubles up to `retryMaxMs`. */
  retryInitialMs: number;
  retryMaxMs: number;
  /** How long a new socket may take to connect and say hello. */
  helloTimeoutMs: number;
  /** Blocks are dropped while more than this is waiting in the socket. */
  maxBufferedBytes: number;
  /** A socket that stays over the limit this long is abandoned. */
  stallMs: number;
}

export const DEFAULT_TUNING: NoteLinkTuning = {
  retryInitialMs: 250,
  retryMaxMs: 5000,
  helloTimeoutMs: 4000,
  maxBufferedBytes: 8 * BLOCK_BYTES, // 256 ms of audio
  stallMs: 1000,
};

/** The parts of a WebSocket this module uses. */
export interface SocketLike {
  binaryType: string;
  readonly readyState: number;
  readonly bufferedAmount: number;
  onopen: ((event: unknown) => void) | null;
  onmessage: ((event: { data: unknown }) => void) | null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null;
  onerror: ((event: unknown) => void) | null;
  send(data: ArrayBuffer): void;
  close(code?: number, reason?: string): void;
}

const OPEN = 1;

export interface NoteLinkOptions {
  url: string;
  /** The server said hello and speaks our format. Audio may now be sent. */
  onUp(detector: string, pedal: string | null, refine: string | null): void;
  onNote(message: NoteMessage): void;
  onPedal?(message: PedalMessage): void;
  /** An earlier note-on taken back by the server's second-pass detector. */
  onRetract?(message: RetractMessage): void;
  /**
   * The link is down (or could not be brought up). `message` is written for
   * the user. Unless `retrying` is false another attempt is already scheduled.
   */
  onDown(message: string, retrying: boolean): void;
  /** Extra sentence for the "not reachable" message. */
  unreachableHint?: string;
  createSocket?(url: string): SocketLike;
  now?(): number;
  tuning?: Partial<NoteLinkTuning>;
}

export class NoteLink {
  private readonly tuning: NoteLinkTuning;
  private readonly now: () => number;
  /** Keep negotiation flags and any private query parameters out of the HUD. */
  private readonly displayUrl: string;
  private socket: SocketLike | null = null;
  private opened = false;
  private ready = false;
  private running = false;
  private retryMs: number;
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private helloTimer: ReturnType<typeof setTimeout> | null = null;
  private stalledSince: number | null = null;

  constructor(private readonly options: NoteLinkOptions) {
    this.tuning = { ...DEFAULT_TUNING, ...options.tuning };
    this.displayUrl = options.url.split(/[?#]/, 1)[0];
    this.now = options.now ?? (() => performance.now());
    this.retryMs = this.tuning.retryInitialMs;
  }

  /** True once the handshake has succeeded and until the socket drops. */
  get isUp(): boolean {
    return this.ready;
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.retryMs = this.tuning.retryInitialMs;
    this.connect();
  }

  /** Close for good. `onDown` is not called. */
  stop(): void {
    this.running = false;
    if (this.retryTimer !== null) clearTimeout(this.retryTimer);
    this.retryTimer = null;
    this.discardSocket(1000);
  }

  /** A stateful transcriber cannot resume a discontinuous audio stream. */
  interrupt(reason: string): void {
    if (this.ready) this.fail(reason);
  }

  /**
   * Send one encoded block. Returns false, and drops the block, when the
   * link is not up or the server is not keeping up. Nothing is ever queued
   * here.
   */
  send(data: ArrayBuffer): boolean {
    const socket = this.socket;
    if (!socket || !this.ready || socket.readyState !== OPEN) return false;

    if (socket.bufferedAmount > this.tuning.maxBufferedBytes) {
      const now = this.now();
      this.stalledSince ??= now;
      if (now - this.stalledSince >= this.tuning.stallMs) {
        this.fail(`Note server at ${this.displayUrl} has stopped reading audio. Reconnecting.`);
      }
      return false;
    }
    this.stalledSince = null;
    try {
      socket.send(data);
    } catch {
      return false;
    }
    return true;
  }

  private connect(): void {
    const url = this.displayUrl;
    let socket: SocketLike;
    try {
      socket = this.options.createSocket
        ? this.options.createSocket(this.options.url)
        : (new WebSocket(this.options.url) as unknown as SocketLike);
    } catch {
      this.running = false;
      this.options.onDown(
        `"${url}" is not a usable note server address. It should look like ws://localhost:8765/ws.`,
        false,
      );
      return;
    }
    socket.binaryType = 'arraybuffer';
    this.socket = socket;
    this.opened = false;
    this.ready = false;
    this.stalledSince = null;

    this.helloTimer = setTimeout(() => {
      this.fail(
        this.opened
          ? `Something answered at ${url} but it did not introduce itself as a note server. Is another program using that port?`
          : this.unreachable(),
      );
    }, this.tuning.helloTimeoutMs);

    socket.onopen = () => {
      if (socket === this.socket) this.opened = true;
    };
    socket.onerror = () => {
      // Always followed by a close event, which carries the details.
    };
    socket.onmessage = (event) => {
      if (socket !== this.socket || typeof event.data !== 'string') return;
      const message = parseServerMessage(event.data);
      if (!message) return;
      if (message.type === 'note') {
        if (this.ready) this.options.onNote(message);
        return;
      }
      if (message.type === 'pedal') {
        if (this.ready) this.options.onPedal?.(message);
        return;
      }
      if (message.type === 'retract') {
        if (this.ready) this.options.onRetract?.(message);
        return;
      }
      if (this.ready) return;
      if (message.sampleRate !== SAMPLE_RATE || message.block !== BLOCK) {
        // Retrying quickly will not help; someone has to update one side.
        this.retryMs = this.tuning.retryMaxMs;
        this.fail(
          `Note server at ${url} expects ${message.sampleRate} Hz audio in blocks of ${message.block} samples, ` +
            `but this page sends ${SAMPLE_RATE} Hz in blocks of ${BLOCK}. The page and the server are different versions.`,
        );
        return;
      }
      this.clearHelloTimer();
      this.ready = true;
      this.retryMs = this.tuning.retryInitialMs;
      this.options.onUp(message.detector, message.pedal, message.refine);
    };
    socket.onclose = (event) => {
      if (socket !== this.socket) return;
      const reason = event.reason ? `: ${event.reason}` : '';
      let message: string;
      if (this.ready) {
        message = event.reason
          ? `Note server at ${url} closed the connection${reason}.`
          : `Lost the connection to the note server at ${url}. Is it still running?`;
      } else if (this.opened) {
        message = `Note server at ${url} turned the connection down${reason}.`;
      } else {
        message = this.unreachable();
      }
      this.fail(message);
    };
  }

  private unreachable(): string {
    const hint = this.options.unreachableHint ? ` ${this.options.unreachableHint}` : '';
    return `Note server not reachable at ${this.displayUrl}. Is it running?${hint}`;
  }

  private clearHelloTimer(): void {
    if (this.helloTimer !== null) clearTimeout(this.helloTimer);
    this.helloTimer = null;
  }

  private discardSocket(code?: number): void {
    this.clearHelloTimer();
    const socket = this.socket;
    this.socket = null;
    this.opened = false;
    this.ready = false;
    this.stalledSince = null;
    if (!socket) return;
    socket.onopen = socket.onmessage = socket.onclose = socket.onerror = null;
    try {
      socket.close(code);
    } catch {
      // Already closed.
    }
  }

  /** Give up on the current socket, tell the owner, and schedule a retry. */
  private fail(message: string): void {
    this.discardSocket();
    if (!this.running) return;
    const wait = this.retryMs;
    this.retryMs = Math.min(this.retryMs * 2, this.tuning.retryMaxMs);
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null;
      if (this.running) this.connect();
    }, wait);
    this.options.onDown(message, true);
  }
}
