import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_TUNING, NoteLink, type SocketLike } from '../src/capture/noteLink';
import { BLOCK, BLOCK_BYTES, encodeBlock } from '../src/protocol';

const URL = 'ws://localhost:8765/ws';
const HELLO = JSON.stringify({ type: 'hello', sampleRate: 16000, block: 512, detector: 'fake' });

class FakeSocket implements SocketLike {
  binaryType = 'blob';
  readyState = 0;
  bufferedAmount = 0;
  onopen: SocketLike['onopen'] = null;
  onmessage: SocketLike['onmessage'] = null;
  onclose: SocketLike['onclose'] = null;
  onerror: SocketLike['onerror'] = null;
  sent: ArrayBuffer[] = [];
  closedWith: number | undefined | null = null;

  send(data: ArrayBuffer): void {
    this.sent.push(data);
  }
  close(code?: number): void {
    this.closedWith = code;
    this.readyState = 3;
  }

  // What the network would do:
  open(): void {
    this.readyState = 1;
    this.onopen?.({});
  }
  text(data: string): void {
    this.onmessage?.({ data });
  }
  hello(): void {
    this.open();
    this.text(HELLO);
  }
  drop(code = 1006, reason = ''): void {
    this.readyState = 3;
    this.onerror?.({});
    this.onclose?.({ code, reason });
  }
}

function setup(hint?: string) {
  const sockets: FakeSocket[] = [];
  const events: string[] = [];
  const notes: { kind: string; midi: number; seq: number }[] = [];
  const link = new NoteLink({
    url: URL,
    unreachableHint: hint,
    now: () => Date.now(),
    createSocket: () => {
      const socket = new FakeSocket();
      sockets.push(socket);
      return socket;
    },
    onUp: (detector) => events.push(`up:${detector}`),
    onNote: (note) => notes.push({ kind: note.kind, midi: note.midi, seq: note.seq }),
    onDown: (message, retrying) => events.push(`down:${retrying ? '' : 'final:'}${message}`),
  });
  const block = (seq = 0) => encodeBlock(seq, new Float32Array(BLOCK));
  return { link, sockets, events, notes, block };
}

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe('NoteLink', () => {
  it('sends negotiation flags to the server and leaves them out of user-facing addresses', () => {
    const socket = new FakeSocket();
    const createSocket = vi.fn(() => socket);
    const onDown = vi.fn();
    const link = new NoteLink({
      url: URL + '?predict=1',
      createSocket,
      onUp: vi.fn(),
      onNote: vi.fn(),
      onDown,
    });
    link.start();
    expect(createSocket).toHaveBeenCalledWith(URL + '?predict=1');
    socket.drop();
    expect(onDown).toHaveBeenCalledWith(`Note server not reachable at ${URL}. Is it running?`, true);
    link.stop();
  });

  it('asks for array buffers and comes up only after a matching hello', () => {
    const { link, sockets, events, block } = setup();
    link.start();
    expect(sockets).toHaveLength(1);
    expect(sockets[0].binaryType).toBe('arraybuffer');
    expect(link.send(block())).toBe(false);

    sockets[0].open();
    expect(link.isUp).toBe(false);
    expect(link.send(block())).toBe(false); // open, but no hello yet
    expect(sockets[0].sent).toHaveLength(0);

    sockets[0].text(HELLO);
    expect(events).toEqual(['up:fake']);
    expect(link.isUp).toBe(true);
    expect(link.send(block(7))).toBe(true);
    expect(sockets[0].sent).toHaveLength(1);
    expect(sockets[0].sent[0].byteLength).toBe(BLOCK_BYTES);
  });

  it('passes notes on, but not before hello, and ignores junk', () => {
    const { link, sockets, notes } = setup();
    link.start();
    sockets[0].open();
    sockets[0].text('{"type":"note","kind":"on","midi":60,"seq":1}');
    expect(notes).toEqual([]);
    sockets[0].text(HELLO);
    sockets[0].text('not json');
    sockets[0].text('{"type":"note","kind":"on","midi":300,"seq":1}');
    sockets[0].onmessage?.({ data: new ArrayBuffer(4) });
    sockets[0].text('{"type":"note","kind":"on","midi":60,"seq":2}');
    sockets[0].text('{"type":"note","kind":"off","midi":60,"seq":14}');
    expect(notes).toEqual([
      { kind: 'on', midi: 60, seq: 2 },
      { kind: 'off', midi: 60, seq: 14 },
    ]);
  });

  it('rejects a server with a different sample rate or block size, clearly', () => {
    for (const hello of [
      { type: 'hello', sampleRate: 44100, block: 512, detector: 'x' },
      { type: 'hello', sampleRate: 16000, block: 1024, detector: 'x' },
    ]) {
      const { link, sockets, events, block } = setup();
      link.start();
      sockets[0].open();
      sockets[0].text(JSON.stringify(hello));
      expect(link.isUp).toBe(false);
      expect(link.send(block())).toBe(false);
      expect(sockets[0].closedWith).not.toBeNull();
      expect(events).toHaveLength(1);
      expect(events[0]).toContain(`expects ${hello.sampleRate} Hz audio in blocks of ${hello.block}`);
      expect(events[0]).toContain('this page sends 16000 Hz in blocks of 512');
      // No point hammering a server of the wrong version: wait the maximum.
      vi.advanceTimersByTime(DEFAULT_TUNING.retryMaxMs - 1);
      expect(sockets).toHaveLength(1);
      vi.advanceTimersByTime(1);
      expect(sockets).toHaveLength(2);
      link.stop();
    }
  });

  it('says the server is not reachable, and retries with doubling backoff up to the cap', () => {
    const { link, sockets, events } = setup();
    link.start();
    const waits: number[] = [];
    for (let attempt = 0; attempt < 8; attempt++) {
      const before = Date.now();
      sockets[sockets.length - 1].drop();
      const count = sockets.length;
      while (sockets.length === count) vi.advanceTimersByTime(1);
      waits.push(Date.now() - before);
    }
    expect(waits).toEqual([250, 500, 1000, 2000, 4000, 5000, 5000, 5000]);
    expect(new Set(events)).toEqual(
      new Set([`down:Note server not reachable at ${URL}. Is it running?`]),
    );
    link.stop();
  });

  it('adds the hint to the not-reachable message', () => {
    const { link, sockets, events } = setup('Only localhost pages may connect.');
    link.start();
    sockets[0].drop();
    expect(events).toEqual([
      `down:Note server not reachable at ${URL}. Is it running? Only localhost pages may connect.`,
    ]);
    link.stop();
  });

  it('reports a lost connection, reconnects, and starts the backoff afresh', () => {
    const { link, sockets, events, block } = setup();
    link.start();
    sockets[0].drop();
    vi.advanceTimersByTime(250);
    sockets[1].drop();
    vi.advanceTimersByTime(500);
    sockets[2].hello();
    expect(link.send(block())).toBe(true);
    events.length = 0;

    sockets[2].drop();
    expect(events).toEqual([`down:Lost the connection to the note server at ${URL}. Is it still running?`]);
    expect(link.isUp).toBe(false);
    expect(link.send(block())).toBe(false);
    vi.advanceTimersByTime(249);
    expect(sockets).toHaveLength(3);
    vi.advanceTimersByTime(1);
    expect(sockets).toHaveLength(4);
    sockets[3].hello();
    expect(events).toEqual([expect.stringContaining('Lost the connection'), 'up:fake']);
    expect(link.send(block())).toBe(true);
    expect(sockets[3].sent).toHaveLength(1);
    link.stop();
  });

  it("shows the server's reason when it closes the connection", () => {
    const { link, sockets, events } = setup();
    link.start();
    sockets[0].hello();
    sockets[0].drop(1003, 'expected 2052 bytes, got 12');
    expect(events[1]).toBe(
      `down:Note server at ${URL} closed the connection: expected 2052 bytes, got 12.`,
    );
    link.stop();
  });

  it('reports being turned away before hello', () => {
    const { link, sockets, events } = setup();
    link.start();
    sockets[0].open();
    sockets[0].drop(1008, 'unknown path');
    expect(events).toEqual([`down:Note server at ${URL} turned the connection down: unknown path.`]);
    link.stop();
  });

  it('gives up on a socket that never says hello', () => {
    const { link, sockets, events } = setup();
    link.start();
    sockets[0].open();
    vi.advanceTimersByTime(DEFAULT_TUNING.helloTimeoutMs);
    expect(events).toHaveLength(1);
    expect(events[0]).toContain('did not introduce itself as a note server');
    expect(sockets[0].closedWith).not.toBeNull();
    vi.advanceTimersByTime(250);
    expect(sockets).toHaveLength(2);

    // And on one that never even connects.
    vi.advanceTimersByTime(DEFAULT_TUNING.helloTimeoutMs);
    expect(events[1]).toContain('not reachable');
    link.stop();
  });

  it('drops blocks instead of queueing when the server is not reading', () => {
    const { link, sockets, events, block } = setup();
    link.start();
    sockets[0].hello();
    for (let seq = 0; seq < 5; seq++) expect(link.send(block(seq))).toBe(true);

    sockets[0].bufferedAmount = DEFAULT_TUNING.maxBufferedBytes + 1;
    for (let seq = 5; seq < 50; seq++) expect(link.send(block(seq))).toBe(false);
    expect(sockets[0].sent).toHaveLength(5);

    // It drains: sending resumes, and nothing that was dropped is replayed.
    sockets[0].bufferedAmount = 0;
    expect(link.send(block(50))).toBe(true);
    expect(sockets[0].sent).toHaveLength(6);
    expect(new DataView(sockets[0].sent[5]).getUint32(0, true)).toBe(50);
    expect(events).toEqual(['up:fake']);
    link.stop();
  });

  it('abandons a socket that stays backed up, and reconnects', () => {
    const { link, sockets, events, block } = setup();
    link.start();
    sockets[0].hello();
    sockets[0].bufferedAmount = DEFAULT_TUNING.maxBufferedBytes + 1;
    for (let ms = 0; ms < DEFAULT_TUNING.stallMs; ms += 32) {
      expect(link.send(block())).toBe(false);
      vi.advanceTimersByTime(32);
    }
    expect(link.send(block())).toBe(false);
    expect(events[1]).toContain('has stopped reading audio');
    expect(sockets[0].closedWith).not.toBeNull();
    vi.advanceTimersByTime(250);
    expect(sockets).toHaveLength(2);
    link.stop();
  });

  it('stop closes the socket, cancels retries and stays quiet', () => {
    const { link, sockets, events, block } = setup();
    link.start();
    sockets[0].hello();
    link.stop();
    expect(sockets[0].closedWith).toBe(1000);
    expect(link.send(block())).toBe(false);
    sockets[0].drop(); // a late close event from the dead socket
    vi.advanceTimersByTime(60_000);
    expect(sockets).toHaveLength(1);
    expect(events).toEqual(['up:fake']);

    // Stopping while waiting to retry cancels the retry.
    const second = setup();
    second.link.start();
    second.sockets[0].drop();
    second.link.stop();
    vi.advanceTimersByTime(60_000);
    expect(second.sockets).toHaveLength(1);
  });

  it('ignores events from a socket it has already replaced', () => {
    const { link, sockets, events, notes } = setup();
    link.start();
    const old = sockets[0];
    const { onmessage } = old;
    old.drop();
    vi.advanceTimersByTime(250);
    sockets[1].hello();
    onmessage?.({ data: '{"type":"note","kind":"on","midi":60,"seq":1}' });
    expect(notes).toEqual([]);
    expect(events).toEqual([expect.stringContaining('not reachable'), 'up:fake']);
    link.stop();
  });

  it('reports an unusable address once and does not retry', () => {
    const events: string[] = [];
    const link = new NoteLink({
      url: 'nonsense',
      createSocket: () => {
        throw new SyntaxError('bad url');
      },
      onUp: () => {},
      onNote: () => {},
      onDown: (message, retrying) => events.push(`${retrying}:${message}`),
    });
    link.start();
    vi.advanceTimersByTime(60_000);
    expect(events).toHaveLength(1);
    expect(events[0]).toMatch(/^false:"nonsense" is not a usable note server address/);
  });
});
