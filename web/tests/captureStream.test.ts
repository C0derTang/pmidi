import { afterEach, describe, expect, it, vi } from 'vitest';
import { createAudioStream } from '../src/capture/audioStream';
import { BLOCK, BLOCK_MS, SAMPLE_RATE, type NoteEvent, type PedalEvent } from '../src/protocol';

class Track extends EventTarget {
  readyState = 'live';
  getSettings() {
    return { latency: 0 };
  }

  stream(): MediaStream {
    return { getAudioTracks: () => [this] } as unknown as MediaStream;
  }
}

class Socket {
  readyState = 1;
  bufferedAmount = 0;
  onmessage?: (event: { data: string }) => void;
  send = vi.fn();
  close = vi.fn();

  receive(message: object) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }

  hello(detector = 'online_amt') {
    this.receive({ type: 'hello', sampleRate: SAMPLE_RATE, block: BLOCK, detector, pedal: 'pedal' });
  }
}

class Worklet {
  port = {
    onmessage: null as ((event: { data: { samples: Float32Array; frame: number } }) => void) | null,
    postMessage: vi.fn(),
  };
  connect = (out: unknown) => out;
  disconnect = vi.fn();

  push(seq: number, level: number) {
    const samples = new Float32Array(BLOCK).fill(level);
    this.port.onmessage?.({ data: { samples, frame: seq * BLOCK } });
  }
}

async function setup(file = false, detector = 'online_amt', initialRenderTime = 0) {
  vi.useFakeTimers();
  const sockets: Socket[] = [];
  const worklets: Worklet[] = [];
  const events: NoteEvent[] = [];
  const pedal: PedalEvent[] = [];
  vi.stubGlobal('window', new EventTarget());
  vi.stubGlobal('location', { search: '', hostname: 'localhost' });
  vi.stubGlobal('AudioContext', class {
    sampleRate = SAMPLE_RATE;
    state = 'running';
    currentTime = initialRenderTime;
    audioWorklet = { addModule: async () => {} };
    createGain = () => ({ gain: {}, connect: vi.fn(), disconnect: vi.fn() });
    createMediaStreamSource = () => ({ connect: vi.fn(), disconnect: vi.fn() });
    close = async () => {};
  });
  vi.stubGlobal('AudioWorkletNode', class extends Worklet {
    constructor() {
      super();
      worklets.push(this);
    }
  });
  vi.stubGlobal('WebSocket', class extends Socket {
    constructor() {
      super();
      sockets.push(this);
    }
  });
  const audio = createAudioStream({
    serverUrl: 'ws://localhost:8765/ws',
    onNote: (event) => events.push(event),
    onPedal: (event) => pedal.push(event),
  });
  const track = new Track();
  await audio.start(track.stream(), file);
  const socket = sockets[0];
  socket.hello(detector);
  function block(seq: number, level = 0.05) {
    vi.advanceTimersByTime(BLOCK_MS);
    worklets.at(-1)!.push(seq, level);
  }
  return { audio, sockets, socket, track, block, events, pedal, worklets };
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('stream timing and discontinuities', () => {
  it('uses the rendered audio position even when the first worklet messages are queued', async () => {
    const { audio, socket, worklets, events } = await setup(false, 'fake', 0.32);
    vi.advanceTimersByTime(320);
    for (let i = 0; i < 10; i++) worklets[0].push(i, 0.1);
    socket.receive({ type: 'note', kind: 'on', midi: 60, seq: 0 });
    socket.receive({ type: 'note', kind: 'off', midi: 60, seq: 9 });
    expect(events.map((e) => e.timeMs)).toEqual([0, 288]);
    audio.stop();
  });

  it('keeps the first two chunks one block apart across a skipped startup quantum', async () => {
    const { audio, socket, worklets, events } = await setup(false, 'fake', 0.04);
    vi.advanceTimersByTime(40);
    worklets[0].push(0, 0.1);
    vi.advanceTimersByTime(32);
    worklets[0].push(1.25, 0.1); // First chunk spanned five 128-frame quanta.
    socket.receive({ type: 'note', kind: 'on', midi: 60, seq: 0 });
    socket.receive({ type: 'note', kind: 'off', midi: 60, seq: 1 });
    expect(events.map((e) => e.timeMs)).toEqual([8, 40]);
    audio.stop();
  });

  it('tests the strike against the sound at its source, even for staccato and late corrections', async () => {
    const { audio, socket, block, events, pedal } = await setup();
    for (let i = 0; i < 20; i++) block(i, i === 15 || i === 16 ? 0.1 : 0);
    socket.receive({ type: 'note', kind: 'on', midi: 60, seq: 19 });
    expect(events).toEqual([{ kind: 'on', midi: 60, timeMs: 488 }]);
    block(20, 0);
    socket.receive({ type: 'note', kind: 'off', midi: 60, seq: 20 });
    socket.receive({ type: 'pedal', kind: 'on', seq: 16 });
    expect(events[1].timeMs).toBe(520);
    expect(pedal[0].timeMs).toBe(512);
    for (let i = 21; i <= 60; i++) block(i, 0);
    vi.advanceTimersByTime(3);
    socket.receive({ type: 'retract', midi: 60, seq: 19 });
    expect(events[2]).toEqual({ kind: 'retract', midi: 60, timeMs: 488 });
    socket.receive({ type: 'note', kind: 'on', midi: 61, seq: 19, decisionSeq: 60 });
    expect(events[3]).toMatchObject({ kind: 'on', midi: 61, timeMs: 488, historical: true });
    expect(audio.status().lastRoundTripMs).toBe(3);
    audio.stop();
  });

  it('keeps a preview tied to the upcoming block for retraction', async () => {
    const { audio, socket, block, events } = await setup();
    for (let i = 0; i < 10; i++) block(i);
    vi.advanceTimersByTime(10);
    socket.receive({ type: 'note', kind: 'on', midi: 64, seq: 10, early: true, decisionSeq: 9 });
    expect(events[0]).toEqual({ kind: 'on', midi: 64, timeMs: 200, early: true });
    expect(audio.status().lastRoundTripMs).toBe(10);
    block(10);
    socket.receive({ type: 'retract', midi: 64, seq: 10 });
    expect(events[1]).toEqual({ kind: 'retract', midi: 64, timeMs: 200 });
    audio.stop();
  });

  it('leaves scripted notes on their original block times', async () => {
    const { audio, socket, block, events } = await setup(false, 'fake');
    block(0);
    socket.receive({ type: 'note', kind: 'on', midi: 60, seq: 0 });
    expect(events[0].timeMs).toBe(0);
    audio.stop();
  });

  it('drains normal file EOF without a mic failure and stops after the tail', async () => {
    const { audio, track, block, socket, events } = await setup(true);
    for (let i = 0; i < 8; i++) block(i);
    track.dispatchEvent(new Event('ended'));
    expect(audio.status().state).toBe('streaming');
    block(8, 0);
    socket.receive({ type: 'note', kind: 'on', midi: 60, seq: 8 });
    expect(events).toHaveLength(1);
    vi.advanceTimersByTime(5100);
    expect(audio.status().state).toBe('idle');
    expect(events[1].kind).toBe('off');
  });

  it('replaces the online detector when switching sources, ignoring stale corrections', async () => {
    const { audio, track, block, socket, sockets, events, pedal } = await setup();
    for (let i = 0; i < 8; i++) block(i);
    socket.receive({ type: 'note', kind: 'on', midi: 60, seq: 7 });
    socket.receive({ type: 'pedal', kind: 'on', seq: 5 });
    const late = socket.onmessage;
    track.dispatchEvent(new Event('ended'));
    expect(audio.status().error).toContain('microphone stopped');
    await audio.start(new Track().stream());
    expect(socket.close).toHaveBeenCalled();
    expect(sockets).toHaveLength(2);
    sockets[1].hello();
    expect(audio.status().state).toBe('streaming');
    late?.({ data: JSON.stringify({ type: 'retract', midi: 60, seq: 7 }) });
    expect(events.map((e) => e.kind)).toEqual(['on', 'off']);
    expect(pedal.map((e) => e.kind)).toEqual(['on', 'off']);
    audio.stop();
  });

  it('restarts after missing substantial audio or dropping a block under backpressure', async () => {
    const { audio, socket, sockets, block } = await setup();
    block(0);
    block(1);
    block(12);
    expect(socket.close).toHaveBeenCalled();
    vi.advanceTimersByTime(300);
    sockets[1].hello();
    sockets[1].bufferedAmount = 1_000_000;
    block(13);
    expect(sockets[1].close).toHaveBeenCalled();
    audio.stop();
  });

  it('interrupts stale live inference without mistaking a recent correction for a backlog', async () => {
    const { audio, socket, block, events } = await setup();
    for (let i = 0; i <= 50; i++) block(i);
    socket.receive({ type: 'note', kind: 'on', midi: 64, seq: 10, decisionSeq: 50 });
    expect(events[0].timeMs).toBe(200);
    expect(socket.close).not.toHaveBeenCalled();
    socket.receive({ type: 'note', kind: 'on', midi: 60, seq: 12, decisionSeq: 12 });
    expect(socket.close).toHaveBeenCalled();
    expect(events[1]).toMatchObject({ midi: 64, kind: 'off' });
    expect(events).toHaveLength(2);
    audio.stop();
  });
});
