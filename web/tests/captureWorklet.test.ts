/**
 * Runs the real worklet file (public/pmidi-block-worklet.js) in a node vm
 * with stand-ins for the AudioWorkletGlobalScope globals.
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import { describe, expect, it } from 'vitest';

interface Posted {
  message: { samples: Float32Array; frame: number };
  transfer: unknown[];
}

interface Processor {
  process(inputs: Float32Array[][]): boolean;
  port: { onmessage: ((event: { data: unknown }) => void) | null };
}

const SOURCE = readFileSync(
  fileURLToPath(new URL('../public/pmidi-block-worklet.js', import.meta.url)),
  'utf8',
);

function load(blockSize?: number) {
  const posted: Posted[] = [];
  const registered = new Map<string, new (options?: unknown) => Processor>();
  const sandbox = {
    currentFrame: 0,
    Float32Array,
    Math,
    Number,
    AudioWorkletProcessor: class {
      port = {
        onmessage: null,
        postMessage: (message: Posted['message'], transfer: unknown[]) =>
          posted.push({ message, transfer }),
      };
    },
    registerProcessor: (name: string, ctor: new (options?: unknown) => Processor) =>
      registered.set(name, ctor),
  };
  vm.runInNewContext(SOURCE, sandbox);
  const Ctor = registered.get('pmidi-block');
  if (!Ctor) throw new Error('worklet did not register "pmidi-block"');
  const processor = new Ctor(blockSize === undefined ? undefined : { processorOptions: { blockSize } });
  /** Feed one render quantum the way the audio thread would. */
  const render = (channel: Float32Array | null): boolean => {
    const alive = processor.process(channel ? [[channel]] : [[]]);
    sandbox.currentFrame += channel ? channel.length : 128;
    return alive;
  };
  return { sandbox, processor, posted, render };
}

function quantum(startFrame: number, length = 128): Float32Array {
  return Float32Array.from({ length }, (_, i) => startFrame + i);
}

describe('pmidi-block worklet', () => {
  it('posts exactly 512-sample chunks, each stamped with its first frame', () => {
    const { posted, render, sandbox } = load();
    sandbox.currentFrame = 4096;
    for (let i = 0; i < 9; i++) expect(render(quantum(4096 + i * 128))).toBe(true);
    expect(posted).toHaveLength(2);
    expect(posted.map((p) => p.message.frame)).toEqual([4096, 4608]);
    for (const { message } of posted) {
      expect(message.samples).toHaveLength(512);
      expect([...message.samples]).toEqual([...quantum(message.frame, 512)]);
    }
  });

  it('transfers the buffer and never reuses one it has posted', () => {
    const { posted, render } = load();
    for (let i = 0; i < 12; i++) render(quantum(i * 128));
    expect(posted).toHaveLength(3);
    for (const { message, transfer } of posted) expect(transfer).toEqual([message.samples.buffer]);
    expect(new Set(posted.map((p) => p.message.samples.buffer)).size).toBe(3);
    // Still intact after later quanta were written.
    expect(posted[0].message.samples[5]).toBe(5);
  });

  it('honours processorOptions.blockSize and render quanta that straddle chunks', () => {
    const { posted, render } = load(300);
    for (let i = 0; i < 5; i++) render(quantum(i * 128));
    expect(posted.map((p) => p.message.frame)).toEqual([0, 300]);
    expect([...posted[1].message.samples]).toEqual([...quantum(300, 300)]);
  });

  it('copes with a render quantum that is not 128 frames', () => {
    const { posted, render } = load(512);
    for (let i = 0; i < 4; i++) render(quantum(i * 256, 256));
    expect(posted.map((p) => p.message.frame)).toEqual([0, 512]);
  });

  it('counts a disconnected input as silence so chunk timing continues', () => {
    const { posted, render } = load();
    render(quantum(0));
    for (let i = 0; i < 4; i++) render(null);
    render(quantum(640));
    expect(posted).toHaveLength(1);
    const { samples, frame } = posted[0].message;
    expect(frame).toBe(0);
    expect([...samples.subarray(0, 128)]).toEqual([...quantum(0)]);
    expect([...samples.subarray(128)].every((v) => v === 0)).toBe(true);
  });

  it('ends when told to stop', () => {
    const { processor, posted, render } = load();
    processor.port.onmessage?.({ data: 'stop' });
    expect(render(quantum(0))).toBe(false);
    expect(posted).toHaveLength(0);
  });
});
