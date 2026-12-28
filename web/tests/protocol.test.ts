import { describe, expect, it } from 'vitest';
import { BLOCK, BLOCK_BYTES, BLOCK_MS, encodeBlock, noteName, parseServerMessage } from '../src/protocol';

describe('protocol', () => {
  it('packs a block as uint32 seq + float32 samples, little-endian', () => {
    const samples = new Float32Array(BLOCK);
    samples[0] = 0.5;
    samples[BLOCK - 1] = -0.25;
    const buffer = encodeBlock(0x01020304, samples);
    expect(buffer.byteLength).toBe(BLOCK_BYTES);
    const view = new DataView(buffer);
    expect(view.getUint32(0, true)).toBe(0x01020304);
    expect(new Uint8Array(buffer, 0, 4)).toEqual(new Uint8Array([4, 3, 2, 1]));
    expect(view.getFloat32(4, true)).toBe(0.5);
    expect(view.getFloat32(BLOCK_BYTES - 4, true)).toBe(-0.25);
  });

  it('rejects blocks of the wrong length', () => {
    expect(() => encodeBlock(0, new Float32Array(BLOCK - 1))).toThrow();
  });

  it('parses hello and note messages', () => {
    expect(
      parseServerMessage('{"type":"hello","sampleRate":16000,"block":512,"detector":"fake"}'),
    ).toEqual({ type: 'hello', sampleRate: 16000, block: 512, detector: 'fake', pedal: null, refine: null });
    expect(
      parseServerMessage(
        '{"type":"hello","sampleRate":16000,"block":512,"detector":"fake","pedal":"p"}',
      ),
    ).toMatchObject({ pedal: 'p' });
    expect(parseServerMessage('{"type":"pedal","kind":"on","seq":3}')).toEqual({
      type: 'pedal',
      kind: 'on',
      seq: 3,
    });
    expect(parseServerMessage('{"type":"pedal","kind":"down","seq":3}')).toBeNull();
    expect(parseServerMessage('{"type":"note","kind":"on","midi":60,"seq":7}')).toEqual({
      type: 'note',
      kind: 'on',
      midi: 60,
      seq: 7,
    });
  });

  it('parses the refiner name in hello and retract messages', () => {
    expect(
      parseServerMessage(
        '{"type":"hello","sampleRate":16000,"block":512,"detector":"d","pedal":null,"refine":"kong"}',
      ),
    ).toMatchObject({ pedal: null, refine: 'kong' });
    expect(
      parseServerMessage('{"type":"hello","sampleRate":16000,"block":512,"detector":"d","refine":null}'),
    ).toMatchObject({ refine: null });
    expect(parseServerMessage('{"type":"retract","midi":60,"seq":7}')).toEqual({
      type: 'retract',
      midi: 60,
      seq: 7,
    });
    expect(parseServerMessage('{"type":"retract","midi":60}')).toBeNull();
    expect(parseServerMessage('{"type":"retract","midi":10,"seq":7}')).toBeNull();
    expect(parseServerMessage('{"type":"retract","midi":60,"seq":-1}')).toBeNull();
    expect(parseServerMessage('{"type":"retract","midi":60,"seq":1.5}')).toBeNull();
  });

  it('returns null for malformed or out-of-range messages', () => {
    expect(parseServerMessage('not json')).toBeNull();
    expect(parseServerMessage('null')).toBeNull();
    expect(parseServerMessage('{"type":"note","kind":"held","midi":60,"seq":1}')).toBeNull();
    expect(parseServerMessage('{"type":"note","kind":"on","midi":20,"seq":1}')).toBeNull();
    expect(parseServerMessage('{"type":"note","kind":"on","midi":60.5,"seq":1}')).toBeNull();
    expect(parseServerMessage('{"type":"other"}')).toBeNull();
  });

  it('has 32 ms blocks and names notes', () => {
    expect(BLOCK_MS).toBe(32);
    expect(noteName(21)).toBe('A0');
    expect(noteName(60)).toBe('C4');
    expect(noteName(61)).toBe('C#4');
    expect(noteName(108)).toBe('C8');
  });
});

it('accepts a prediction only for the next sequence, including wraparound', () => {
  const event = { type: 'note', kind: 'on', midi: 60, seq: 0, decisionSeq: 0xffffffff, early: true };
  expect(parseServerMessage(JSON.stringify(event))).toEqual(event);
  expect(parseServerMessage(JSON.stringify({ ...event, kind: 'off' }))).toBeNull();
  expect(parseServerMessage(JSON.stringify({ ...event, seq: 1 }))).toBeNull();
  expect(parseServerMessage(JSON.stringify({ ...event, decisionSeq: undefined }))).toBeNull();
});
