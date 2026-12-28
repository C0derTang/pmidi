/**
 * finalizeMp4 against a small fragmented MP4 built here to the shape Chrome's
 * MediaRecorder writes (version 1 boxes, default-base-is-moof, one trun per
 * track per fragment). Real recordings are checked with ffprobe in
 * e2e/record.spec.ts.
 */

import { describe, expect, it } from 'vitest';
import { AAC_PRIMING_SAMPLES, finalizeMp4 } from '../src/record/mp4';

// ------------------------------------------------------------ building

type Part = Uint8Array | number[];

function bytes(...parts: Part[]): Uint8Array {
  const flat: number[] = [];
  for (const part of parts) flat.push(...part);
  return Uint8Array.from(flat);
}

function u32(value: number): number[] {
  return [(value >>> 24) & 255, (value >>> 16) & 255, (value >>> 8) & 255, value & 255];
}

function u64(value: number): number[] {
  return [...u32(Math.floor(value / 2 ** 32)), ...u32(value % 2 ** 32)];
}

function ascii(text: string): number[] {
  return [...text].map((c) => c.charCodeAt(0));
}

function box(type: string, ...contents: Part[]): Uint8Array {
  const body = bytes(...contents);
  return bytes(u32(body.length + 8), ascii(type), body);
}

function full(type: string, version: number, flags: number, ...contents: Part[]): Uint8Array {
  return box(type, u32(version * 2 ** 24 + flags), ...contents);
}

const MOVIE_TIMESCALE = 1000;
const VIDEO = { id: 1, timescale: 30000, handler: 'vide', format: 'avc1' };
const AUDIO = { id: 2, timescale: 48000, handler: 'soun', format: 'mp4a' };

function trak(track: typeof VIDEO): Uint8Array {
  const zeros = (n: number): number[] => new Array<number>(n).fill(0);
  return box(
    'trak',
    // version 1: creation, modification, id, reserved, duration (Chrome writes a wrong one)
    full('tkhd', 1, 3, u64(7), u64(7), u32(track.id), u32(0), u64(1700), zeros(60)),
    box(
      'mdia',
      full('mdhd', 1, 0, u64(7), u64(7), u32(track.timescale), u64(1700), [0x55, 0xc4, 0, 0]),
      full('hdlr', 0, 0, u32(0), ascii(track.handler), zeros(12), [0]),
      box(
        'minf',
        box('dinf', full('dref', 0, 0, u32(0))),
        box(
          'stbl',
          full('stsc', 0, 0, u32(0)),
          full('stts', 0, 0, u32(0)),
          full('stsz', 0, 0, u32(0), u32(0)),
          full('stco', 0, 0, u32(0)),
          full('stsd', 0, 0, u32(1), box(track.format, zeros(20), ascii('codec-config'))),
        ),
      ),
    ),
  );
}

function moov(): Uint8Array {
  return box(
    'moov',
    full('mvhd', 1, 0, u64(7), u64(7), u32(MOVIE_TIMESCALE), u64(0), new Array<number>(80).fill(0)),
    trak(VIDEO),
    trak(AUDIO),
    box(
      'mvex',
      full('trex', 0, 0, u32(VIDEO.id), u32(1), u32(0), u32(0), u32(0)),
      full('trex', 0, 0, u32(AUDIO.id), u32(1), u32(0), u32(0), u32(0)),
    ),
  );
}

interface Sample {
  duration: number;
  size: number;
}

interface FragmentTrack {
  id: number;
  startTime: number;
  samples: Sample[];
}

const KEYFRAME_FLAGS = 0x02000000;
const DELTA_FLAGS = 0x01010000; // depends on others, not a sync sample

/** One moof + mdat. Each sample's bytes are filled with `fill(trackId, index)`. */
function fragment(
  sequence: number,
  tracks: FragmentTrack[],
  fill: (trackId: number, index: number) => number,
  counters: Map<number, number>,
): Uint8Array {
  const build = (dataOffsets: number[]): Uint8Array =>
    box(
      'moof',
      full('mfhd', 0, 0, u32(sequence)),
      ...tracks.map((track, i) =>
        box(
          'traf',
          // default-base-is-moof + default-sample-flags
          full('tfhd', 0, 0x020020, u32(track.id), u32(track.id === VIDEO.id ? DELTA_FLAGS : KEYFRAME_FLAGS)),
          full('tfdt', 1, 0, u64(track.startTime)),
          // data-offset, first-sample-flags, sample-duration, sample-size
          full(
            'trun',
            1,
            0x000305,
            u32(track.samples.length),
            u32(dataOffsets[i]),
            u32(KEYFRAME_FLAGS),
            ...track.samples.map((sample) => [...u32(sample.duration), ...u32(sample.size)]),
          ),
        ),
      ),
    );
  const moofSize = build(tracks.map(() => 0)).length;
  const offsets: number[] = [];
  let at = moofSize + 8;
  const data: number[] = [];
  for (const track of tracks) {
    offsets.push(at);
    for (const sample of track.samples) {
      const index = counters.get(track.id) ?? 0;
      counters.set(track.id, index + 1);
      for (let i = 0; i < sample.size; i++) data.push(fill(track.id, index));
      at += sample.size;
    }
  }
  return bytes(build(offsets), box('mdat', data));
}

interface Recording {
  file: Uint8Array;
  video: Sample[];
  audio: Sample[];
}

/** Three fragments: 4 video frames (the first a keyframe) and 5 audio frames each. */
function recording(): Recording {
  const fill = (trackId: number, index: number): number => (trackId === VIDEO.id ? 0x40 : 0x80) + index;
  const counters = new Map<number, number>();
  const video: Sample[] = [];
  const audio: Sample[] = [];
  const parts: Uint8Array[] = [box('ftyp', ascii('isom'), u32(0x200), ascii('isomiso6iso2avc1mp41')), moov()];
  for (let f = 0; f < 3; f++) {
    const v: Sample[] = [];
    const a: Sample[] = [];
    // Frame times as a canvas gives them: not quite even.
    for (let i = 0; i < 4; i++) v.push({ duration: 1000 + ((f * 4 + i) % 3), size: 5 + i + f });
    for (let i = 0; i < 5; i++) a.push({ duration: 1024, size: 3 + ((f + i) % 2) });
    const sum = (samples: Sample[]): number => samples.reduce((total, s) => total + s.duration, 0);
    parts.push(
      fragment(
        f + 1,
        [
          { id: VIDEO.id, startTime: sum(video), samples: v },
          { id: AUDIO.id, startTime: sum(audio), samples: a },
        ],
        fill,
        counters,
      ),
    );
    video.push(...v);
    audio.push(...a);
  }
  return { file: bytes(...parts), video, audio };
}

// ------------------------------------------------------------- reading

interface Found {
  type: string;
  start: number;
  size: number;
}

function boxesIn(data: Uint8Array, start: number, end: number): Found[] {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const out: Found[] = [];
  let at = start;
  while (at + 8 <= end) {
    const size = view.getUint32(at);
    if (size < 8) throw new Error(`bad box size ${size} at ${at}`);
    out.push({ type: String.fromCharCode(...data.subarray(at + 4, at + 8)), start: at, size });
    at += size;
  }
  expect(at).toBe(end);
  return out;
}

function find(data: Uint8Array, path: string[], from?: Found, nth = 0): Found {
  let list = from ? boxesIn(data, from.start + 8, from.start + from.size) : boxesIn(data, 0, data.length);
  let found: Found | undefined;
  path.forEach((type, depth) => {
    if (found) list = boxesIn(data, found.start + 8, found.start + found.size);
    const matches = list.filter((b) => b.type === type);
    found = matches[depth === 0 ? nth : 0];
    if (!found) throw new Error(`no ${type}`);
  });
  return found as unknown as Found;
}

function words(data: Uint8Array, at: Found, skip = 12): number[] {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const out: number[] = [];
  for (let p = at.start + skip; p + 4 <= at.start + at.size; p += 4) out.push(view.getUint32(p));
  return out;
}

async function finalized(file: Uint8Array): Promise<Uint8Array> {
  const out = await finalizeMp4(new Blob([file as Uint8Array<ArrayBuffer>], { type: 'video/mp4' }));
  expect(out.type).toBe('video/mp4');
  return new Uint8Array(await out.arrayBuffer());
}

/** Offsets of every sample of a track, worked out from its stsc and stco. */
function sampleOffsets(data: Uint8Array, stbl: Found, sizes: number[]): number[] {
  const stsc = words(data, find(data, ['stsc'], stbl)).slice(1);
  const stco = words(data, find(data, ['stco'], stbl)).slice(1);
  const perChunk = (chunk: number): number => {
    let samples = 0;
    for (let i = 0; i < stsc.length; i += 3) if (stsc[i] <= chunk) samples = stsc[i + 1];
    return samples;
  };
  const offsets: number[] = [];
  let sample = 0;
  stco.forEach((offset, i) => {
    let at = offset;
    for (let n = perChunk(i + 1); n > 0; n--) {
      offsets.push(at);
      at += sizes[sample++];
    }
  });
  return offsets;
}

// --------------------------------------------------------------- tests

describe('finalizeMp4', () => {
  it('puts one whole index at the front and neutralises the fragments', async () => {
    const { file } = recording();
    const out = await finalized(file);
    const top = boxesIn(out, 0, out.length).map((b) => b.type);
    expect(top).toEqual(['ftyp', 'moov', 'free', 'mdat', 'free', 'mdat', 'free', 'mdat']);
    const moov = find(out, ['moov']);
    expect(boxesIn(out, moov.start + 8, moov.start + moov.size).map((b) => b.type)).toEqual([
      'mvhd',
      'trak',
      'trak',
    ]);
    // Nothing but the index was changed in size: the media follows unmoved.
    const before = boxesIn(file, 0, file.length);
    const after = boxesIn(out, 0, out.length);
    expect(after.slice(2).map((b) => b.size)).toEqual(before.slice(2).map((b) => b.size));
  });

  it('lists every video frame with its time, size, place and keyframes', async () => {
    const { file, video } = recording();
    const out = await finalized(file);
    const stbl = find(out, ['trak', 'mdia', 'minf', 'stbl'], find(out, ['moov']));
    expect(boxesIn(out, stbl.start + 8, stbl.start + stbl.size).map((b) => b.type)).toEqual([
      'stsd',
      'stts',
      'stss',
      'stsc',
      'stsz',
      'stco',
    ]);

    const stsz = words(out, find(out, ['stsz'], stbl));
    expect(stsz.slice(0, 2)).toEqual([0, video.length]);
    const sizes = stsz.slice(2);
    expect(sizes).toEqual(video.map((s) => s.size));

    // stts: (count, delta) pairs that expand to the frame durations.
    const stts = words(out, find(out, ['stts'], stbl)).slice(1);
    const durations: number[] = [];
    for (let i = 0; i < stts.length; i += 2) for (let n = 0; n < stts[i]; n++) durations.push(stts[i + 1]);
    expect(durations).toEqual(video.map((s) => s.duration));

    expect(words(out, find(out, ['stss'], stbl))).toEqual([3, 1, 5, 9]);

    // Each frame's bytes are where the index says.
    const offsets = sampleOffsets(out, stbl, sizes);
    expect(offsets).toHaveLength(video.length);
    offsets.forEach((offset, i) => {
      const data = out.subarray(offset, offset + sizes[i]);
      expect([...data], `frame ${i}`).toEqual(new Array(sizes[i]).fill(0x40 + i));
    });

    // The codec description is carried over untouched.
    const stsd = find(out, ['stsd'], stbl);
    expect(String.fromCharCode(...out.subarray(stsd.start + 20, stsd.start + 24))).toBe('avc1');
    expect(String.fromCharCode(...out.subarray(stsd.start + stsd.size - 12, stsd.start + stsd.size))).toBe(
      'codec-config',
    );
  });

  it('lists the sound, and skips the AAC lead-in with an edit', async () => {
    const { file, audio } = recording();
    // The test file is far shorter than a real lead-in; use a short one.
    const blob = new Blob([file as Uint8Array<ArrayBuffer>], { type: 'video/mp4' });
    const out = new Uint8Array(await (await finalizeMp4(blob, { aacPrimingSamples: 2000 })).arrayBuffer());
    const trak = find(out, ['trak'], find(out, ['moov']), 1);
    expect(boxesIn(out, trak.start + 8, trak.start + trak.size).map((b) => b.type)).toEqual([
      'tkhd',
      'edts',
      'mdia',
    ]);
    const stbl = find(out, ['mdia', 'minf', 'stbl'], trak);
    // Every audio frame is a sync sample, so there is no stss.
    expect(boxesIn(out, stbl.start + 8, stbl.start + stbl.size).map((b) => b.type)).toEqual([
      'stsd',
      'stts',
      'stsc',
      'stsz',
      'stco',
    ]);
    expect(words(out, find(out, ['stts'], stbl))).toEqual([1, audio.length, 1024]);
    const sizes = words(out, find(out, ['stsz'], stbl)).slice(2);
    sampleOffsets(out, stbl, sizes).forEach((offset, i) => {
      expect(out[offset], `audio frame ${i}`).toBe(0x80 + i);
      expect(out[offset + sizes[i] - 1]).toBe(0x80 + i);
    });

    // One edit: play from sample 2000 for the rest, at normal speed.
    const mediaTicks = audio.length * 1024;
    const playedMs = Math.round(((mediaTicks - 2000) * 1000) / 48000);
    expect(words(out, find(out, ['edts', 'elst'], trak))).toEqual([1, playedMs, 2000, 0x10000]);
  });

  it('writes the true durations', async () => {
    const { file, video, audio } = recording();
    const out = await finalized(file);
    const view = new DataView(out.buffer);
    const moov = find(out, ['moov']);
    const videoTicks = video.reduce((sum, s) => sum + s.duration, 0);
    const audioTicks = audio.reduce((sum, s) => sum + s.duration, 0);
    const videoMs = Math.round(videoTicks / 30);
    const audioMs = Math.round(((audioTicks - AAC_PRIMING_SAMPLES) * 1000) / 48000);

    const mvhd = find(out, ['mvhd'], moov);
    expect(view.getUint32(mvhd.start + 28)).toBe(MOVIE_TIMESCALE);
    expect(view.getUint32(mvhd.start + 36)).toBe(Math.max(videoMs, audioMs));

    const tracks = [0, 1].map((n) => find(out, ['trak'], moov, n));
    expect(view.getUint32(find(out, ['tkhd'], tracks[0]).start + 40)).toBe(videoMs);
    expect(view.getUint32(find(out, ['tkhd'], tracks[1]).start + 40)).toBe(audioMs);
    expect(view.getUint32(find(out, ['mdia', 'mdhd'], tracks[0]).start + 36)).toBe(videoTicks);
    expect(view.getUint32(find(out, ['mdia', 'mdhd'], tracks[1]).start + 36)).toBe(audioTicks);
  });

  it('keeps a gap between fragments as a longer frame', async () => {
    // The second fragment starts 5000 ticks after the first one ended.
    const counters = new Map<number, number>();
    const fill = (): number => 1;
    const one = (startTime: number, sequence: number): Uint8Array =>
      fragment(
        sequence,
        [{ id: VIDEO.id, startTime, samples: [{ duration: 1000, size: 4 }, { duration: 1000, size: 4 }] }],
        fill,
        counters,
      );
    const file = bytes(box('ftyp', ascii('isom'), u32(0)), moov(), one(0, 1), one(7000, 2));
    const out = await finalized(file);
    const moovBox = find(out, ['moov']);
    // The track that recorded nothing is left out.
    expect(boxesIn(out, moovBox.start + 8, moovBox.start + moovBox.size).map((b) => b.type)).toEqual([
      'mvhd',
      'trak',
    ]);
    const stbl = find(out, ['trak', 'mdia', 'minf', 'stbl'], moovBox);
    expect(words(out, find(out, ['stts'], stbl))).toEqual([3, 1, 1000, 1, 6000, 2, 1000]);
  });

  it('copes with a recording cut off in the middle of a fragment', async () => {
    const { file, video } = recording();
    // Lose the last 12 bytes: the tail of the last fragment's audio.
    const out = await finalized(file.slice(0, file.length - 12));
    expect(out.length).toBeGreaterThan(0);
    // The last mdat now ends with the file.
    expect(boxesIn(out, 0, out.length).pop()?.type).toBe('mdat');
    const moov = find(out, ['moov']);
    const videoStbl = find(out, ['mdia', 'minf', 'stbl'], find(out, ['trak'], moov, 0));
    const audioStbl = find(out, ['mdia', 'minf', 'stbl'], find(out, ['trak'], moov, 1));
    expect(words(out, find(out, ['stsz'], videoStbl))[1]).toBe(video.length);
    const kept = words(out, find(out, ['stsz'], audioStbl))[1];
    expect(kept).toBeGreaterThanOrEqual(10);
    expect(kept).toBeLessThan(15);
  });

  it('refuses what is not a fragmented recording, leaving the input alone', async () => {
    const blobOf = (data: Uint8Array): Blob => new Blob([data as Uint8Array<ArrayBuffer>]);
    await expect(finalizeMp4(blobOf(new Uint8Array(0)))).rejects.toThrow(/MP4/);
    await expect(finalizeMp4(blobOf(bytes(ascii('not an mp4 file at all'))))).rejects.toThrow(/MP4/);
    // A header and nothing else: stop was pressed before anything was written.
    await expect(finalizeMp4(blobOf(bytes(box('ftyp', ascii('isom')), moov())))).rejects.toThrow(
      /nothing was recorded/,
    );
    // Already an ordinary file (no mvex).
    const { file } = recording();
    const once = await finalized(file);
    await expect(finalizeMp4(blobOf(once))).rejects.toThrow(/MP4/);
  });
});
