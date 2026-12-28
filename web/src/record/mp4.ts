/**
 * Turns the MP4 that Chrome's MediaRecorder writes into an ordinary one.
 *
 * MediaRecorder cannot go back and fill in an index when it finishes, so it
 * writes a "fragmented" file: a header that says the film has no length,
 * then a small index (`moof`) in front of each few seconds of pictures and
 * sound (`mdat`). Such a file plays, but players have to hunt through it to
 * learn how long it is or to jump to a moment, and some do neither.
 *
 * `finalizeMp4` reads those small indexes and writes one whole index (`moov`
 * with full sample tables and the true duration) at the front, which is what
 * every player expects. The pictures and sound are not touched or copied:
 * the result is a Blob made of the new index followed by slices of the
 * original, so a long recording costs no extra memory.
 *
 * It also marks the AAC encoder's lead-in to be skipped (an edit list, as
 * other MP4 writers do). Without that the sound plays about 44 ms late
 * against the picture.
 *
 * For imports, `preferStereoTrack` uses the same box reader to select
 * stereo audio in the original movie without moving the media data.
 *
 * The recording finalizer only handles what MediaRecorder produces (one `moov`, then
 * `moof`/`mdat` pairs, each track's samples in one piece per fragment).
 * Anything else throws, and the caller keeps the file as it was recorded.
 */

import { smoothVideoTimes } from './cadence';

/**
 * Samples of lead-in that Apple's AAC encoder (the one Chrome uses on a Mac)
 * puts before the real sound.
 */
export const AAC_PRIMING_SAMPLES = 2112;

export interface FinalizeMp4Options {
  /** Samples to skip at the start of an AAC track. Default `AAC_PRIMING_SAMPLES`. */
  aacPrimingSamples?: number;
  /** Target capture rate for smoothing display jitter in a canvas recording. */
  videoFps?: number;
}

interface Box {
  type: string;
  /** Offset of the box's first byte (its size field). */
  start: number;
  size: number;
  /** Bytes of size and type before the contents. */
  header: number;
}

class Mp4Error extends Error {}

function fail(message: string): never {
  throw new Mp4Error(`MP4: ${message}`);
}

// ------------------------------------------------------------------ reading

function typeAt(bytes: Uint8Array, offset: number): string {
  return String.fromCharCode(
    bytes[offset],
    bytes[offset + 1],
    bytes[offset + 2],
    bytes[offset + 3],
  );
}

function viewOf(bytes: Uint8Array): DataView {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

function u64(view: DataView, offset: number): number {
  const value = view.getUint32(offset) * 2 ** 32 + view.getUint32(offset + 4);
  if (!Number.isSafeInteger(value)) fail('a 64-bit number is too large');
  return value;
}

/** Read one box header from `bytes` at `offset`; `base` is where `bytes` sits in the file. */
function boxHeader(bytes: Uint8Array, offset: number, limit: number, base = 0): Box | null {
  if (offset + 8 > limit) return null;
  const view = viewOf(bytes);
  let size = view.getUint32(offset);
  let header = 8;
  if (size === 1) {
    if (offset + 16 > limit) return null;
    size = u64(view, offset + 8);
    header = 16;
  } else if (size === 0) {
    size = limit - offset;
  }
  if (size < header) fail('a box is smaller than its own header');
  return { type: typeAt(bytes, offset + 4), start: base + offset, size, header };
}

/** The boxes directly inside `bytes[start, end)`. Offsets are into `bytes`. */
function children(bytes: Uint8Array, start: number, end: number): Box[] {
  const out: Box[] = [];
  let offset = start;
  while (offset + 8 <= end) {
    const box = boxHeader(bytes, offset, end);
    if (!box || box.start + box.size > end) fail('a box runs past the end of its parent');
    out.push(box);
    offset += box.size;
  }
  return out;
}

function child(bytes: Uint8Array, parent: Box, type: string): Box | undefined {
  return children(bytes, parent.start + parent.header, parent.start + parent.size).find(
    (box) => box.type === type,
  );
}

function needChild(bytes: Uint8Array, parent: Box, type: string): Box {
  return child(bytes, parent, type) ?? fail(`no ${type} inside ${parent.type}`);
}

async function read(blob: Blob, start: number, end: number): Promise<Uint8Array> {
  return new Uint8Array(await blob.slice(start, end).arrayBuffer());
}

/** Top-level boxes, stopping quietly at one cut short by the end of the file. */
async function topLevel(blob: Blob, stopAt?: string): Promise<Box[]> {
  const out: Box[] = [];
  let offset = 0;
  while (offset + 8 <= blob.size) {
    const head = await read(blob, offset, Math.min(offset + 16, blob.size));
    const box = boxHeader(head, 0, head.length, offset);
    if (!box) break;
    // A size of 0 means "to the end of the file".
    if (viewOf(head).getUint32(0) === 0) box.size = blob.size - offset;
    out.push(box);
    if (box.type === stopAt) break;
    offset += box.size;
  }
  return out;
}

/**
 * iPhone spatial recordings can enable APAC and disable their stereo AAC
 * fallback. Chrome may then return a live but silent captureStream track.
 * Give both media elements the same local view with only the stereo track
 * exposed. Padding keeps every sample offset and edit list intact.
 */
export async function preferStereoTrack(file: Blob): Promise<Blob> {
  try {
    const movie = (await topLevel(file, 'moov')).find(box => box.type === 'moov');
    if (!movie || movie.start + movie.size > file.size) return file;
    const bytes = new Uint8Array(await file.slice(movie.start, movie.start + movie.size).arrayBuffer());
    const boxes = children(bytes, movie.header, bytes.length);
    // Fragment indexes can still refer to the other tracks by ID.
    if (boxes.some(box => box.type === 'mvex')) return file;

    const view = viewOf(bytes);
    const audio: Box[] = [];
    let stereo: Box | undefined;
    let spatial = false;
    for (const trak of boxes) {
      if (trak.type !== 'trak') continue;
      const mdia = needChild(bytes, trak, 'mdia');
      const handler = needChild(bytes, mdia, 'hdlr');
      if (typeAt(bytes, handler.start + handler.header + 8) !== 'soun') continue;
      audio.push(trak);
      const table = needChild(bytes, needChild(bytes, mdia, 'minf'), 'stbl');
      const desc = needChild(bytes, table, 'stsd');
      // Skip the full-box flags and entry count to reach the sample entry.
      const [entry] = children(bytes, desc.start + desc.header + 8, desc.start + desc.size);
      if (entry?.type === 'apac') spatial = true;
      if (entry?.type !== 'mp4a' || entry.size < entry.header + 18) continue;
      const channels = view.getUint16(entry.start + entry.header + 16);
      if (channels === 2) stereo ??= trak;
    }
    if (!spatial || !stereo) return file;

    const header = needChild(bytes, stereo, 'tkhd');
    if (header.size < header.header + 4) return file;
    bytes[header.start + header.header + 3] |= 1; // track_enabled
    for (const trak of audio) {
      if (trak !== stereo) view.setUint32(trak.start + 4, 0x66726565); // trak -> free
    }
    return new Blob([file.slice(0, movie.start), bytes, file.slice(movie.start + movie.size)], {
      type: 'video/mp4',
    });
  } catch {
    // Leave unfamiliar containers to the browser's native player.
    return file;
  }
}

// ------------------------------------------------------------------ writing

class Writer {
  private bytes = new Uint8Array(1024);
  private view = new DataView(this.bytes.buffer);
  length = 0;

  private room(extra: number): void {
    if (this.length + extra <= this.bytes.length) return;
    const next = new Uint8Array(Math.max(this.bytes.length * 2, this.length + extra));
    next.set(this.bytes.subarray(0, this.length));
    this.bytes = next;
    this.view = new DataView(next.buffer);
  }

  u8(value: number): void {
    this.room(1);
    this.view.setUint8(this.length, value);
    this.length += 1;
  }

  u16(value: number): void {
    this.room(2);
    this.view.setUint16(this.length, value);
    this.length += 2;
  }

  u32(value: number): void {
    this.room(4);
    this.view.setUint32(this.length, value);
    this.length += 4;
  }

  i32(value: number): void {
    this.room(4);
    this.view.setInt32(this.length, value);
    this.length += 4;
  }

  u64(value: number): void {
    this.u32(Math.floor(value / 2 ** 32));
    this.u32(value % 2 ** 32);
  }

  raw(bytes: Uint8Array): void {
    this.room(bytes.length);
    this.bytes.set(bytes, this.length);
    this.length += bytes.length;
  }

  /** Write a box: its header, then whatever `contents` writes. */
  box(type: string, contents: () => void): void {
    const start = this.length;
    this.u32(0);
    for (let i = 0; i < 4; i++) this.u8(type.charCodeAt(i));
    contents();
    this.view.setUint32(start, this.length - start);
  }

  /** A box that begins with a version byte and 24 bits of flags. */
  fullBox(type: string, version: number, flags: number, contents: () => void): void {
    this.box(type, () => {
      this.u32(version * 2 ** 24 + flags);
      contents();
    });
  }

  result(): Uint8Array<ArrayBuffer> {
    return this.bytes.slice(0, this.length);
  }
}

// ------------------------------------------------------------------- tracks

interface Track {
  id: number;
  /** The track's `trak` box inside the old `moov`. */
  trak: Box;
  /** 'vide' or 'soun'. */
  handler: string;
  /** Sample entry type from `stsd`, such as 'avc1' or 'mp4a'. */
  format: string;
  /** Ticks per second of this track's times. */
  timescale: number;
  hasEdits: boolean;
  defaultDuration: number;
  defaultSize: number;
  defaultFlags: number;
  // One entry per sample, in file order.
  dts: number[];
  duration: number[];
  size: number[];
  sync: boolean[];
  compositionOffset: number[];
  // One entry per run of samples that lie together in the file.
  chunkOffset: number[];
  chunkSamples: number[];
}

const SAMPLE_IS_NON_SYNC = 0x10000;

function readTracks(moovBytes: Uint8Array, moov: Box): Track[] {
  const tracks: Track[] = [];
  for (const trak of children(moovBytes, moov.header, moov.size)) {
    if (trak.type !== 'trak') continue;
    const view = viewOf(moovBytes);
    const tkhd = needChild(moovBytes, trak, 'tkhd');
    const id = view.getUint32(tkhd.start + (moovBytes[tkhd.start + 8] === 1 ? 28 : 20));
    const mdia = needChild(moovBytes, trak, 'mdia');
    const mdhd = needChild(moovBytes, mdia, 'mdhd');
    const timescale = view.getUint32(mdhd.start + (moovBytes[mdhd.start + 8] === 1 ? 28 : 20));
    const hdlr = needChild(moovBytes, mdia, 'hdlr');
    const stbl = needChild(moovBytes, needChild(moovBytes, mdia, 'minf'), 'stbl');
    const stsd = needChild(moovBytes, stbl, 'stsd');
    if (timescale === 0) fail('a track has no timescale');
    tracks.push({
      id,
      trak,
      handler: typeAt(moovBytes, hdlr.start + 16),
      format: stsd.size >= 24 ? typeAt(moovBytes, stsd.start + 20) : '',
      timescale,
      hasEdits: child(moovBytes, trak, 'edts') !== undefined,
      defaultDuration: 0,
      defaultSize: 0,
      defaultFlags: 0,
      dts: [],
      duration: [],
      size: [],
      sync: [],
      compositionOffset: [],
      chunkOffset: [],
      chunkSamples: [],
    });
  }
  const mvex = child(moovBytes, moov, 'mvex');
  if (!mvex) fail('the file is not fragmented');
  for (const trex of children(moovBytes, mvex.start + mvex.header, mvex.start + mvex.size)) {
    if (trex.type !== 'trex') continue;
    const view = viewOf(moovBytes);
    const track = tracks.find((t) => t.id === view.getUint32(trex.start + 12));
    if (!track) continue;
    track.defaultDuration = view.getUint32(trex.start + 20);
    track.defaultSize = view.getUint32(trex.start + 24);
    track.defaultFlags = view.getUint32(trex.start + 28);
  }
  return tracks;
}

/**
 * Add the samples that one `moof` describes. `bytes` is the moof alone;
 * `moof.start` is its place in the file, which data offsets count from.
 */
function readFragment(bytes: Uint8Array, moof: Box, tracks: Track[], fileSize: number): void {
  const view = viewOf(bytes);
  for (const traf of children(bytes, moof.header, moof.size)) {
    if (traf.type !== 'traf') continue;
    const inside = children(bytes, traf.start + traf.header, traf.start + traf.size);
    const tfhd = inside.find((box) => box.type === 'tfhd') ?? fail('no tfhd inside traf');
    const tfhdFlags = view.getUint32(tfhd.start + 8) & 0xffffff;
    const track = tracks.find((t) => t.id === view.getUint32(tfhd.start + 12));
    if (!track) continue;

    let at = tfhd.start + 16;
    let base = moof.start;
    if (tfhdFlags & 0x1) {
      base = u64(view, at);
      at += 8;
    }
    if (tfhdFlags & 0x2) at += 4; // sample description index: always the only one
    let defaultDuration = track.defaultDuration;
    let defaultSize = track.defaultSize;
    let defaultFlags = track.defaultFlags;
    if (tfhdFlags & 0x8) {
      defaultDuration = view.getUint32(at);
      at += 4;
    }
    if (tfhdFlags & 0x10) {
      defaultSize = view.getUint32(at);
      at += 4;
    }
    if (tfhdFlags & 0x20) defaultFlags = view.getUint32(at);

    const tfdt = inside.find((box) => box.type === 'tfdt');
    let dts = track.dts.length
      ? track.dts[track.dts.length - 1] + track.duration[track.duration.length - 1]
      : 0;
    if (tfdt) {
      const wide = bytes[tfdt.start + 8] === 1;
      dts = wide ? u64(view, tfdt.start + 12) : view.getUint32(tfdt.start + 12);
    }

    /** Where the next run's data begins when it does not say. */
    let next = base;
    for (const trun of inside) {
      if (trun.type !== 'trun') continue;
      const version = bytes[trun.start + 8];
      const flags = view.getUint32(trun.start + 8) & 0xffffff;
      const count = view.getUint32(trun.start + 12);
      let p = trun.start + 16;
      let offset = next;
      if (flags & 0x1) {
        offset = base + view.getInt32(p);
        p += 4;
      }
      let firstFlags: number | null = null;
      if (flags & 0x4) {
        firstFlags = view.getUint32(p);
        p += 4;
      }
      const perSample =
        (flags & 0x100 ? 4 : 0) +
        (flags & 0x200 ? 4 : 0) +
        (flags & 0x400 ? 4 : 0) +
        (flags & 0x800 ? 4 : 0);
      if (p + count * perSample > trun.start + trun.size) fail('a trun is cut short');

      const chunkStart = offset;
      let taken = 0;
      for (let i = 0; i < count; i++) {
        let duration = defaultDuration;
        let size = defaultSize;
        let sampleFlags = i === 0 && firstFlags !== null ? firstFlags : defaultFlags;
        let compositionOffset = 0;
        if (flags & 0x100) {
          duration = view.getUint32(p);
          p += 4;
        }
        if (flags & 0x200) {
          size = view.getUint32(p);
          p += 4;
        }
        if (flags & 0x400) {
          sampleFlags = view.getUint32(p);
          p += 4;
        }
        if (flags & 0x800) {
          compositionOffset = version === 0 ? view.getUint32(p) : view.getInt32(p);
          p += 4;
        }
        // The recording was cut off in the middle of this fragment.
        if (offset + size > fileSize) break;
        track.dts.push(dts);
        track.duration.push(duration);
        track.size.push(size);
        track.sync.push((sampleFlags & SAMPLE_IS_NON_SYNC) === 0);
        track.compositionOffset.push(compositionOffset);
        dts += duration;
        offset += size;
        taken++;
      }
      if (taken > 0) {
        track.chunkOffset.push(chunkStart);
        track.chunkSamples.push(taken);
      }
      next = offset;
    }
  }
}

// ---------------------------------------------------------------- the index

/** Pairs of (how many in a row, value) for a list with long runs of equal values. */
function runs(values: number[]): [count: number, value: number][] {
  const out: [number, number][] = [];
  for (const value of values) {
    const last = out[out.length - 1];
    if (last && last[1] === value) last[0]++;
    else out.push([1, value]);
  }
  return out;
}

interface Timing {
  /** Length of the track's samples, in its own timescale. */
  mediaDuration: number;
  /** Ticks at the start of the samples that are not to be played. */
  skip: number;
  /** Silence or blank before the samples begin, in the film's timescale. */
  leadIn: number;
  /** How long the track plays for, in the film's timescale. */
  played: number;
}

function timingOf(track: Track, movieTimescale: number, primingSamples: number): Timing {
  const n = track.dts.length;
  const mediaDuration = track.dts[n - 1] + track.duration[n - 1] - track.dts[0];
  const isAac = track.handler === 'soun' && track.format === 'mp4a';
  const skip = isAac && !track.hasEdits && mediaDuration > primingSamples ? primingSamples : 0;
  const toMovie = movieTimescale / track.timescale;
  return {
    mediaDuration,
    skip,
    leadIn: Math.round(track.dts[0] * toMovie),
    played: Math.round((mediaDuration - skip) * toMovie),
  };
}

/** Tables of the fragmented file that are empty there and written anew here. */
const REPLACED_TABLES = ['stts', 'ctts', 'stss', 'stsc', 'stsz', 'stz2', 'stco', 'co64'];

function writeSampleTable(
  w: Writer,
  old: Uint8Array,
  oldStbl: Box,
  track: Track,
  shift: number,
  wide: boolean,
): void {
  w.box('stbl', () => {
    for (const box of children(old, oldStbl.start + oldStbl.header, oldStbl.start + oldStbl.size)) {
      // The rest (the codec description above all) is kept.
      if (REPLACED_TABLES.includes(box.type)) continue;
      w.raw(old.subarray(box.start, box.start + box.size));
    }

    // Time from each sample to the next. Taken from the decode times rather
    // than the stated durations, so that a gap between fragments stays a gap.
    const n = track.dts.length;
    const deltas = track.dts.map((dts, i) =>
      i + 1 < n ? track.dts[i + 1] - dts : track.duration[i],
    );
    if (deltas.some((delta) => delta < 0 || delta > 0xffffffff)) fail('sample times go backwards');
    const timeRuns = runs(deltas);
    w.fullBox('stts', 0, 0, () => {
      w.u32(timeRuns.length);
      for (const [count, delta] of timeRuns) {
        w.u32(count);
        w.u32(delta);
      }
    });

    if (track.compositionOffset.some((offset) => offset !== 0)) {
      const offsetRuns = runs(track.compositionOffset);
      w.fullBox('ctts', 1, 0, () => {
        w.u32(offsetRuns.length);
        for (const [count, offset] of offsetRuns) {
          w.u32(count);
          w.i32(offset);
        }
      });
    }

    if (track.sync.some((sync) => !sync)) {
      const keyframes: number[] = [];
      track.sync.forEach((sync, i) => {
        if (sync) keyframes.push(i + 1);
      });
      w.fullBox('stss', 0, 0, () => {
        w.u32(keyframes.length);
        for (const sample of keyframes) w.u32(sample);
      });
    }

    // Which samples are in which chunk: one entry wherever the number of
    // samples per chunk changes.
    const chunkRuns: [firstChunk: number, samples: number][] = [];
    track.chunkSamples.forEach((samples, i) => {
      const last = chunkRuns[chunkRuns.length - 1];
      if (!last || last[1] !== samples) chunkRuns.push([i + 1, samples]);
    });
    w.fullBox('stsc', 0, 0, () => {
      w.u32(chunkRuns.length);
      for (const [firstChunk, samples] of chunkRuns) {
        w.u32(firstChunk);
        w.u32(samples);
        w.u32(1);
      }
    });

    w.fullBox('stsz', 0, 0, () => {
      w.u32(0);
      w.u32(track.size.length);
      for (const size of track.size) w.u32(size);
    });

    w.fullBox(wide ? 'co64' : 'stco', 0, 0, () => {
      w.u32(track.chunkOffset.length);
      for (const offset of track.chunkOffset) {
        if (wide) w.u64(offset + shift);
        else w.u32(offset + shift);
      }
    });
  });
}

/** Copy a box, replacing the duration field of a tkhd, mdhd or mvhd. */
function writeWithDuration(w: Writer, old: Uint8Array, box: Box, duration: number): void {
  const copy = old.slice(box.start, box.start + box.size);
  const view = viewOf(copy);
  const wide = copy[8] === 1;
  // tkhd has a track id and a reserved word before its duration; the others
  // have a timescale.
  const at = box.type === 'tkhd' ? (wide ? 36 : 28) : wide ? 32 : 24;
  if (wide) {
    view.setUint32(at, Math.floor(duration / 2 ** 32));
    view.setUint32(at + 4, duration % 2 ** 32);
  } else {
    view.setUint32(at, Math.min(duration, 0xffffffff));
  }
  w.raw(copy);
}

function writeTrack(
  w: Writer,
  old: Uint8Array,
  track: Track,
  timing: Timing,
  shift: number,
  wide: boolean,
): void {
  const { trak } = track;
  w.box('trak', () => {
    for (const box of children(old, trak.start + trak.header, trak.start + trak.size)) {
      if (box.type === 'tkhd') {
        writeWithDuration(w, old, box, timing.leadIn + timing.played);
        if (track.hasEdits || (timing.skip === 0 && timing.leadIn === 0)) continue;
        w.box('edts', () => {
          w.fullBox('elst', 0, 0, () => {
            w.u32(timing.leadIn > 0 ? 2 : 1);
            if (timing.leadIn > 0) {
              w.u32(timing.leadIn);
              w.i32(-1); // nothing plays
              w.u32(0x00010000);
            }
            w.u32(timing.played);
            w.i32(timing.skip);
            w.u32(0x00010000); // normal speed
          });
        });
      } else if (box.type === 'mdia') {
        w.box('mdia', () => {
          for (const inMdia of children(old, box.start + box.header, box.start + box.size)) {
            if (inMdia.type === 'mdhd') {
              writeWithDuration(w, old, inMdia, timing.mediaDuration);
            } else if (inMdia.type === 'minf') {
              w.box('minf', () => {
                const end = inMdia.start + inMdia.size;
                for (const inMinf of children(old, inMdia.start + inMdia.header, end)) {
                  if (inMinf.type === 'stbl') writeSampleTable(w, old, inMinf, track, shift, wide);
                  else w.raw(old.subarray(inMinf.start, inMinf.start + inMinf.size));
                }
              });
            } else {
              w.raw(old.subarray(inMdia.start, inMdia.start + inMdia.size));
            }
          }
        });
      } else {
        w.raw(old.subarray(box.start, box.start + box.size));
      }
    }
  });
}

function writeMoov(
  old: Uint8Array,
  moov: Box,
  tracks: Track[],
  primingSamples: number,
  shift: number,
  wide: boolean,
): Uint8Array<ArrayBuffer> {
  const inMoov = children(old, moov.header, moov.size);
  const mvhd = inMoov.find((box) => box.type === 'mvhd') ?? fail('no mvhd');
  const movieTimescale = viewOf(old).getUint32(mvhd.start + (old[mvhd.start + 8] === 1 ? 28 : 20));
  if (movieTimescale === 0) fail('the film has no timescale');
  const timings = new Map(
    tracks.map((track) => [track, timingOf(track, movieTimescale, primingSamples)]),
  );
  let length = 0;
  for (const timing of timings.values()) length = Math.max(length, timing.leadIn + timing.played);

  const w = new Writer();
  w.box('moov', () => {
    for (const box of inMoov) {
      if (box.type === 'mvhd') {
        writeWithDuration(w, old, box, length);
      } else if (box.type === 'trak') {
        const track = tracks.find((t) => t.trak.start === box.start);
        // A track that recorded nothing is left out.
        const timing = track && timings.get(track);
        if (track && timing) writeTrack(w, old, track, timing, shift, wide);
      } else if (box.type !== 'mvex') {
        // mvex is what marks the file as fragmented.
        w.raw(old.subarray(box.start, box.start + box.size));
      }
    }
  });
  return w.result();
}

// --------------------------------------------------------------------- main

/**
 * Rewrite a fragmented MP4 from MediaRecorder as an ordinary one with its
 * index at the front. Throws if the file is not what MediaRecorder writes;
 * `recorded` is never modified.
 */
export async function finalizeMp4(recorded: Blob, options: FinalizeMp4Options = {}): Promise<Blob> {
  const primingSamples = options.aacPrimingSamples ?? AAC_PRIMING_SAMPLES;
  const boxes = await topLevel(recorded);
  const moov = boxes.find((box) => box.type === 'moov') ?? fail('no moov');
  const firstMoof = boxes.find((box) => box.type === 'moof') ?? fail('nothing was recorded');
  if (moov.start > firstMoof.start) fail('the index comes after the recording');

  const moovBytes = await read(recorded, moov.start, moov.start + moov.size);
  // Offsets inside `moovBytes` are relative to the box, so pretend it starts at 0.
  const moovLocal: Box = { ...moov, start: 0 };
  const allTracks = readTracks(moovBytes, moovLocal);

  for (const box of boxes) {
    if (box.type !== 'moof') continue;
    if (box.start + box.size > recorded.size) break; // cut off mid-index
    const bytes = await read(recorded, box.start, box.start + box.size);
    readFragment(bytes, box, allTracks, recorded.size);
  }
  const tracks = allTracks.filter((track) => track.dts.length > 0);
  if (tracks.length === 0) fail('nothing was recorded');
  for (const track of tracks) {
    // Keep the timing of reordered video and non-canvas sources untouched.
    if (options.videoFps && track.handler === 'vide' && track.compositionOffset.every((n) => n === 0)) {
      track.dts = smoothVideoTimes(track.dts, track.timescale / options.videoFps);
    }
  }

  // Everything before the first moof is replaced by the new index, which
  // moves all that follows by `shift` bytes. The size of the index does not
  // depend on the shift, so write it once to measure and once for real.
  const lead = boxes.filter(
    (box) => box.start < firstMoof.start && box.type !== 'moov' && box.type !== 'free',
  );
  const leadSize = lead.reduce((sum, box) => sum + box.size, 0);
  const measured = writeMoov(moovBytes, moovLocal, tracks, primingSamples, 0, true).length;
  const wide = recorded.size + measured + leadSize > 0xffffffff;
  const size = wide
    ? measured
    : writeMoov(moovBytes, moovLocal, tracks, primingSamples, 0, false).length;
  const shift = leadSize + size - firstMoof.start;
  const newMoov = writeMoov(moovBytes, moovLocal, tracks, primingSamples, shift, wide);

  const parts: BlobPart[] = lead.map((box) => recorded.slice(box.start, box.start + box.size));
  parts.push(newMoov);
  // The small indexes are no longer wanted. Relabelling them as free space
  // (rather than cutting them out) leaves the pictures and sound where the
  // new index says they are.
  const free = new Uint8Array([0x66, 0x72, 0x65, 0x65]);
  let from = firstMoof.start;
  for (const box of boxes) {
    if (box.start < firstMoof.start) continue;
    const cutShort = box.start + box.size > recorded.size;
    if (cutShort && box.header === 8 && box.start + 8 <= recorded.size) {
      // The recording ends inside this box: make it say so.
      const size = new Uint8Array(4);
      new DataView(size.buffer).setUint32(0, recorded.size - box.start);
      parts.push(recorded.slice(from, box.start), size);
      from = box.start + 4;
    }
    if (box.type !== 'moof' && box.type !== 'mfra' && box.type !== 'sidx') continue;
    if (box.start + 8 > recorded.size) continue;
    parts.push(recorded.slice(from, box.start + 4), free);
    from = box.start + 8;
  }
  parts.push(recorded.slice(from));
  return new Blob(parts, { type: recorded.type });
}
