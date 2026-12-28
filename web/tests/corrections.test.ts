/**
 * Corrections from the server's second-pass detector, everywhere but the
 * hand check (handsFusion.test.ts): retracted notes, late notes dated a
 * second or two back, and offs dated in the past.
 */

import { describe, expect, it } from 'vitest';
import { createNoteTracker } from '../src/capture/noteTracker';
import { createSilenceGate, SILENCE_HISTORY_MS } from '../src/capture/silence';
import { SeqTimeline } from '../src/capture/timeline';
import { ActiveNotes } from '../src/capture/activeNotes';
import { BLOCK_MS, type NoteEvent } from '../src/protocol';
import {
  FLOATS_PER_BAR,
  LATE_NOTE_MS,
  RETRACT_FADE_MS,
  createBarModel,
  type BarModel,
} from '../src/render/barModel';
import { createParticleField, FLOATS_PER_PARTICLE, type ParticleField } from '../src/render/particles';
import { NUM_KEYS, KEYBOARD_WIDTH_M } from '../src/keyboard/layout';
import type { Calibration } from '../src/keyboard/homography';
import { DEFAULT_RECORD_SETTINGS, MAX_RECORD_DELAY_MS, recordDelayMs } from '../src/record/recorder';

/** How late a correction typically comes, ms. */
const LATE = 1800;

describe('note tracker', () => {
  it('pairs ons and offs as before', () => {
    const notes = createNoteTracker();
    expect(notes.note('on', 60, 10, 1000)).toEqual({ kind: 'on', midi: 60, timeMs: 1000 });
    expect(notes.note('on', 60, 11, 1032)).toBeNull();
    expect(notes.note('off', 60, 20, 1300)).toEqual({ kind: 'off', midi: 60, timeMs: 1300 });
    expect(notes.note('off', 60, 21, 1332)).toBeNull();
    expect(notes.size).toBe(0);
  });

  it('retracts a note still on with the time of its on, and swallows nothing after', () => {
    const notes = createNoteTracker();
    notes.note('on', 60, 10, 1000);
    expect(notes.retract(60, 10)).toEqual({ kind: 'retract', midi: 60, timeMs: 1000 });
    expect(notes.size).toBe(0);
    // A second retract, or a stray off, changes nothing.
    expect(notes.retract(60, 10)).toBeNull();
    expect(notes.note('off', 60, 30, 1500)).toBeNull();
    // The key is free for the next note.
    expect(notes.note('on', 60, 40, 1600)).toEqual({ kind: 'on', midi: 60, timeMs: 1600 });
  });

  it('retracts a note that has already ended', () => {
    const notes = createNoteTracker();
    notes.note('on', 60, 10, 1000);
    notes.note('off', 60, 15, 1160);
    expect(notes.retract(60, 10)).toEqual({ kind: 'retract', midi: 60, timeMs: 1000 });
  });

  it('leaves the note now on alone when an earlier one on the same key is retracted', () => {
    const notes = createNoteTracker();
    notes.note('on', 60, 10, 1000);
    notes.note('off', 60, 15, 1160);
    notes.note('on', 60, 20, 1320);
    expect(notes.retract(60, 10)).toMatchObject({ kind: 'retract', timeMs: 1000 });
    expect(notes.size).toBe(1);
    expect(notes.note('off', 60, 30, 1640)).toEqual({ kind: 'off', midi: 60, timeMs: 1640 });
  });

  it('ignores a retract for an on it never passed on', () => {
    let loud = false;
    const notes = createNoteTracker(() => loud);
    // Left out as silence.
    expect(notes.note('on', 60, 10, 1000)).toBeNull();
    expect(notes.retract(60, 10)).toBeNull();
    loud = true;
    // A second on for a key already on.
    notes.note('on', 62, 11, 1032);
    expect(notes.note('on', 62, 12, 1064)).toBeNull();
    expect(notes.retract(62, 12)).toBeNull();
    expect(notes.size).toBe(1);
    // Never seen at all, or the wrong key.
    expect(notes.retract(70, 999)).toBeNull();
    expect(notes.retract(63, 11)).toBeNull();
    expect(notes.size).toBe(1);
  });

  it('passes a late on dated in the past, and its off dated in the past', () => {
    const notes = createNoteTracker();
    expect(notes.note('on', 64, 5, 1000 - LATE)).toEqual({ kind: 'on', midi: 64, timeMs: 1000 - LATE });
    expect(notes.note('off', 64, 9, 1100 - LATE)).toEqual({ kind: 'off', midi: 64, timeMs: 1100 - LATE });
  });

  it('never dates an off before its own on', () => {
    const notes = createNoteTracker();
    notes.note('on', 64, 50, 2000);
    expect(notes.note('off', 64, 40, 1700)).toEqual({ kind: 'off', midi: 64, timeMs: 2000 });
    notes.note('on', 65, 50, 2000);
    expect(notes.drain(1500)).toEqual([{ kind: 'off', midi: 65, timeMs: 2000 }]);
  });

  it('drains everything on, and can still retract what it drained', () => {
    const notes = createNoteTracker();
    notes.note('on', 60, 1, 100);
    notes.note('on', 48, 2, 132);
    expect(notes.drain(500)).toEqual([
      { kind: 'off', midi: 48, timeMs: 500 },
      { kind: 'off', midi: 60, timeMs: 500 },
    ]);
    expect(notes.size).toBe(0);
    expect(notes.retract(60, 1)).toEqual({ kind: 'retract', midi: 60, timeMs: 100 });
  });

  it('takes an on after its retract, with the same seq, as a new note (refine.split)', () => {
    // on(m, s) … off(m, s2) … retract(m, s) → on(m, s) → off(m, s3 < now) → on(m, s3) → off(m, s4)
    const notes = createNoteTracker();
    const t = (seq: number) => seq * BLOCK_MS;
    const out = [
      notes.note('on', 60, 10, t(10)),
      notes.note('off', 60, 40, t(40)),
      notes.retract(60, 10),
      notes.note('on', 60, 10, t(10)),
      notes.note('off', 60, 25, t(25)),
      notes.note('on', 60, 25, t(25)),
      notes.note('off', 60, 41, t(41)),
    ];
    expect(out).toEqual([
      { kind: 'on', midi: 60, timeMs: t(10) },
      { kind: 'off', midi: 60, timeMs: t(40) },
      { kind: 'retract', midi: 60, timeMs: t(10) },
      { kind: 'on', midi: 60, timeMs: t(10) },
      { kind: 'off', midi: 60, timeMs: t(25) },
      { kind: 'on', midi: 60, timeMs: t(25) },
      { kind: 'off', midi: 60, timeMs: t(41) },
    ]);
    expect(notes.size).toBe(0);
    // The split halves can be retracted in their turn.
    expect(notes.retract(60, 10)).toEqual({ kind: 'retract', midi: 60, timeMs: t(10) });
    expect(notes.retract(60, 25)).toEqual({ kind: 'retract', midi: 60, timeMs: t(25) });
  });

  it('can always retract the note on now, however long it has been held', () => {
    const notes = createNoteTracker();
    notes.note('on', 60, 1, 0);
    notes.note('on', 61, 2, 60_000);
    expect(notes.retract(60, 1)).toEqual({ kind: 'retract', midi: 60, timeMs: 0 });
    expect(notes.size).toBe(1);
  });

  it('forgets notes too old to be retracted, and everything on reset', () => {
    const notes = createNoteTracker();
    notes.note('on', 60, 1, 0);
    notes.note('off', 60, 2, 100);
    notes.note('on', 61, 3, 60_000);
    expect(notes.retract(60, 1)).toBeNull();
    notes.reset();
    expect(notes.size).toBe(0);
    expect(notes.retract(61, 3)).toBeNull();
  });

  it('keeps on/off/retract consistent whatever order things arrive in', () => {
    let state = 7;
    const next = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 2 ** 32;
    };
    const notes = createNoteTracker(() => next() < 0.9);
    const on = new Map<number, number>();
    const ever = new Map<string, number>();
    const problems: string[] = [];
    let seq = 0;
    const check = (event: NoteEvent | null) => {
      if (!event) return;
      if (event.kind === 'on') {
        if (on.has(event.midi)) problems.push(`on for ${event.midi} already on`);
        on.set(event.midi, event.timeMs);
        ever.set(`${event.midi}@${event.timeMs}`, 1);
      } else if (event.kind === 'off') {
        if (!on.has(event.midi)) problems.push(`off for ${event.midi} not on`);
        if (event.timeMs < (on.get(event.midi) ?? -Infinity)) problems.push('off before its on');
        on.delete(event.midi);
      } else {
        const key = `${event.midi}@${event.timeMs}`;
        if (!ever.delete(key)) problems.push(`retract for ${key}, never passed on or retracted twice`);
        if (on.get(event.midi) === event.timeMs) on.delete(event.midi);
      }
    };
    const sent: { midi: number; seq: number }[] = [];
    for (let i = 0; i < 3000; i++) {
      seq++;
      const midi = 60 + Math.floor(next() * 6);
      const roll = next();
      const time = seq * BLOCK_MS - (next() < 0.2 ? LATE : 0);
      if (roll < 0.4) {
        check(notes.note('on', midi, seq, time));
        sent.push({ midi, seq });
      } else if (roll < 0.8) {
        check(notes.note('off', midi, seq, time));
      } else if (roll < 0.97 && sent.length > 0) {
        const pick = sent[Math.floor(next() * sent.length)];
        check(notes.retract(pick.midi, pick.seq));
      } else {
        for (const event of notes.drain(seq * BLOCK_MS)) check(event);
      }
    }
    expect(problems).toEqual([]);
    expect(notes.size).toBe(on.size);
  });
});

describe('active notes with tags', () => {
  it('remembers the tag of the note on and can forget it without an off', () => {
    const active = new ActiveNotes();
    active.apply('on', 60, 7);
    expect(active.tag(60)).toBe(7);
    expect(active.apply('on', 60, 8)).toBe(false);
    expect(active.tag(60)).toBe(7);
    expect(active.remove(60)).toBe(true);
    expect(active.has(60)).toBe(false);
    expect(active.remove(60)).toBe(false);
  });
});

describe('history for late notes', () => {
  it('the block timeline resolves seqs at least five seconds back', () => {
    const timeline = new SeqTimeline();
    expect(timeline.capacity * BLOCK_MS).toBeGreaterThanOrEqual(5000);
    for (let seq = 0; seq < 400; seq++) timeline.record(seq, 1000 + seq * BLOCK_MS + 0.5, null);
    const back = 399 - Math.ceil(5000 / BLOCK_MS);
    expect(timeline.startTime(back, 1e9)).toBe(1000 + back * BLOCK_MS + 0.5);
  });

  it('the silence gate passes a late note from when there was sound', () => {
    const gate = createSilenceGate(-60, 250, BLOCK_MS);
    let t = 0;
    for (; t < 1000; t += BLOCK_MS) gate.block(0.05, t);
    for (; t < 1000 + LATE + 500; t += BLOCK_MS) gate.block(0.0005, t);
    // Dated during the sound, arriving after it.
    expect(gate.allowsOn(800)).toBe(true);
    // Dated during the silence.
    expect(gate.allowsOn(1500)).toBe(false);
    expect(SILENCE_HISTORY_MS).toBeGreaterThanOrEqual(LATE + 2000);
  });
});

const CONFIG = { riseSpeedMps: 0.12, fadeHeightM: 0.55, barDepthM: 0.02 };
const CALIBRATION: Calibration = {
  quad: [
    { x: 100, y: 800 },
    { x: 100 + KEYBOARD_WIDTH_M * 1000, y: 800 },
    { x: 100 + KEYBOARD_WIDTH_M * 1000, y: 950 },
    { x: 100, y: 950 },
  ],
  up: { x: 0, y: -1 },
  videoWidth: 1920,
  videoHeight: 1080,
};

function model(): BarModel {
  const m = createBarModel(CONFIG);
  m.setCalibration(CALIBRATION);
  return m;
}

describe('bars: retracted notes', () => {
  it('fade out live over a moment and are then gone', () => {
    const bars = model();
    bars.noteOn(60, 1000);
    bars.advance(1600);
    bars.retract(60, 1000, 1600);
    expect(bars.snapshot(1600)).toMatchObject([{ midi: 60, alpha: 1 }]);
    const half = bars.snapshot(1600 + RETRACT_FADE_MS / 2);
    expect(half[0].alpha).toBeCloseTo(0.5, 5);
    expect(bars.snapshot(1600 + RETRACT_FADE_MS)).toEqual([]);
    bars.advance(1600 + RETRACT_FADE_MS);
    expect(bars.count()).toBe(0);
  });

  it('are never in the corrected picture, not even for a moment before the retract', () => {
    const bars = model();
    bars.setRetainMs(3000);
    bars.noteOn(60, 1000);
    bars.noteOn(64, 1000);
    bars.advance(2600);
    bars.retract(60, 1000, 2600);
    for (const t of [1000, 1500, 2599, 2600]) {
      expect(bars.snapshot(t, true).map((b) => b.midi), `at ${t}`).toEqual([64]);
    }
  });

  it('end the held note: a later off does nothing and the key is free', () => {
    const bars = model();
    bars.noteOn(60, 1000);
    bars.retract(60, 1000, 1200);
    bars.noteOff(60, 1300);
    bars.noteOn(60, 1400);
    bars.advance(1500);
    const shown = bars.snapshot(1500, true);
    expect(shown).toHaveLength(1);
    expect(shown[0]).toMatchObject({ midi: 60, held: true });
  });

  it('take only the bar whose on time matches, and an ended one too', () => {
    const bars = model();
    bars.noteOn(60, 1000);
    bars.noteOff(60, 1200);
    bars.noteOn(60, 1400);
    bars.advance(2500);
    bars.retract(60, 1000, 2500);
    const shown = bars.snapshot(2500, true);
    expect(shown).toHaveLength(1);
    expect(shown[0].held).toBe(true);
  });

  it('is harmless for a note that was never drawn', () => {
    const bars = model();
    bars.noteOn(60, 1000);
    bars.retract(60, 999, 1100);
    bars.retract(61, 1000, 1100);
    bars.retract(5, 1000, 1100);
    expect(bars.snapshot(1200).map((b) => b.alpha)).toEqual([1]);
  });

  it('pack writes the fade as each bar\'s alpha and skips what has gone', () => {
    const bars = model();
    bars.noteOn(60, 1000);
    bars.noteOn(62, 1000);
    bars.retract(60, 1000, 1500);
    const out = new Float32Array(2 * FLOATS_PER_BAR);
    expect(bars.pack(1500 + RETRACT_FADE_MS / 4, out)).toBe(2);
    expect(out[11]).toBeCloseTo(0.75, 5);
    expect(out[FLOATS_PER_BAR + 11]).toBe(1);
    expect(bars.pack(1500, out, true)).toBe(1);
    expect(out[11]).toBe(1);
  });

  it('take the key light with them', () => {
    const bars = model();
    const light = new Float32Array(NUM_KEYS);
    bars.noteOn(60, 1000);
    bars.retract(60, 1000, 1500);
    bars.keyLight(1500 + RETRACT_FADE_MS / 2, light);
    expect(light[60 - 21]).toBeCloseTo(0.5, 5);
    bars.keyLight(1500, light, true);
    expect(light[60 - 21]).toBe(0);
  });
});

describe('bars: a bar split by the refiner', () => {
  it('allows clock drift on a preview without merging distinct strikes', () => {
    for (const drift of [-6, 6, 32]) {
      const bars = model();
      bars.noteOn(60, 1000);
      bars.retract(60, 1000, 1300);
      bars.noteOn(60, 1000 + drift);
      expect(bars.snapshot(1310)).toHaveLength(drift === 32 ? 2 : 1);
    }
  });

  it('replaces the retracted bar with the two notes, the first starting where the old one did', () => {
    const bars = model();
    bars.setRetainMs(3000);
    // Live: one long bar from 1000 to 2280.
    bars.noteOn(60, 1000);
    bars.noteOff(60, 2280);
    bars.advance(2600);
    // The refiner: that was two strikes, 1000-1800 and 1800-2312.
    bars.retract(60, 1000, 2600);
    bars.noteOn(60, 1000);
    bars.noteOff(60, 1800);
    bars.noteOn(60, 1800);
    bars.noteOff(60, 2312);
    bars.advance(2700);
    expect(bars.snapshot(2700)).toHaveLength(2);
    const live = bars.snapshot(2600 + RETRACT_FADE_MS);
    expect(live).toHaveLength(2);
    expect(live.every((b) => b.alpha === 1 && !b.held)).toBe(true);
    // The recording never shows the long bar, only the two.
    for (const at of [1500, 2000, 2400]) {
      const past = bars.snapshot(at, true);
      expect(past.every((b) => b.alpha === 1)).toBe(true);
      expect(past.length, `at ${at}`).toBe(at < 1800 ? 1 : 2);
    }
    expect(bars.snapshot(1500, true)[0].held).toBe(true);
  });
});

describe('bars: late notes', () => {
  it('appear with the height they would have had since their onset, and end in the past', () => {
    const late = model();
    late.advance(1000 + LATE);
    late.noteOn(60, 1000);
    const prompt = model();
    prompt.noteOn(60, 1000);
    expect(late.snapshot(1000 + LATE)).toEqual(prompt.snapshot(1000 + LATE));
    expect(late.snapshot(1000 + LATE)[0].topM).toBeCloseTo((LATE / 1000) * CONFIG.riseSpeedMps, 9);

    // An off dated 1.5 s back ends it then: it has been rising since.
    late.noteOff(60, 1300);
    prompt.noteOff(60, 1300);
    expect(late.snapshot(1000 + LATE)).toEqual(prompt.snapshot(1000 + LATE));
    expect(late.snapshot(1000 + LATE)[0]).toMatchObject({ held: false });
  });
});

describe('particles and corrections', () => {
  const key = model();
  function shown(field: ParticleField, t: number, corrected = false): number {
    const out = new Float32Array(field.capacity() * FLOATS_PER_PARTICLE);
    return field.pack(t, out, (m) => key.keyFrame(m), key.up(), corrected);
  }

  it('fire live for a prompt note but not for a late one, whose burst the past view still has', () => {
    const field = createParticleField({ amount: 1, style: 'sparkle' });
    field.emit(60, 1000, 1000 + 200);
    expect(shown(field, 1300)).toBeGreaterThan(0);

    const late = createParticleField({ amount: 1, style: 'sparkle' });
    late.emit(60, 1000, 1000 + LATE_NOTE_MS + 1);
    expect(shown(late, 1300)).toBe(0);
    expect(shown(late, 1300, true)).toBeGreaterThan(0);
  });

  it('of a retracted note fade out live and never show in the past view', () => {
    const field = createParticleField({ amount: 1, style: 'mote' });
    field.emit(60, 1000, 1000);
    const before = shown(field, 1400);
    expect(before).toBeGreaterThan(0);
    field.retract(60, 1000, 1400);
    const out = new Float32Array(field.capacity() * FLOATS_PER_PARTICLE);
    const n = field.pack(1400 + RETRACT_FADE_MS / 2, out, (m) => key.keyFrame(m), key.up());
    for (let i = 0; i < n; i++) expect(out[i * FLOATS_PER_PARTICLE + 3]).toBeLessThanOrEqual(0.51);
    expect(shown(field, 1200, true)).toBe(0);
    field.advance(1400 + RETRACT_FADE_MS, 3000);
    expect(field.count()).toBe(0);
  });
});

describe('recording delay', () => {
  it('runs behind by syncDelayMs, or refineDelayMs with a second-pass detector', () => {
    expect(DEFAULT_RECORD_SETTINGS.refineDelayMs).toBeGreaterThanOrEqual(2000);
    expect(recordDelayMs(DEFAULT_RECORD_SETTINGS, false)).toBe(DEFAULT_RECORD_SETTINGS.syncDelayMs);
    expect(recordDelayMs(DEFAULT_RECORD_SETTINGS, true)).toBe(DEFAULT_RECORD_SETTINGS.refineDelayMs);
    expect(recordDelayMs({ syncDelayMs: 3000, refineDelayMs: 2500 }, true)).toBe(3000);
    expect(recordDelayMs({ syncDelayMs: 500, refineDelayMs: 0 }, true)).toBe(500);
    expect(recordDelayMs({ syncDelayMs: 0, refineDelayMs: 2500 }, true)).toBe(0);
    expect(recordDelayMs({ syncDelayMs: 500, refineDelayMs: 60_000 }, true)).toBe(MAX_RECORD_DELAY_MS);
    expect(recordDelayMs({ syncDelayMs: NaN, refineDelayMs: 2500 }, true)).toBe(0);
  });
});
