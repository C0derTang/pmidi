/**
 * Turns the server's note messages, with their seq already resolved to a
 * time, into the page's note events. Pure logic, no clock.
 *
 *   - 'on' and 'off' stay strictly paired (ActiveNotes).
 *   - A note-on from silence is left out, and its 'off' with it.
 *   - A retract (the server's second-pass detector says an earlier 'on'
 *     never happened) becomes a 'retract' event carrying exactly the time of
 *     the 'on' it takes back, so everything downstream can find that note.
 *     A retract for an 'on' that was never passed on (left out as silence,
 *     a second 'on' for a key already on, or too long ago) is ignored.
 *   - Notes may be dated in the past: a late 'on' a second or two back, an
 *     'off' for a live note dated earlier than now. An 'off' is never dated
 *     before its own 'on'.
 */

import type { NoteEvent, NoteKind } from '../protocol';
import { ActiveNotes } from './activeNotes';

/** How long after its onset a note-on can still be retracted, ms. Well past the refiner's delay. */
export const RETRACT_MEMORY_MS = 10_000;
/** Most note-ons remembered for retracts, whatever their age. */
const MAX_REMEMBERED = 4000;

export interface NoteTracker {
  /** A note message; returns the event to pass on, or null for none. */
  note(kind: NoteKind, midi: number, seq: number, timeMs: number): NoteEvent | null;
  /** A retract message; returns the 'retract' event to pass on, or null for none. */
  retract(midi: number, seq: number): NoteEvent | null;
  /** End every note that is on, as of `timeMs` (or its onset, if later). */
  drain(timeMs: number): NoteEvent[];
  /** Notes on. */
  readonly size: number;
  /** Forget everything, without events. */
  reset(): void;
}

/** `allowsOn(timeMs)`: may a note-on from that moment be passed on (see silence.ts)? */
export function createNoteTracker(allowsOn: (timeMs: number) => boolean = () => true): NoteTracker {
  const active = new ActiveNotes();
  /** Onset of each note on now, by key: kept however old, unlike `passed`. */
  const onsets = new Map<number, number>();
  /** Onset of every note-on passed on lately, by "midi:seq", oldest first. */
  const passed = new Map<string, number>();
  let newestMs = -Infinity;

  const key = (midi: number, seq: number) => `${midi}:${seq}`;

  function remember(midi: number, seq: number, timeMs: number): void {
    passed.delete(key(midi, seq));
    passed.set(key(midi, seq), timeMs);
    newestMs = Math.max(newestMs, timeMs);
    for (const [k, t] of passed) {
      if (passed.size <= MAX_REMEMBERED && t >= newestMs - RETRACT_MEMORY_MS) break;
      passed.delete(k);
    }
  }

  /** Onset of the note on for `midi` now. */
  function onsetOf(midi: number): number | undefined {
    return onsets.get(midi);
  }

  return {
    note(kind, midi, seq, timeMs) {
      if (kind === 'on') {
        if (!allowsOn(timeMs)) return null;
        if (!active.apply('on', midi, seq)) return null;
        onsets.set(midi, timeMs);
        remember(midi, seq, timeMs);
        return { kind, midi, timeMs };
      }
      const onset = onsetOf(midi);
      if (!active.apply('off', midi)) return null;
      onsets.delete(midi);
      return { kind, midi, timeMs: onset === undefined ? timeMs : Math.max(timeMs, onset) };
    },

    retract(midi, seq) {
      const k = key(midi, seq);
      let timeMs = passed.get(k);
      passed.delete(k);
      if (active.has(midi) && active.tag(midi) === seq) {
        timeMs = onsets.get(midi);
        active.remove(midi);
        onsets.delete(midi);
      }
      return timeMs === undefined ? null : { kind: 'retract', midi, timeMs };
    },

    drain(timeMs) {
      const events: NoteEvent[] = [];
      for (const midi of active.list()) {
        const onset = onsetOf(midi);
        events.push({ kind: 'off', midi, timeMs: onset === undefined ? timeMs : Math.max(timeMs, onset) });
      }
      active.drain();
      onsets.clear();
      return events;
    },

    get size() {
      return active.size;
    },

    reset() {
      active.drain();
      onsets.clear();
      passed.clear();
      newestMs = -Infinity;
    },
  };
}
