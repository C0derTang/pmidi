/**
 * Which notes are currently on. Used to release every held note when the
 * server goes away, and to keep on/off strictly paired. Pure logic.
 *
 * Each note can carry a tag (the seq of its 'on'), so that a later retract
 * can tell whether it is about the note that is on now or an earlier one on
 * the same key.
 */

import type { NoteKind } from '../protocol';

export class ActiveNotes {
  private readonly on = new Map<number, number | undefined>();

  /**
   * Record an event. Returns false when it changes nothing (an `on` for a
   * note that is already on, an `off` for one that is not) and should not be
   * passed along.
   */
  apply(kind: NoteKind, midi: number, tag?: number): boolean {
    if (kind === 'on') {
      if (this.on.has(midi)) return false;
      this.on.set(midi, tag);
      return true;
    }
    return this.on.delete(midi);
  }

  has(midi: number): boolean {
    return this.on.has(midi);
  }

  /** The tag the note now on for `midi` was started with; undefined if none or not on. */
  tag(midi: number): number | undefined {
    return this.on.get(midi);
  }

  /** Forget a note without an 'off' (it was retracted). Returns whether it was on. */
  remove(midi: number): boolean {
    return this.on.delete(midi);
  }

  get size(): number {
    return this.on.size;
  }

  /** Notes that are on, lowest first. */
  list(): number[] {
    return [...this.on.keys()].sort((a, b) => a - b);
  }

  /** Forget everything; returns the notes that were on, lowest first. */
  drain(): number[] {
    const notes = this.list();
    this.on.clear();
    return notes;
  }
}
