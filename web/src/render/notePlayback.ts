import { MAX_MIDI, MIN_MIDI, type NoteEvent } from '../protocol';

interface Strike {
  midi: number;
  on: number;
  off: number;
  paintedAt?: number;
}

// The detector can split one attack across adjacent 32 ms blocks. Keep
// the first attack, but let the later observation supply the release.
const SAME_ATTACK_MS = 48;
const LIVE_WINDOW_MS = 300;

/**
 * One forward-only playhead per output. Keep intervals editable until
 * their first frame. Once painted, a bar can only release and drift up.
 * A recorder has its own playhead behind the screen, so it can still
 * accept a correction for a frame the screen has already shown.
 */
export class NotePlayback {
  private readonly open = new Map<number, Strike>();
  private readonly queue = new Set<Strike>();
  private readonly lastOn = new Map<number, number>();
  private through = -Infinity;

  constructor(private readonly buffered: boolean) {}

  note(event: NoteEvent): void {
    const { midi, kind, timeMs } = event;
    if (!Number.isInteger(midi) || midi < MIN_MIDI || midi > MAX_MIDI || !Number.isFinite(timeMs)) return;
    const current = this.open.get(midi);
    if (kind === 'retract') {
      // A retract can also name an interval whose off is queued already.
      for (const strike of this.queue) {
        if (strike.midi !== midi || strike.on !== timeMs) continue;
        if (strike === current) this.open.delete(midi);
        if (strike.paintedAt !== undefined) strike.off = Math.min(strike.off, this.through);
        else this.queue.delete(strike);
        break;
      }
      return;
    }
    if (kind === 'on') {
      // Allow normal detector latency on screen. Never insert a missed
      // attack into a frame the recorder has already encoded.
      if (this.buffered && timeMs <= this.through) return;
      if (!this.buffered && (event.historical || this.through - timeMs > LIVE_WINDOW_MS)) return;
      if (timeMs <= (this.lastOn.get(midi) ?? -Infinity)) return;
    }
    if (current) {
      current.off = Math.max(current.on, timeMs);
      this.open.delete(midi);
    }
    if (kind === 'off') return;
    const strike = { midi, on: timeMs, off: Infinity };
    this.open.set(midi, strike);
    this.queue.add(strike);
  }

  /** Seed a newly started recording with notes still held on screen. */
  held(): NoteEvent[] {
    return [...this.open.values()].map(({ midi, on }) => ({ kind: 'on', midi, timeMs: on }));
  }

  advance(now: number, emit: (event: NoteEvent) => void): void {
    // Arrival order can differ from strike order after a split or a
    // recovered note. Process the earlier release before the next attack.
    const due = [...this.queue].filter(s => s.on <= now)
      .sort((a, b) => a.midi - b.midi || a.on - b.on);
    for (let i = 0; i < due.length; i++) {
      const s = due[i];
      const { midi } = s;
      const next = due[i + 1];
      if (next?.midi === midi && (next.on - s.on < SAME_ATTACK_MS || s.paintedAt === undefined)) {
        // One strike per key per frame. Carry the visible bar forward
        // under the new identity, including its eventual off or retract.
        next.paintedAt = s.paintedAt;
        this.queue.delete(s);
        continue;
      }
      if (s.paintedAt === undefined) {
        const last = this.lastOn.get(midi) ?? -Infinity;
        if (s.on - last < SAME_ATTACK_MS) {
          if (this.open.get(midi) === s) this.open.delete(midi);
          this.queue.delete(s);
          continue;
        }
        // Start at the key even for a tap that ended between two frames.
        emit({ kind: 'on', midi, timeMs: now });
        s.paintedAt = now;
      }
      this.lastOn.set(midi, s.on);
      if (s.off > now || now <= s.paintedAt) continue;
      emit({ kind: 'off', midi, timeMs: now });
      this.queue.delete(s);
    }
    this.through = now;
  }

  /** Release visible notes at EOF even if their off is beyond the last
   * video frame. Future notes never made it to the screen. */
  finish(now: number, emit: (event: NoteEvent) => void): void {
    for (const s of this.queue) {
      if (s.paintedAt !== undefined) emit({ kind: 'off', midi: s.midi, timeMs: now });
    }
    this.clear();
  }

  expire(before: number): void {
    for (const s of this.queue) {
      if (s.paintedAt === undefined && s.off < before) this.queue.delete(s);
    }
  }

  get pending(): number {
    let n = 0;
    for (const strike of this.queue) if (strike.paintedAt === undefined) n++;
    return n;
  }

  clear(): void {
    this.open.clear();
    this.queue.clear();
    this.lastOn.clear();
    this.through = -Infinity;
  }
}
