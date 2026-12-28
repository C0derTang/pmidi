import type { NoteEvent, PedalEvent } from '../protocol';
import { NotePlayback } from '../render/notePlayback';

/**
 * Listen ahead on a silent copy of a file. The original video remains
 * the sole audible source and the recorder's audio track. Dispatch the
 * settled notes at the visible playhead, where the hands are observed.
 */
export class FilePlayback {
  private readonly notes = new NotePlayback(true);
  private readonly pedals: PedalEvent[] = [];
  private zero = Infinity;
  private playing = false;

  constructor(private readonly analysis: HTMLAudioElement, private readonly video: HTMLVideoElement) {}

  async start(leadMs: number): Promise<void> {
    await this.analysis.play();
    this.zero = performance.now() - this.analysis.currentTime * 1000;
    await new Promise(resolve => setTimeout(resolve, leadMs));
    await this.video.play();
    this.playing = true;
  }

  stop(): void {
    this.playing = false;
    this.zero = Infinity;
    this.analysis.pause();
    this.analysis.removeAttribute('src');
    this.analysis.load();
  }

  note(event: NoteEvent): void {
    if (Number.isFinite(this.zero)) this.notes.note(event);
  }

  pedal(event: PedalEvent): void {
    if (Number.isFinite(this.zero)) this.pedals.push(event);
  }

  frame(now: number, onNote: (e: NoteEvent) => void, onPedal: (e: PedalEvent) => void): void {
    if (!this.playing) return;
    const cursor = this.zero + this.video.currentTime * 1000;
    while (this.pedals.length && this.pedals[0].timeMs <= cursor) {
      const event = this.pedals.shift()!;
      onPedal({ ...event, timeMs: now });
    }
    this.notes.advance(cursor, e => onNote({ ...e, timeMs: now }));
    if (this.video.ended) {
      this.playing = false;
      this.zero = Infinity;
      this.notes.finish(now, onNote);
      this.pedals.length = 0;
      onPedal({ kind: 'off', timeMs: now });
    }
  }
}
