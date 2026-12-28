import { describe, expect, it } from 'vitest';
import { NotePlayback } from '../src/render/notePlayback';
import type { NoteEvent } from '../src/protocol';

function player(buffered = false) {
  const notes = new NotePlayback(buffered);
  const frame = (t: number) => {
    const result: NoteEvent[] = [];
    notes.advance(t, e => result.push(e));
    return result;
  };
  return { notes, frame };
}

const on = (timeMs: number): NoteEvent => ({ kind: 'on', midi: 60, timeMs });
const off = (timeMs: number): NoteEvent => ({ kind: 'off', midi: 60, timeMs });
const retract = (timeMs: number): NoteEvent => ({ kind: 'retract', midi: 60, timeMs });

describe('one-way note playback', () => {
  it('commits at the key, releases from there, and ignores replacements after release', () => {
    const { notes, frame } = player();
    frame(1100);
    notes.note(on(1000));
    expect(frame(1150)).toEqual([on(1150)]);
    notes.note(off(1020));
    expect(frame(1190)).toEqual([off(1190)]);
    notes.note(retract(1000));
    notes.note({ ...on(1000), historical: true });
    notes.note(off(1800));
    expect(frame(2000)).toEqual([]);
  });

  it('lets the screen and recording make independent decisions about the same messages', () => {
    const live = player(), recording = player(true);
    const send = (e: NoteEvent) => { live.notes.note(e); recording.notes.note(e); };
    send(on(1000));
    expect(live.frame(1150)).toEqual([on(1150)]);
    send(retract(1000));
    send({ ...on(1064), historical: true });
    send(off(1300));
    expect(live.frame(2200)).toEqual([off(2200)]);
    expect(recording.frame(1020)).toEqual([]);
    expect(recording.frame(1080)).toEqual([on(1080)]);
    expect(recording.frame(1300)).toEqual([off(1300)]);
    send(retract(1064));
    send(on(1200));
    send(off(1240));
    expect(recording.frame(1340)).toEqual([]);
    expect(live.frame(2240)).toEqual([]);
  });

  it('cancels an unseen note and anchors even a tap shorter than one frame', () => {
    const { notes, frame } = player(true);
    notes.note(on(100));
    notes.note(off(150));
    notes.note(retract(100));
    expect(frame(160)).toEqual([]);
    notes.note(on(170));
    notes.note(off(180));
    expect(frame(200)).toEqual([on(200)]);
    expect(frame(230)).toEqual([off(230)]);
  });

  it('keeps a duplicate one block later held but separates fast repeats', () => {
    for (const splitFrames of [true, false]) {
      const { notes, frame } = player(true);
      notes.note(on(1000));
      notes.note(off(1032));
      notes.note(on(1032));
      notes.note(off(1128));
      notes.note(on(1128));
      const start = splitFrames ? 1010 : 1040;
      expect(frame(start)).toEqual([on(start)]);
      expect(frame(1080)).toEqual([]);
      expect(frame(1130)).toEqual([off(1130), on(1130)]);
      notes.note(retract(1032));
      expect(frame(1200)).toEqual([]);
      notes.note(off(1240));
      expect(frame(1250)).toEqual([off(1250)]);
    }
  });
});

it('ends a visible note with a queued future off when the file ends', () => {
  const { notes, frame } = player(true);
  notes.note(on(100));
  notes.note(off(500));
  notes.note(on(600));
  expect(frame(120)).toEqual([on(120)]);
  const end: NoteEvent[] = [];
  notes.finish(200, event => end.push(event));
  expect(end).toEqual([off(200)]);
  expect(frame(700)).toEqual([]);
});
