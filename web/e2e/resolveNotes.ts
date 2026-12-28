import type { NoteEvent } from '../src/protocol';

export function resolveNotes(log: NoteEvent[]) {
  // With the server's second-pass detector the log holds its corrections too:
  // a retract takes back the earlier on with the same midi and timeMs, and
  // late notes are logged out of time order. Score the notes as finally known.
  const ons: NoteEvent[] = [];
  const open = new Map<number, number>();
  let unended = 0;
  for (const event of log) {
    if (event.kind === 'on') {
      ons.push(event);
      open.set(event.midi, event.timeMs);
    } else if (event.kind === 'off') {
      if (!open.delete(event.midi)) unended++;
    } else {
      for (let i = ons.length - 1; i >= 0; i--) {
        if (ons[i].midi === event.midi && ons[i].timeMs === event.timeMs) {
          ons.splice(i, 1);
          break;
        }
      }
      if (open.get(event.midi) === event.timeMs) open.delete(event.midi);
    }
  }
  unended += open.size;
  ons.sort((a, b) => a.timeMs - b.timeMs);
  return { ons, unended };
}
