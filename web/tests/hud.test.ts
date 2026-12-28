// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { AudioStreamStatus } from '../src/capture/audioStream';
import { createHud, formatDb, formatNotes, levelToDb, meterFraction, type Hud } from '../src/ui/hud';

let container: HTMLElement;
let hud: Hud;

function status(overrides: Partial<AudioStreamStatus> = {}): AudioStreamStatus {
  return { state: 'streaming', detector: 'fake', blocksSent: 100, level: 0.1, ...overrides };
}

function row(name: string): HTMLElement {
  const node = container.querySelector<HTMLElement>(`[data-row="${name}"]`);
  if (!node) throw new Error(`no row ${name}`);
  return node;
}

function value(name: string): string {
  return row(name).querySelector('.pmidi-hud-value')?.textContent ?? '';
}

/** The meter fill's horizontal scale, 0..1 (jsdom rewrites the number's formatting). */
function scaleOf(fill: HTMLElement): number {
  const match = /^scaleX\(([\d.]+)\)$/.exec(fill.style.transform);
  if (!match) throw new Error(`unexpected transform ${fill.style.transform}`);
  return Number(match[1]);
}

function info(label: string): string | undefined {
  const node = [...container.querySelectorAll<HTMLElement>('[data-row="info"]')].find(
    (el) => el.dataset.label === label,
  );
  return node?.querySelector('.pmidi-hud-value')?.textContent ?? undefined;
}

beforeEach(() => {
  document.head.innerHTML = '';
  document.body.innerHTML = '<div id="hud"></div>';
  container = document.getElementById('hud') as HTMLElement;
  hud = createHud(container);
});

afterEach(() => {
  hud.destroy();
});

describe('hud', () => {
  it('adds nothing to the container until there is something to show', () => {
    // style.css hides #hud while it is empty.
    expect(container.childElementCount).toBe(0);
    hud.setStatus(status({ state: 'idle', detector: undefined }));
    expect(container.childElementCount).toBe(1);
    expect(document.head.querySelectorAll('style').length).toBe(1);
  });

  it('shows the connection state and detector name', () => {
    hud.setStatus(status());
    const root = container.firstElementChild as HTMLElement;
    expect(root.dataset.state).toBe('streaming');
    expect(root.dataset.detector).toBe('fake');
    expect(root.dataset.blocksSent).toBe('100');
    expect(row('status').querySelector('.pmidi-hud-state')?.textContent).toBe('streaming');
    expect(value('status')).toBe('fake');
    expect(row('error').hidden).toBe(true);

    hud.setStatus(status({ state: 'connecting', detector: undefined }));
    expect(root.dataset.state).toBe('connecting');
    expect(value('status')).toBe('');
  });

  it('shows the error text only in the error state', () => {
    const message = 'Note server not reachable at ws://localhost:8765/ws. Is it running?';
    hud.setStatus(status({ state: 'error', detector: undefined, error: message }));
    expect(row('error').hidden).toBe(false);
    expect(row('error').textContent).toBe(message);
    hud.setStatus(status());
    expect(row('error').hidden).toBe(true);
    expect(row('error').textContent).toBe('');
  });

  it('draws the input level on a decibel scale', () => {
    hud.setStatus(status({ level: 0.1 })); // -20 dB: two thirds of the way from -60 to 0
    const meter = row('level').querySelector('[role="meter"]') as HTMLElement;
    const fill = meter.firstElementChild as HTMLElement;
    expect(scaleOf(fill)).toBeCloseTo(2 / 3, 3);
    expect(meter.getAttribute('aria-valuenow')).toBe('-20');
    expect(value('level')).toBe('-20 dB');

    hud.setStatus(status({ level: 0 }));
    expect(scaleOf(fill)).toBe(0);
    expect(meter.getAttribute('aria-valuenow')).toBe('-60');
    expect(value('level')).toBe('-∞ dB');

    hud.setStatus(status({ level: 1 }));
    expect(scaleOf(fill)).toBe(1);
    expect(value('level')).toBe('0 dB');
  });

  it('lists sounding notes by name, lowest first, following on and off', () => {
    hud.setStatus(status());
    expect(value('notes')).toBe('–');
    for (const midi of [67, 48, 64, 60]) hud.noteEvent({ kind: 'on', midi, timeMs: 0 });
    expect(value('notes')).toBe('C3 C4 E4 G4');
    hud.noteEvent({ kind: 'off', midi: 60, timeMs: 1 });
    hud.noteEvent({ kind: 'off', midi: 99, timeMs: 1 }); // never on: harmless
    expect(value('notes')).toBe('C3 E4 G4');
    hud.noteEvent({ kind: 'on', midi: 61, timeMs: 2 });
    hud.noteEvent({ kind: 'on', midi: 61, timeMs: 2 }); // repeated on: shown once
    expect(value('notes')).toBe('C3 C#4 E4 G4');
    for (const midi of [48, 61, 64, 67]) hud.noteEvent({ kind: 'off', midi, timeMs: 3 });
    expect(value('notes')).toBe('–');
  });

  it('keeps the notes through status updates', () => {
    hud.noteEvent({ kind: 'on', midi: 69, timeMs: 0 });
    hud.setStatus(status());
    hud.setStatus(status({ blocksSent: 108 }));
    expect(value('notes')).toBe('A4');
  });

  it('shows the round-trip time once there is one', () => {
    hud.setStatus(status());
    expect(value('round-trip')).toBe('–');
    hud.setStatus(status({ lastRoundTripMs: 12.6 }));
    expect(value('round-trip')).toBe('13 ms');
  });

  it('shows setInfo pairs, updating in place', () => {
    hud.setInfo('bars', '0');
    hud.setInfo('fps', '60');
    hud.setInfo('bars', '12');
    expect(info('bars')).toBe('12');
    expect(info('fps')).toBe('60');
    expect(container.querySelectorAll('[data-row="info"]').length).toBe(2);
  });

  it('with notes only (demo mode) shows just the notes, not the link rows', () => {
    hud.noteEvent({ kind: 'on', midi: 60, timeMs: 0 });
    expect(container.childElementCount).toBe(1);
    expect(row('notes').hidden).toBe(false);
    expect(value('notes')).toBe('C4');
    for (const name of ['status', 'error', 'level', 'round-trip']) expect(row(name).hidden).toBe(true);
  });

  it('keeps the same elements as values change, so nothing reflows', () => {
    hud.setStatus(status());
    hud.setInfo('bars', '1');
    const before = [...container.querySelectorAll('*')];
    for (let i = 0; i < 20; i++) {
      hud.setStatus(status({ level: i / 20, blocksSent: 100 + i * 8, lastRoundTripMs: i * 7 }));
      hud.noteEvent({ kind: i % 2 ? 'off' : 'on', midi: 60, timeMs: i });
      hud.setInfo('bars', String(i));
    }
    const after = [...container.querySelectorAll('*')];
    expect(after).toHaveLength(before.length);
    after.forEach((node, i) => expect(node).toBe(before[i]));
  });

  it('destroy empties the container and later calls do nothing', () => {
    hud.setStatus(status());
    hud.destroy();
    expect(container.childElementCount).toBe(0);
    hud.setStatus(status());
    hud.noteEvent({ kind: 'on', midi: 60, timeMs: 0 });
    hud.setInfo('bars', '3');
    expect(container.childElementCount).toBe(0);
  });
});

describe('hud formatting', () => {
  it('converts level to decibels', () => {
    expect(levelToDb(1)).toBe(0);
    expect(levelToDb(0.1)).toBeCloseTo(-20, 9);
    expect(levelToDb(0)).toBe(-Infinity);
    expect(levelToDb(5)).toBe(0);
  });

  it('maps -60..0 dB onto the meter', () => {
    expect(meterFraction(0)).toBe(0);
    expect(meterFraction(0.001)).toBe(0);
    expect(meterFraction(0.01)).toBeCloseTo(1 / 3, 9);
    expect(meterFraction(1)).toBe(1);
    expect(meterFraction(NaN)).toBe(0);
  });

  it('formats decibels and note lists', () => {
    expect(formatDb(0.5)).toBe('-6 dB');
    expect(formatDb(0.0001)).toBe('-∞ dB');
    expect(formatNotes([108, 21, 60])).toBe('A0 C4 C8');
    expect(formatNotes([])).toBe('–');
  });
});
