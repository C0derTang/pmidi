/**
 * Small status readout: server link, input level, active notes.
 *
 * Owned by the feat/capture branch. The exported names and signatures below
 * are the contract with main.ts.
 *
 * Plain DOM. Nothing is added to the container until there is something to
 * show, so the (CSS-hidden-while-empty) HUD stays out of the way before
 * Start. The link rows appear with the first status; in demo mode, where no
 * status ever arrives, only the notes and any info rows show.
 *
 * Every row has a fixed height and every changing value a fixed-width,
 * right-aligned slot in tabular figures, so the box does not move as numbers
 * change.
 */

import type { AudioStreamStatus } from '../capture/audioStream';
import { noteName, type NoteEvent } from '../protocol';

export interface Hud {
  setStatus(status: AudioStreamStatus): void;
  /** Feed every note event, so the HUD can show which notes are sounding. */
  noteEvent(event: NoteEvent): void;
  clearNotes(): void;
  /** Show an extra labelled value, for example "bars" -> "12". */
  setInfo(label: string, value: string): void;
  destroy(): void;
}

/** Quietest level the meter shows; full scale is 0 dB. */
const METER_FLOOR_DB = -60;
const PLACEHOLDER = '–'; // en dash

const STYLE_ID = 'pmidi-hud-style';
const STYLE = `
.pmidi-hud {
  width: 230px;
  font-size: 12px;
  line-height: 20px;
  font-variant-numeric: tabular-nums;
}
.pmidi-hud [hidden] { display: none !important; }
.pmidi-hud-row {
  display: flex;
  align-items: center;
  gap: 10px;
  height: 20px;
  white-space: nowrap;
}
.pmidi-hud-label { flex: none; opacity: 0.6; }
.pmidi-hud-value {
  flex: 1 1 0;
  min-width: 0;
  text-align: right;
  overflow: hidden;
  text-overflow: ellipsis;
  font-family: ui-monospace, 'SF Mono', Menlo, Consolas, monospace;
}
.pmidi-hud-state { flex: none; font-weight: 600; }
.pmidi-hud-dot {
  flex: none;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #777;
}
.pmidi-hud[data-state='connecting'] .pmidi-hud-dot { background: #ffd54f; }
.pmidi-hud[data-state='streaming'] .pmidi-hud-dot { background: #69f0ae; }
.pmidi-hud[data-state='error'] .pmidi-hud-dot { background: #ff8a80; }
.pmidi-hud-error {
  margin: 2px 0 4px;
  line-height: 1.35;
  color: #ff8a80;
  overflow-wrap: anywhere;
}
.pmidi-hud-meter {
  flex: 1 1 0;
  height: 6px;
  border-radius: 3px;
  background: rgba(255, 255, 255, 0.15);
  overflow: hidden;
}
.pmidi-hud-meter-fill {
  width: 100%;
  height: 100%;
  background: #69f0ae;
  transform-origin: left center;
  transform: scaleX(0);
}
.pmidi-hud-db { flex: none; width: 6ch; }
`;

function ensureStyle(doc: Document): void {
  if (doc.getElementById(STYLE_ID)) return;
  const style = doc.createElement('style');
  style.id = STYLE_ID;
  style.textContent = STYLE;
  doc.head.appendChild(style);
}

/** RMS 0..1 -> decibels relative to full scale (-Infinity for silence). */
export function levelToDb(level: number): number {
  return level > 0 ? 20 * Math.log10(Math.min(1, level)) : -Infinity;
}

/** RMS 0..1 -> how much of the meter to fill, 0..1, on a decibel scale. */
export function meterFraction(level: number): number {
  const db = levelToDb(level);
  if (!(db > METER_FLOOR_DB)) return 0;
  return Math.min(1, (db - METER_FLOOR_DB) / -METER_FLOOR_DB);
}

export function formatDb(level: number): string {
  const db = levelToDb(level);
  return db > METER_FLOOR_DB ? `${Math.round(db)} dB` : `-∞ dB`;
}

export function formatNotes(midis: Iterable<number>): string {
  const names = [...midis].sort((a, b) => a - b).map(noteName);
  return names.length > 0 ? names.join(' ') : PLACEHOLDER;
}

export function createHud(container: HTMLElement): Hud {
  const doc = container.ownerDocument;
  const sounding = new Set<number>();
  const info = new Map<string, HTMLElement>();
  let destroyed = false;

  function el(className: string, text?: string): HTMLDivElement {
    const node = doc.createElement('div');
    node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  /** A "label ........ value" row; returns the row and its value cell. */
  function row(label: string): { row: HTMLDivElement; value: HTMLDivElement } {
    const node = el('pmidi-hud-row');
    const value = el('pmidi-hud-value', PLACEHOLDER);
    node.append(el('pmidi-hud-label', label), value);
    return { row: node, value };
  }

  function setText(node: HTMLElement, text: string): void {
    if (node.textContent !== text) node.textContent = text;
  }

  const root = el('pmidi-hud');

  const statusRow = el('pmidi-hud-row');
  const stateEl = el('pmidi-hud-state');
  const detectorEl = el('pmidi-hud-value');
  statusRow.append(el('pmidi-hud-dot'), stateEl, detectorEl);
  statusRow.dataset.row = 'status';

  const errorEl = el('pmidi-hud-error');
  errorEl.dataset.row = 'error';

  const levelRow = el('pmidi-hud-row');
  const meter = el('pmidi-hud-meter');
  const meterFill = el('pmidi-hud-meter-fill');
  const dbEl = el('pmidi-hud-value pmidi-hud-db');
  meter.setAttribute('role', 'meter');
  meter.setAttribute('aria-label', 'Input level');
  meter.setAttribute('aria-valuemin', String(METER_FLOOR_DB));
  meter.setAttribute('aria-valuemax', '0');
  meter.appendChild(meterFill);
  levelRow.append(el('pmidi-hud-label', 'level'), meter, dbEl);
  levelRow.dataset.row = 'level';

  const notes = row('notes');
  notes.row.dataset.row = 'notes';
  const roundTrip = row('round trip');
  roundTrip.row.dataset.row = 'round-trip';

  const linkRows = [statusRow, errorEl, levelRow, roundTrip.row];
  for (const node of [...linkRows, notes.row]) node.hidden = true;
  root.append(statusRow, errorEl, levelRow, notes.row, roundTrip.row);

  /** Put the HUD in the page the first time there is something to show. */
  function mount(): void {
    if (destroyed || root.isConnected) return;
    ensureStyle(doc);
    container.appendChild(root);
  }

  function renderNotes(): void {
    setText(notes.value, formatNotes(sounding));
  }

  return {
    setStatus(status) {
      if (destroyed) return;
      mount();
      root.dataset.state = status.state;
      root.dataset.detector = status.detector ?? '';
      root.dataset.blocksSent = String(status.blocksSent);

      statusRow.hidden = false;
      setText(stateEl, status.state);
      setText(detectorEl, status.detector ?? '');

      const error = status.state === 'error' ? (status.error ?? 'Unknown error') : '';
      setText(errorEl, error);
      errorEl.hidden = error === '';

      levelRow.hidden = false;
      const fraction = meterFraction(status.level);
      meterFill.style.transform = `scaleX(${fraction.toFixed(3)})`;
      const db = levelToDb(status.level);
      meter.setAttribute('aria-valuenow', String(Math.round(Math.max(METER_FLOOR_DB, db))));
      setText(dbEl, formatDb(status.level));

      notes.row.hidden = false;
      renderNotes();

      roundTrip.row.hidden = false;
      setText(
        roundTrip.value,
        status.lastRoundTripMs === undefined
          ? PLACEHOLDER
          : `${Math.round(status.lastRoundTripMs)} ms`,
      );
    },

    clearNotes() {
      sounding.clear();
      renderNotes();
    },

    noteEvent(event) {
      if (destroyed) return;
      if (event.kind === 'on') sounding.add(event.midi);
      else sounding.delete(event.midi);
      mount();
      notes.row.hidden = false;
      renderNotes();
    },

    setInfo(label, value) {
      if (destroyed) return;
      let cell = info.get(label);
      if (!cell) {
        const added = row(label);
        added.row.dataset.row = 'info';
        added.row.dataset.label = label;
        root.appendChild(added.row);
        info.set(label, added.value);
        cell = added.value;
      }
      mount();
      setText(cell, value);
      // The row clips long text with an ellipsis; hovering shows all of it.
      if (cell.title !== value) cell.title = value;
    },

    destroy() {
      destroyed = true;
      sounding.clear();
      info.clear();
      root.remove();
    },
  };
}
