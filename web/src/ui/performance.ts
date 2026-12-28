/**
 * Performance mode: the page shows what a recording will look like, the
 * picture and the bars and nothing else. The controls, the readout, the key
 * outline and the hand-tracker drawing are hidden (style.css, keyed on
 * `body[data-performance]`), and so is the pointer once it stops moving.
 *
 * What is left: a small dot and timer while recording, and a hint for
 * leaving, shown only while the pointer moves. R still records; P or Escape
 * leaves; the panel's button enters.
 */

import type { Recorder, RecorderState } from '../record/recorder';

export interface PerformanceMode {
  readonly on: boolean;
  set(on: boolean): void;
  toggle(): void;
  destroy(): void;
}

export interface PerformanceModeOptions {
  /** The button in the panel that enters the mode. */
  button: HTMLButtonElement;
  recorder: Recorder;
  /** Whether the mode may be entered now (the play phase). */
  allowed(): boolean;
  /** Told whenever the mode changes. */
  onChange?(on: boolean): void;
}

/** How long the pointer and the hint stay after the pointer last moved, ms. */
const IDLE_MS = 1800;

function elapsed(ms: number): string {
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function typingInto(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName);
}

export function mountPerformanceMode(options: PerformanceModeOptions): PerformanceMode {
  const doc = options.button.ownerDocument;
  const body = doc.body;

  const hint = doc.createElement('div');
  hint.id = 'perf-hint';
  hint.textContent = 'Performance mode · R records · P or Esc to leave';
  const exit = doc.createElement('button');
  exit.type = 'button';
  exit.textContent = 'Leave';
  hint.append(' ', exit);

  const rec = doc.createElement('div');
  rec.id = 'perf-rec';
  rec.setAttribute('aria-live', 'polite');
  const dot = doc.createElement('span');
  dot.className = 'perf-rec-dot';
  const time = doc.createElement('span');
  rec.append(dot, time);

  body.append(hint, rec);

  let on = false;
  let idleTimer: ReturnType<typeof setTimeout> | null = null;
  let clock: ReturnType<typeof setInterval> | null = null;

  function wake(): void {
    if (!on) return;
    body.dataset.performanceActive = '';
    if (idleTimer) clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      delete body.dataset.performanceActive;
    }, IDLE_MS);
  }

  function showRecording(state: RecorderState): void {
    rec.hidden = !(on && (state.recording || state.busy));
    time.textContent = state.recording ? elapsed(state.elapsedMs) : state.busy === 'saving' ? 'Saving…' : '';
    if (state.recording && on && !clock) {
      clock = setInterval(() => showRecording(options.recorder.state()), 250);
    } else if ((!state.recording || !on) && clock) {
      clearInterval(clock);
      clock = null;
    }
  }

  const mode: PerformanceMode = {
    get on() {
      return on;
    },
    set(next) {
      if (next && !options.allowed()) return;
      if (next === on) return;
      on = next;
      if (on) {
        body.dataset.performance = '';
        wake();
      } else {
        delete body.dataset.performance;
        delete body.dataset.performanceActive;
        if (idleTimer) clearTimeout(idleTimer);
        idleTimer = null;
      }
      options.button.setAttribute('aria-pressed', String(on));
      showRecording(options.recorder.state());
      options.onChange?.(on);
    },
    toggle() {
      mode.set(!on);
    },
    destroy() {
      mode.set(false);
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('pointermove', wake);
      unsubscribe?.();
      hint.remove();
      rec.remove();
    },
  };

  function onKey(event: KeyboardEvent): void {
    if (event.metaKey || event.ctrlKey || event.altKey || event.repeat) return;
    if (typingInto(event.target)) return;
    if (event.key === 'p' || event.key === 'P') {
      event.preventDefault();
      mode.toggle();
    } else if (event.key === 'Escape' && on) {
      event.preventDefault();
      mode.set(false);
    }
  }

  options.button.addEventListener('click', () => {
    // So that P is not swallowed by a focused button later.
    options.button.blur();
    mode.set(true);
  });
  exit.addEventListener('click', () => mode.set(false));
  window.addEventListener('keydown', onKey);
  window.addEventListener('pointermove', wake);
  const unsubscribe = options.recorder.subscribe?.(showRecording);
  showRecording(options.recorder.state());
  return mode;
}
