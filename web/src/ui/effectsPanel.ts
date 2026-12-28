/**
 * The Effects panel: presets and every setting of the look, applied as they
 * are changed and kept for the next visit.
 */

import {
  AURORA_IMAGE,
  PRESET_NAMES,
  preset,
  saveEffects,
  type ColorMode,
  type Effects,
  type ParticleStyle,
} from '../render/effects';
import { KEYBOARD_WIDTH_M } from '../keyboard/layout';

export interface EffectsPanelOptions {
  initial: Effects;
  /** Seeds for a preset's settings that the preset does not set (rise speed and so on). */
  defaults: Partial<Effects>;
  onChange(effects: Effects): void;
}

export interface EffectsPanel {
  get(): Effects;
  destroy(): void;
}

type NumberKey = {
  [K in keyof Effects]: Effects[K] extends number ? K : never;
}[keyof Effects];

interface Slider {
  key: NumberKey;
  label: string;
  min: number;
  max: number;
  step: number;
  /** Shown value from the stored one. */
  show(value: number): string;
}

const percent = (v: number) => `${Math.round(v * 100)}%`;
const cm = (v: number) => `${(v * 100).toFixed(1)} cm`;

const BAR_SLIDERS: Slider[] = [
  { key: 'core', label: 'White core', min: 0, max: 1, step: 0.01, show: percent },
  { key: 'opacity', label: 'Opacity', min: 0.1, max: 1, step: 0.01, show: percent },
  { key: 'glow', label: 'Glow', min: 0, max: 2, step: 0.01, show: percent },
  { key: 'glowReachM', label: 'Glow size', min: 0.005, max: 0.15, step: 0.005, show: cm },
  { key: 'barWidth', label: 'Bar width', min: 0.5, max: 2, step: 0.05, show: percent },
  { key: 'thicknessM', label: 'Thickness', min: 0, max: 0.03, step: 0.001, show: cm },
  {
    key: 'riseSpeedMps',
    label: 'Rise speed',
    min: 0.02,
    max: 0.6,
    step: 0.01,
    show: (v) => `${Math.round(v * 100)} cm/s`,
  },
  { key: 'fadeHeightM', label: 'Fade height', min: 0.1, max: 1.5, step: 0.05, show: cm },
];
const PARTICLE_SLIDERS: Slider[] = [
  { key: 'particles', label: 'Amount', min: 0, max: 1, step: 0.01, show: percent },
];
const KEYBOARD_SLIDERS: Slider[] = [
  { key: 'skin', label: 'Skin', min: 0, max: 1, step: 0.01, show: percent },
  { key: 'keyLight', label: 'Key light', min: 0, max: 1, step: 0.01, show: percent },
  { key: 'rim', label: 'Rim light', min: 0, max: 1, step: 0.01, show: percent },
];
const PICTURE_SLIDERS: Slider[] = [
  { key: 'dim', label: 'Darken video', min: 0, max: 0.8, step: 0.01, show: percent },
];

/** Bound the size of the two pictures kept in local storage. */
async function shrinkImage(file: File, maxSide: number): Promise<string> {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.getContext('2d')?.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas.toDataURL('image/jpeg', 0.85);
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function mountEffectsPanel(host: HTMLElement, options: EffectsPanelOptions): EffectsPanel {
  let effects: Effects = { ...options.initial };
  /** Redraws every control from `effects`. */
  const refreshers: (() => void)[] = [];

  const toggle = el('button', 'fx-toggle', 'Effects');
  toggle.type = 'button';
  toggle.setAttribute('aria-expanded', 'false');
  const body = el('div', 'fx-body');
  body.hidden = true;
  toggle.addEventListener('click', () => {
    body.hidden = !body.hidden;
    toggle.setAttribute('aria-expanded', String(!body.hidden));
  });
  const note = el('p', 'fx-note');

  function commit(change: Partial<Effects>, keepPreset = false): void {
    effects = { ...effects, ...change };
    if (!keepPreset) effects.preset = 'custom';
    note.textContent = saveEffects(effects)
      ? ''
      : 'Could not save these settings (the picture may be too large); they last until the page is closed.';
    options.onChange(effects);
    refresh();
  }

  function refresh(): void {
    for (const r of refreshers) r();
  }

  function row(label: string, control: HTMLElement, value?: HTMLElement): HTMLElement {
    const line = el('label', 'fx-row');
    line.append(el('span', 'fx-label', label), control);
    if (value) line.append(value);
    return line;
  }

  function section(title: string): HTMLElement {
    const box = el('fieldset', 'fx-section');
    box.append(el('legend', undefined, title));
    body.append(box);
    return box;
  }

  function sliders(box: HTMLElement, list: Slider[]): void {
    for (const s of list) {
      const input = el('input');
      input.type = 'range';
      input.min = String(s.min);
      input.max = String(s.max);
      input.step = String(s.step);
      input.dataset.fx = s.key;
      const value = el('span', 'fx-value');
      input.addEventListener('input', () => commit({ [s.key]: Number(input.value) }));
      refreshers.push(() => {
        input.value = String(effects[s.key]);
        value.textContent = s.show(effects[s.key]);
      });
      box.append(row(s.label, input, value));
    }
  }

  function select<T extends string>(
    box: HTMLElement,
    label: string,
    choices: Record<T, string>,
    read: () => string,
    write: (value: T) => void,
  ): HTMLSelectElement {
    const input = el('select');
    for (const [value, text] of Object.entries(choices) as [T, string][]) {
      const option = el('option', undefined, text);
      option.value = value;
      input.append(option);
    }
    input.addEventListener('change', () => write(input.value as T));
    refreshers.push(() => {
      input.value = read();
    });
    box.append(row(label, input));
    return input;
  }

  function color(box: HTMLElement, label: string, key: 'colorA' | 'colorB'): HTMLInputElement {
    const input = el('input');
    input.type = 'color';
    input.addEventListener('input', () => commit({ [key]: input.value }));
    refreshers.push(() => {
      input.value = effects[key];
    });
    box.append(row(label, input));
    return input;
  }

  // --- look ---------------------------------------------------------------------
  const looks = section('Look');
  select(
    looks,
    'Preset',
    { ...PRESET_NAMES, custom: 'Custom' } as Record<string, string>,
    () => (effects.preset in PRESET_NAMES ? effects.preset : 'custom'),
    (name) => {
      if (name === 'custom') return;
      const { skinImage, revealImage, revealMix, revealPosition } = effects;
      commit({ ...preset(name, options.defaults), skinImage, revealImage, revealMix, revealPosition }, true);
    },
  );

  const reveal = section('Note reveal');
  const controls = el('div', 'fx-inline');
  const aurora = el('button', undefined, 'Aurora');
  const upload = el('button', undefined, 'Choose image…');
  const remove = el('button', undefined, 'Remove');
  const source = el('input');
  source.type = 'file';
  source.accept = 'image/*';
  source.dataset.fx = 'revealImage';
  source.hidden = true;
  for (const button of [aurora, upload, remove]) button.type = 'button';
  controls.append(aurora, upload, remove, source);
  const preview = el('img', 'fx-preview');
  preview.alt = 'Picture visible inside rising notes';
  const settings = el('div', 'fx-reveal-settings');
  settings.append(preview);
  sliders(settings, [
    { key: 'revealMix', label: 'Image mix', min: 0, max: 1, step: 0.01, show: percent },
    { key: 'revealPosition', label: 'Crop position', min: 0, max: 1, step: 0.01, show: percent },
  ]);
  const error = el('p', 'fx-note');
  reveal.append(controls, settings, error);
  let selection = 0;
  function showImage(revealImage: string): void {
    selection++;
    error.textContent = '';
    commit({ revealImage, revealMix: 1, revealPosition: 0.5 });
  }
  aurora.addEventListener('click', () => showImage(AURORA_IMAGE));
  remove.addEventListener('click', () => showImage(''));
  upload.addEventListener('click', () => source.click());
  source.addEventListener('change', async () => {
    const picked = source.files?.[0];
    source.value = '';
    if (!picked) return;
    const request = ++selection;
    try {
      const url = await shrinkImage(picked, 1600);
      if (request === selection) showImage(url);
    } catch {
      if (request === selection) error.textContent = 'That image could not be read.';
    }
  });
  refreshers.push(() => {
    const { revealImage, revealPosition, fadeHeightM } = effects;
    settings.hidden = remove.hidden = !revealImage;
    aurora.setAttribute('aria-pressed', String(revealImage === AURORA_IMAGE));
    if (!revealImage) {
      preview.removeAttribute('src');
      return;
    }
    if (preview.getAttribute('src') !== revealImage) preview.src = revealImage;
    preview.style.aspectRatio = String(KEYBOARD_WIDTH_M / fadeHeightM);
    preview.style.objectPosition = `${percent(revealPosition)} ${percent(revealPosition)}`;
  });

  // --- bars -----------------------------------------------------------------------
  const bars = section('Light planes');
  select<ColorMode>(
    bars,
    'Colour',
    { single: 'One colour', gradient: 'Low to high blend', rainbow: 'Rainbow' },
    () => effects.colorMode,
    (mode) => commit({ colorMode: mode }),
  );
  const colorA = color(bars, 'Colour', 'colorA');
  const colorB = color(bars, 'High keys', 'colorB');
  refreshers.push(() => {
    const blend = effects.colorMode === 'gradient';
    (colorA.parentElement as HTMLElement).hidden = effects.colorMode === 'rainbow';
    (colorA.previousElementSibling as HTMLElement).textContent = blend ? 'Low keys' : 'Colour';
    (colorB.parentElement as HTMLElement).hidden = !blend;
  });
  sliders(bars, BAR_SLIDERS);

  // --- particles ------------------------------------------------------------------
  const sparks = section('Particles');
  sliders(sparks, PARTICLE_SLIDERS);
  select<ParticleStyle>(
    sparks,
    'Style',
    { sparkle: 'Sparkles', petal: 'Petals', mote: 'Glow motes' },
    () => effects.particleStyle,
    (style) => commit({ particleStyle: style }),
  );
  const ownColor = el('input');
  ownColor.type = 'checkbox';
  const particleColor = el('input');
  particleColor.type = 'color';
  ownColor.addEventListener('change', () =>
    commit({ particleColor: ownColor.checked ? particleColor.value || '#ffffff' : '' }),
  );
  particleColor.addEventListener('input', () => commit({ particleColor: particleColor.value }));
  refreshers.push(() => {
    ownColor.checked = effects.particleColor !== '';
    particleColor.disabled = effects.particleColor === '';
    if (effects.particleColor) particleColor.value = effects.particleColor;
  });
  const ownRow = el('div', 'fx-inline');
  ownRow.append(ownColor, particleColor);
  sparks.append(row('Own colour', ownRow));

  // --- keyboard -------------------------------------------------------------------
  const board = section('Keyboard');
  sliders(board, KEYBOARD_SLIDERS);
  const file = el('input');
  file.type = 'file';
  file.accept = 'image/*';
  file.hidden = true;
  const choose = el('button', undefined, 'Choose picture…');
  choose.type = 'button';
  const clearImage = el('button', undefined, 'Use colours');
  clearImage.type = 'button';
  choose.addEventListener('click', () => file.click());
  clearImage.addEventListener('click', () => commit({ skinImage: '' }));
  file.addEventListener('change', () => {
    const picked = file.files?.[0];
    file.value = '';
    if (!picked) return;
    shrinkImage(picked, 1024).then(
      (url) => commit({ skinImage: url, skin: effects.skin > 0 ? effects.skin : 0.5 }),
      () => {
        note.textContent = 'That picture could not be read.';
      },
    );
  });
  refreshers.push(() => {
    clearImage.hidden = effects.skinImage === '';
    choose.textContent = effects.skinImage ? 'Change picture…' : 'Choose picture…';
  });
  const imageRow = el('div', 'fx-inline');
  imageRow.append(choose, clearImage, file);
  board.append(row('Skin picture', imageRow));

  // --- picture --------------------------------------------------------------------
  const picture = section('Video');
  sliders(picture, PICTURE_SLIDERS);

  const reset = el('button', 'fx-reset', 'Reset to classic');
  reset.type = 'button';
  reset.addEventListener('click', () => {
    selection++;
    error.textContent = '';
    commit(preset('classic', options.defaults), true);
  });
  body.append(reset, note);

  host.append(toggle, body);
  refresh();

  return {
    get: () => ({ ...effects }),
    destroy() {
      toggle.remove();
      body.remove();
    },
  };
}
