/**
 * The look of the effects drawn over the video, as the user sets it in the
 * Effects panel: colours, glow, the thin light planes that rise from the
 * keys, particles, a skin over the keyboard, a rim light along it and a dim
 * over the picture. Kept in localStorage between visits.
 *
 * Pure apart from load/save: no three.js, no DOM.
 */

export type ColorMode = 'single' | 'gradient' | 'rainbow';
export type ParticleStyle = 'sparkle' | 'petal' | 'mote';
export const AURORA_IMAGE = '/aurora.svg';

export interface Effects {
  /** Name of the preset these started from ('custom' once changed). */
  preset: string;
  /** How bars are coloured: one colour, a blend from low to high keys, or a rainbow. */
  colorMode: ColorMode;
  /** Colours as #rrggbb. colorA is the single colour and the low end of the blend. */
  colorA: string;
  colorB: string;
  /** How white the middle of a bar burns, 0 (all colour) .. 1 (white). */
  core: number;
  /** Opacity of a bar's face, 0..1; below 1 the plane reads as glass. */
  opacity: number;
  /** Strength of the glow around a bar, 0..2. */
  glow: number;
  /** How far the glow reaches, metres. */
  glowReachM: number;
  /** Scale the width across each key without changing the slab depth. */
  barWidth: number;
  /** Thickness of a bar front to back, metres; 0 is a flat plane. */
  thicknessM: number;
  /** How fast bars rise, metres per second. */
  riseSpeedMps: number;
  /** Height above the keys at which a bar has faded out, metres. */
  fadeHeightM: number;
  /** One picture across the rising notes, or '' for ordinary light planes. */
  revealImage: string;
  /** Blend from the usual face to the picture. */
  revealMix: number;
  /** Position of the crop along the image's longer axis, 0..1. */
  revealPosition: number;
  /** Particles per note, 0 (none) .. 1 (a burst). */
  particles: number;
  particleStyle: ParticleStyle;
  /** Particle colour as #rrggbb, or '' to take the bar's colour. */
  particleColor: string;
  /** Opacity of the skin laid over the keyboard, 0 (none) .. 1. */
  skin: number;
  /** Picture for the skin as a data: URL, or '' for a blend of the two colours. */
  skinImage: string;
  /** How much a key's patch of skin lights up while its note sounds, 0..1. */
  keyLight: number;
  /** Rim light along the back and front edges of the keyboard, 0..1. */
  rim: number;
  /** How much the picture is darkened under the effects, 0..0.8. */
  dim: number;
}

const BASE: Omit<Effects, 'preset'> = {
  colorMode: 'single',
  colorA: '#a9d7f4',
  colorB: '#a9d7f4',
  core: 0.65,
  opacity: 1,
  glow: 0.55,
  glowReachM: 0.025,
  barWidth: 1,
  thicknessM: 0.001,
  riseSpeedMps: 0.18,
  fadeHeightM: 0.35,
  revealImage: '',
  revealMix: 1,
  revealPosition: 0.5,
  particles: 0,
  particleStyle: 'sparkle',
  particleColor: '',
  skin: 0,
  skinImage: '',
  keyLight: 0,
  rim: 0,
  dim: 0,
};

export const PRESETS: Record<string, Partial<Effects>> = {
  classic: {},
  ice: {
    colorMode: 'gradient',
    colorA: '#5fd3ff',
    colorB: '#b58cff',
    core: 0.55,
    opacity: 0.8,
    glow: 1.4,
    glowReachM: 0.06,
    particles: 0.5,
    particleStyle: 'sparkle',
    particleColor: '#bfe9ff',
    skin: 0.35,
    keyLight: 0.8,
    rim: 0.8,
    dim: 0.25,
  },
  sakura: {
    colorMode: 'gradient',
    colorA: '#ff8fc8',
    colorB: '#ffd1e8',
    core: 0.5,
    opacity: 0.75,
    glow: 1.2,
    particles: 0.7,
    particleStyle: 'petal',
    particleColor: '#ffb3d6',
    skin: 0.3,
    keyLight: 0.7,
    rim: 0.4,
    dim: 0.2,
  },
  twilight: {
    colorMode: 'gradient',
    colorA: '#7a5cff',
    colorB: '#3fb6ff',
    core: 0.4,
    opacity: 0.7,
    glow: 1.6,
    glowReachM: 0.07,
    particles: 0.6,
    particleStyle: 'mote',
    particleColor: '#b48cff',
    skin: 0.4,
    keyLight: 0.9,
    rim: 0.7,
    dim: 0.45,
  },
  rainbow: {
    colorMode: 'rainbow',
    core: 0.45,
    opacity: 0.85,
    glow: 1.3,
    particles: 0.4,
    particleStyle: 'sparkle',
    keyLight: 0.6,
    rim: 0.3,
    dim: 0.2,
  },
};

export const PRESET_NAMES: Record<string, string> = {
  classic: 'Classic white',
  ice: 'Ice',
  sakura: 'Sakura',
  twilight: 'Twilight',
  rainbow: 'Rainbow',
};

export function preset(name: string, defaults: Partial<Effects> = {}): Effects {
  const known = PRESETS[name] ? name : 'classic';
  return { ...BASE, ...defaults, ...PRESETS[known], preset: known };
}

/** Limits for every number, used to clean what comes back from storage. */
export const RANGES: Record<string, [number, number]> = {
  core: [0, 1],
  opacity: [0, 1],
  glow: [0, 2],
  glowReachM: [0.005, 0.15],
  barWidth: [0.5, 2],
  thicknessM: [0, 0.03],
  riseSpeedMps: [0.02, 0.6],
  fadeHeightM: [0.1, 1.5],
  revealMix: [0, 1],
  revealPosition: [0, 1],
  particles: [0, 1],
  skin: [0, 1],
  keyLight: [0, 1],
  rim: [0, 1],
  dim: [0, 0.8],
};

const COLOR = /^#[0-9a-f]{6}$/i;

/** `raw` cleaned into Effects: anything missing, out of range or of the wrong type is taken from `base`. */
export function sanitize(raw: unknown, base: Effects): Effects {
  const out: Effects = { ...base };
  if (!raw || typeof raw !== 'object') return out;
  const r = raw as Record<string, unknown>;
  for (const [key, [lo, hi]] of Object.entries(RANGES)) {
    const v = r[key];
    if (typeof v === 'number' && Number.isFinite(v)) {
      (out as unknown as Record<string, number>)[key] = Math.min(hi, Math.max(lo, v));
    }
  }
  for (const key of ['colorA', 'colorB'] as const) {
    if (typeof r[key] === 'string' && COLOR.test(r[key] as string)) out[key] = r[key] as string;
  }
  if (typeof r.particleColor === 'string' && (r.particleColor === '' || COLOR.test(r.particleColor))) {
    out.particleColor = r.particleColor;
  }
  if (r.colorMode === 'single' || r.colorMode === 'gradient' || r.colorMode === 'rainbow') {
    out.colorMode = r.colorMode;
  }
  if (r.particleStyle === 'sparkle' || r.particleStyle === 'petal' || r.particleStyle === 'mote') {
    out.particleStyle = r.particleStyle;
  }
  if (typeof r.skinImage === 'string' && (r.skinImage === '' || r.skinImage.startsWith('data:image/'))) {
    out.skinImage = r.skinImage;
  }
  if (r.revealImage === AURORA_IMAGE || r.revealImage === '' ||
      (typeof r.revealImage === 'string' && r.revealImage.startsWith('data:image/'))) {
    out.revealImage = r.revealImage;
  }
  if (typeof r.preset === 'string') out.preset = r.preset;
  return out;
}

/** #rrggbb -> [r, g, b] in 0..1. */
export function rgb(hex: string): [number, number, number] {
  const n = COLOR.test(hex) ? parseInt(hex.slice(1), 16) : 0xffffff;
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

const STORAGE_KEY = 'pmidi.effects.v1';

/**
 * The saved effects, or the classic look. `defaults` (from the page's URL
 * settings) seed the classic look, and any key in `forced` (set explicitly
 * in the URL) wins over what was saved.
 */
export function loadEffects(defaults: Partial<Effects> = {}, forced: Partial<Effects> = {}): Effects {
  const base = preset('classic', defaults);
  let saved: unknown = null;
  try {
    const text = globalThis.localStorage?.getItem(STORAGE_KEY);
    saved = text ? JSON.parse(text) : null;
  } catch {
    saved = null;
  }
  const look = sanitize(saved, base);
  // Older builds saved the complete preset, including the then-default
  // geometry. Refresh only an unmodified Classic. The panel marks edits
  // as custom, but a skin image is carried across preset changes.
  if (look.preset === 'classic') {
    const original = preset('classic', {
      colorA: '#ffffff', colorB: '#ffffff', core: 1, glow: 1, glowReachM: 0.05,
      thicknessM: 0.003, riseSpeedMps: 0.12, fadeHeightM: 0.55, skinImage: look.skinImage,
    });
    if (Object.entries(original).every(([key, value]) => look[key as keyof Effects] === value)) {
      return { ...base, skinImage: look.skinImage, ...forced };
    }
  }
  return { ...look, ...forced };
}

/** Returns false when the browser would not store it (an image too large, say). */
export function saveEffects(effects: Effects): boolean {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(effects));
    return true;
  } catch {
    return false;
  }
}
