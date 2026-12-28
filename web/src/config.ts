/**
 * Tunable settings. Lead-owned: feature branches read these, they do not
 * edit this file. Any value can be overridden from the URL, for example
 * `?riseSpeedMps=0.2&barOffsetMs=80`.
 */

export interface Config {
  /** Note server WebSocket URL. */
  serverUrl: string;
  /** How fast bars rise, in real-world metres per second. */
  riseSpeedMps: number;
  /** Height above the keys, in metres, over which a bar fades from 1 to 0. */
  fadeHeightM: number;
  /** Thickness of a bar front to back, in metres: thin, so it reads as a plane of light. */
  barDepthM: number;
  /**
   * Shift applied to every note time, in ms. Positive delays the bars, to
   * line them up with video that arrives later than the audio.
   */
  barOffsetMs: number;
  /** Opacity of the key wireframe while playing (0 hides it). */
  wireframeOpacity: number;
  /** 1 tracks the hands in the video and uses them to check the notes; 0 does not. */
  hands: number;
  /** 1 draws the hand landmarks over the video, for checking the tracker. */
  showHands: number;
  /**
   * 1 finds the player in the video so that, when the camera is on the
   * player's side of the keyboard, they stay in front of the bars; 0 does not.
   */
  person: number;
  /** Frames per second of recordings. */
  recordFps: number;
}

const defaults: Config = {
  serverUrl: 'ws://localhost:8765/ws',
  riseSpeedMps: 0.18,
  fadeHeightM: 0.35,
  barDepthM: 0.001,
  barOffsetMs: 0,
  wireframeOpacity: 0.35,
  hands: 1,
  showHands: 0,
  person: 1,
  recordFps: 30,
};

function fromUrl(base: Config): Config {
  if (typeof location === 'undefined') return base;
  const params = new URLSearchParams(location.search);
  const out: Config = { ...base };
  for (const key of Object.keys(base) as (keyof Config)[]) {
    const raw = params.get(key);
    if (raw === null) continue;
    if (typeof base[key] === 'number') {
      const n = Number(raw);
      if (Number.isFinite(n)) (out[key] as number) = n;
    } else {
      (out[key] as string) = raw;
    }
  }
  return out;
}

export const config: Config = fromUrl(defaults);

/**
 * Numeric settings of some part of the page, overridden from the URL as
 * `?<prefix><name>=<value>`: with prefix `fusion.`, `?fusion.gateKeys=3`.
 */
export function overridesFromUrl<T extends object>(prefix: string, defaults: T): T {
  if (typeof location === 'undefined') return { ...defaults };
  const params = new URLSearchParams(location.search);
  const out = { ...defaults } as Record<string, unknown>;
  for (const [key, value] of Object.entries(defaults)) {
    const raw = params.get(prefix + key);
    if (raw === null || typeof value !== 'number') continue;
    const n = Number(raw);
    if (Number.isFinite(n)) out[key] = n;
  }
  return out as T;
}
