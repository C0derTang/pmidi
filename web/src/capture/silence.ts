/**
 * Keeps notes out of silence. When the input reads -∞ dB on the meter (below
 * its floor), nothing is being played: a note-on from around such a time is
 * not passed on, and notes still on are ended once the silence has lasted.
 *
 * Fed with every audio block's level and start time; pure, no clock.
 */

/** Below this the meter shows -∞ dB (see ui/hud.ts). */
export const SILENCE_DB = -60;
/** Notes still on are ended after the input has been silent this long, ms. */
export const SILENCE_RELEASE_MS = 250;
/** Cover the sequence timeline, including delayed same-key corrections. */
export const SILENCE_HISTORY_MS = 33_000;
/** Allow two blocks of jitter around the estimated attack. */
const ATTACK_WINDOW_MS = 64;

export function levelDb(rms: number): number {
  return rms > 0 ? 20 * Math.log10(Math.min(1, rms)) : -Infinity;
}

export interface SilenceGate {
  /** One audio block: its RMS level (0..1) and when it started, ms. */
  block(rms: number, startMs: number): void;
  /** Is there sound at the estimated strike or shortly after it? */
  allowsOn(timeMs: number): boolean;
  /** True once, when the silence has lasted `releaseMs`: time to end every note. */
  releaseDue(): boolean;
  reset(): void;
}

export function createSilenceGate(
  thresholdDb = SILENCE_DB,
  releaseMs = SILENCE_RELEASE_MS,
  blockMs = 0,
): SilenceGate {
  const blocks: { startMs: number; loud: boolean }[] = [];
  /** Start of the current run of silent blocks, or null while sound is coming in. */
  let silentSinceMs: number | null = null;
  let released = false;

  return {
    block(rms, startMs) {
      const loud = levelDb(rms) > thresholdDb;
      blocks.push({ startMs, loud });
      while (blocks[0].startMs < startMs - SILENCE_HISTORY_MS) blocks.shift();
      if (loud) {
        silentSinceMs = null;
        released = false;
      } else if (silentSinceMs === null) {
        silentSinceMs = startMs;
      }
    },

    allowsOn(timeMs) {
      if (blocks.length === 0) return true;
      // A later unrelated attack must not validate a backdated note in silence.
      for (let i = blocks.length - 1; i >= 0; i--) {
        const b = blocks[i];
        if (b.startMs + blockMs < timeMs) break;
        if (b.loud && b.startMs <= timeMs + ATTACK_WINDOW_MS) return true;
      }
      return false;
    },

    releaseDue() {
      if (released || silentSinceMs === null || blocks.length === 0) return false;
      const latest = blocks[blocks.length - 1].startMs + blockMs;
      if (latest - silentSinceMs < releaseMs) return false;
      released = true;
      return true;
    },

    reset() {
      blocks.length = 0;
      silentSinceMs = null;
      released = false;
    },
  };
}
