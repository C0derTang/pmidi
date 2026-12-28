/**
 * Sample every new video picture, even if it arrives on the "wrong" display
 * tick. A 30 Hz camera on a 60 Hz display can take 1, 2 or 3 ticks between
 * pictures. Allow a frame of jitter while still limiting sustained 60 Hz
 * input to the requested rate. A canvas (demo) has no source clock.
 */
export class CaptureCadence {
  private nextMs = -Infinity;
  private previousStamp: number | undefined;

  constructor(private readonly frameMs: number) {}

  take(nowMs: number, stamp?: number): boolean {
    if (stamp !== undefined && stamp === this.previousStamp) return false;
    const tolerance = stamp === undefined ? 4 : this.frameMs;
    if (nowMs < this.nextMs - tolerance) return false;
    // After a stall, resume here. Never race to catch up on missed frames.
    if (this.nextMs < nowMs - this.frameMs) this.nextMs = nowMs;
    this.nextMs += this.frameMs;
    this.previousStamp = stamp;
    return true;
  }
}

/**
 * Chrome timestamps each encoded canvas image when it is delivered, so even
 * a steady camera gets alternating short/long frames on a busy display.
 * Average over five pictures, reflecting at the ends to keep the first and
 * last timestamps fixed. Bound each correction independently: no cumulative
 * drift against audio, and real gaps in the camera remain gaps.
 */
export function smoothVideoTimes(times: number[], frameTicks: number): number[] {
  const last = times.length - 1;
  if (last < 4 || !(frameTicks > 0)) return times;
  const limit = Math.floor(frameTicks * 0.6);
  function at(i: number): number {
    if (i < 0) return 2 * times[0] - times[-i];
    if (i > last) return 2 * times[last] - times[2 * last - i];
    return times[i];
  }
  return times.map((t, i) => {
    const mean = Math.round((at(i - 2) + at(i - 1) + t + at(i + 1) + at(i + 2)) / 5);
    return Math.max(t - limit, Math.min(t + limit, mean));
  });
}
