import type { Calibration } from './keyboard/homography';

/** Source fractions, shared between the preview and both recording layers. */
export interface Framing {
  x: number;
  y: number;
  span: number;
}

export function keyboardFraming({ quad, up, videoWidth, videoHeight }: Calibration): Framing | null {
  const xs = quad.map(p => p.x / videoWidth);
  const ys = quad.map(p => p.y / videoHeight);
  const left = Math.min(...xs), right = Math.max(...xs);
  const top = Math.min(...ys), bottom = Math.max(...ys);
  // Leave room above the bass keys, below the wrists and on both ends.
  // Avoid enlarging a soft image more than ~22% or cropping tilted bars.
  if (up.y > -0.94 || left < 0 || right > 1 || top < 0 || bottom > 1) return null;
  const span = Math.max(0.82, (right - left) / 0.9, (bottom - top) / 0.76);
  if (!(span < 0.93)) return null;
  const bound = (v: number) => Math.max(0, Math.min(1 - span, v));
  return { x: bound((left + right - span) / 2), y: bound(bottom - span * 0.92), span };
}

/** Fade only the overlay in the final buffered frames. The source stays intact. */
export function endingOpacity(remainingMs: number, delayMs: number): number {
  if (delayMs < 100) return 1;
  const t = Math.max(0, Math.min(1, (remainingMs - 60) / Math.min(300, delayMs - 60)));
  return t * t * (3 - 2 * t);
}
