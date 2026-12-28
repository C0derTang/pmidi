/**
 * Saving the calibration between visits. The parsing is a plain function so
 * it can be tested without a browser; the `localStorage` wrappers never throw.
 */

import { isValidQuad, type Calibration, type Pt, type Quad } from '../keyboard/homography';
import { unitVector } from './geometry';

export const STORAGE_KEY = 'pmidi.calibration';
const FORMAT_VERSION = 1;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parsePoint(value: unknown): Pt | null {
  if (!isRecord(value)) return null;
  const { x, y } = value;
  if (typeof x !== 'number' || typeof y !== 'number') return null;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return { x, y };
}

export function serializeCalibration(calibration: Calibration): string {
  return JSON.stringify({
    version: FORMAT_VERSION,
    videoWidth: calibration.videoWidth,
    videoHeight: calibration.videoHeight,
    quad: calibration.quad.map((p) => ({ x: p.x, y: p.y })),
    up: { x: calibration.up.x, y: calibration.up.y },
  });
}

/**
 * Turn stored text back into a calibration for a video of the given size.
 * Returns null for anything that is not exactly that: no text, broken JSON,
 * another format version, another video size, missing or non-finite numbers,
 * an `up` with no direction, or a quad that fails `isValidQuad`.
 */
export function parseCalibration(
  text: string | null | undefined,
  videoWidth: number,
  videoHeight: number,
): Calibration | null {
  if (typeof text !== 'string' || text === '') return null;
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return null;
  }
  if (!isRecord(data)) return null;
  if (data.version !== FORMAT_VERSION) return null;
  if (data.videoWidth !== videoWidth || data.videoHeight !== videoHeight) return null;
  if (!Array.isArray(data.quad) || data.quad.length !== 4) return null;
  const corners = data.quad.map(parsePoint);
  if (corners.some((p) => p === null)) return null;
  const quad = corners as Quad;
  if (!isValidQuad(quad)) return null;
  const rawUp = parsePoint(data.up);
  const up = rawUp && unitVector(rawUp);
  if (!up) return null;
  return { quad, up, videoWidth, videoHeight };
}

function storage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

// Cameras can share a resolution and still show completely different angles.
function storageKey(source: string): string {
  return source ? STORAGE_KEY + '.' + source : STORAGE_KEY;
}

/** Read a saved calibration for this source and video size, or null. */
export function loadCalibration(videoWidth: number, videoHeight: number, source = ''): Calibration | null {
  try {
    return parseCalibration(storage()?.getItem(storageKey(source)), videoWidth, videoHeight);
  } catch {
    return null;
  }
}

export function saveCalibration(calibration: Calibration, source = ''): void {
  try {
    storage()?.setItem(storageKey(source), serializeCalibration(calibration));
  } catch {
    // Storage full or disabled: the calibration simply is not remembered.
  }
}

export function clearCalibration(source = ''): void {
  try {
    storage()?.removeItem(storageKey(source));
  } catch {
    // Nothing to clear.
  }
}
