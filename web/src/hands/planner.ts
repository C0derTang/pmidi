/**
 * Where to look for hands in each video frame, and what to make of what was
 * found. No DOM and no model in here: rectangles in, rectangles out.
 *
 * The model's palm detector sees whatever it is given shrunk to 192 pixels,
 * so how well it finds a hand depends on how large the hand is in the piece
 * of the picture it is given. Measured on real 1920x1080 footage from above,
 * as the fraction of frames in which both hands were found:
 *
 *   - Hands about a tenth of the picture's width or more (all 88 keys across
 *     most of the picture): the whole frame, in the model's video mode, 96 to
 *     100%, at one model run per frame. The keyboard region as one crop and
 *     fixed tiles did no better, and tiles cost a run each.
 *   - The same footage shrunk to 60%: the whole frame 90%, and for a few
 *     notes the hand that played them was not seen at all. Shrunk to 45%:
 *     the whole frame 2% (one of the hands is never found). Tiles that follow
 *     each hand, with a sweep of the region for hands not yet found: 96% at
 *     both sizes, at about two model runs per frame.
 *
 * Hence strategy 4, the default: the whole frame when the keyboard is large
 * in the picture, following tiles when it is small.
 */

import {
  homographyFromQuad,
  project,
  type Calibration,
  type Pt,
} from '../keyboard/homography';
import { KEYBOARD_WIDTH_M, WHITE_KEY_LENGTH_M } from '../keyboard/layout';
import type { RawHand } from './detector';
import type { HandObservation } from './types';

/** A rectangle of the picture, in video pixels. */
export interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * How far the search region reaches beyond the keys, in key lengths (the
 * front-to-back length of a white key, 15 cm).
 */
export const REGION_MARGIN = {
  /** Behind the keys, over the fallboard: fingers on black keys, raised hands. */
  back: 0.6,
  /** Towards the player: the palm and the wrist of a hand on the keys. */
  front: 1.5,
  /** Past the lowest and highest keys. */
  side: 0.6,
};

export function wholePicture(width: number, height: number): Region {
  return { x: 0, y: 0, width, height };
}

/** `region` cut down to the picture, on whole pixels; null when nothing is left. */
export function clampRegion(region: Region, width: number, height: number): Region | null {
  const x0 = Math.max(0, Math.floor(region.x));
  const y0 = Math.max(0, Math.floor(region.y));
  const x1 = Math.min(width, Math.ceil(region.x + region.width));
  const y1 = Math.min(height, Math.ceil(region.y + region.height));
  if (!(x1 - x0 >= 1) || !(y1 - y0 >= 1)) return null;
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/**
 * The part of the picture worth searching for hands once the keyboard has
 * been found: the keys plus room around them for wrists and raised hands.
 * Works whichever way up the keyboard is in the picture.
 */
export function regionForCalibration(calibration: Calibration): Region {
  const { videoWidth, videoHeight } = calibration;
  const whole = wholePicture(videoWidth, videoHeight);
  let corners: Pt[];
  try {
    const m = homographyFromQuad(calibration.quad);
    const side = (REGION_MARGIN.side * WHITE_KEY_LENGTH_M) / KEYBOARD_WIDTH_M;
    const uv: [number, number][] = [
      [-side, -REGION_MARGIN.back],
      [1 + side, -REGION_MARGIN.back],
      [1 + side, 1 + REGION_MARGIN.front],
      [-side, 1 + REGION_MARGIN.front],
    ];
    // A point the projection sends behind the camera has no place in the
    // picture; a region cannot be made from it.
    if (uv.some(([u, v]) => m[6] * u + m[7] * v + m[8] <= 1e-6)) return whole;
    corners = uv.map(([u, v]) => project(m, u, v));
  } catch {
    return whole;
  }
  const xs = corners.map((p) => p.x);
  const ys = corners.map((p) => p.y);
  if (![...xs, ...ys].every(Number.isFinite)) return whole;
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return (
    clampRegion(
      { x, y, width: Math.max(...xs) - x, height: Math.max(...ys) - y },
      videoWidth,
      videoHeight,
    ) ?? whole
  );
}

/** All numbers, so each can be set from the URL as `?hands.<name>=<value>`. */
export type TrackerSettings = {
  /**
   * How frames are searched once the keyboard region is known:
   *   0  the whole picture, as one piece
   *   1  the keyboard region, as one piece
   *   2  fixed overlapping tiles across the region
   *   3  a tile that follows each hand, plus a sweep of the region for hands
   *      not yet found
   *   4  0 or 3, whichever suits how large the hands are in the picture
   *      (see `wholeMinRegion`)
   */
  strategy: number;
  /**
   * For strategy 4. The whole picture is searched as one piece when the
   * keyboard region is at least this thick, as a fraction of the picture's
   * longer side; hands are then large enough for the model to find at that
   * scale, and one piece per frame is the cheapest way. Below it, hands are
   * followed with tiles, which costs about twice as much and finds small
   * hands that the whole-picture search misses.
   */
  wholeMinRegion: number;
  /** Width of a sweep tile (and of a fixed tile) as a multiple of the region's height. */
  tileAspect: number;
  /** How much neighbouring tiles overlap, as a multiple of the region's height. */
  tileOverlap: number;
  /** Side of the tile that follows a hand, as a multiple of the hand's size. */
  followScale: number;
  /** Smallest side of a following tile, as a multiple of the region's height. */
  followMinSide: number;
  /** Sweep tiles searched per frame while a hand is missing. */
  sweepPerFrame: number;
  /** A followed hand not seen for this many analysed frames is given up. */
  lostAfterFrames: number;
  /** Every this many frames, sweep one tile even when all hands are followed. */
  resweepEvery: number;
  /** Lowest palm-detector score that counts as a hand. */
  minDetection: number;
  /** Lowest landmark-model "this is a hand" score that is kept. */
  minPresence: number;
  /** Most detection jobs per frame. */
  maxJobs: number;
};

export const DEFAULT_TRACKER_SETTINGS: TrackerSettings = {
  strategy: 4,
  wholeMinRegion: 0.24,
  tileAspect: 1.5,
  tileOverlap: 0.6,
  followScale: 2.4,
  followMinSide: 0.9,
  sweepPerFrame: 1,
  lostAfterFrames: 3,
  resweepEvery: 0,
  minDetection: 0.5,
  minPresence: 0.5,
  maxJobs: 3,
};

/** One piece of a frame to run the model on. */
export interface Job {
  rect: Region;
  /** Detector stream (see detector.ts): '' for unrelated pictures. */
  stream: string;
  /** What the job is for; the debug layer colours by it. */
  kind: 'whole' | 'fixed' | 'follow' | 'sweep';
}

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  cx: number;
  cy: number;
  /** The larger of width and height. */
  size: number;
}

export function boxOf(landmarks: readonly Pt[]): Box {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const p of landmarks) {
    if (p.x < x0) x0 = p.x;
    if (p.x > x1) x1 = p.x;
    if (p.y < y0) y0 = p.y;
    if (p.y > y1) y1 = p.y;
  }
  return { x0, y0, x1, y1, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, size: Math.max(x1 - x0, y1 - y0) };
}

/** A hand found in a crop, moved into whole-picture video pixels. */
export function toVideo(raw: RawHand, rect: Region): HandObservation {
  const landmarks: Pt[] = [];
  for (let i = 0; i + 1 < raw.points.length; i += 2) {
    landmarks.push({
      x: rect.x + raw.points[i] * rect.width,
      y: rect.y + raw.points[i + 1] * rect.height,
    });
  }
  return { landmarks, handedness: raw.handedness, score: raw.score };
}

/** Mean distance between corresponding landmarks of two hands. */
function meanDistance(a: HandObservation, b: HandObservation): number {
  const n = Math.min(a.landmarks.length, b.landmarks.length);
  if (n === 0) return Infinity;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += Math.hypot(a.landmarks[i].x - b.landmarks[i].x, a.landmarks[i].y - b.landmarks[i].y);
  }
  return sum / n;
}

/** Two detections this alike, relative to the hand's size, are one hand seen twice. */
const SAME_HAND = 0.35;

/**
 * Overlapping tiles see the same hand more than once: keep one of each,
 * preferring the higher score, and at most `maxHands` in all.
 */
export function mergeHands(hands: HandObservation[], maxHands: number): HandObservation[] {
  const sorted = [...hands].sort((a, b) => b.score - a.score);
  const kept: { hand: HandObservation; box: Box }[] = [];
  for (const hand of sorted) {
    if (hand.landmarks.length === 0) continue;
    const box = boxOf(hand.landmarks);
    const duplicate = kept.some((other) => {
      const scale = Math.max(box.size, other.box.size, 1);
      if (meanDistance(hand, other.hand) < SAME_HAND * scale) return true;
      // The same hand with its fingers assigned differently still sits in the same place.
      return Math.hypot(box.cx - other.box.cx, box.cy - other.box.cy) < 0.25 * scale;
    });
    if (!duplicate) kept.push({ hand, box });
  }
  return kept.slice(0, maxHands).map((entry) => entry.hand);
}

/** A rectangle of the given size centred as near (cx, cy) as the picture allows. */
export function tileAround(
  cx: number,
  cy: number,
  width: number,
  height: number,
  pictureWidth: number,
  pictureHeight: number,
): Region {
  const w = Math.min(Math.round(width), pictureWidth);
  const h = Math.min(Math.round(height), pictureHeight);
  const x = Math.min(Math.max(Math.round(cx - w / 2), 0), pictureWidth - w);
  const y = Math.min(Math.max(Math.round(cy - h / 2), 0), pictureHeight - h);
  return { x, y, width: w, height: h };
}

/**
 * Tiles covering `region` left to right (or top to bottom when it is taller
 * than wide), each `aspect` times as long as the region is thick,
 * neighbours overlapping by at least `overlap` times that thickness so that
 * a hand on a seam is whole in one of them.
 */
export function tilesAcross(region: Region, aspect: number, overlap: number): Region[] {
  const wide = region.width >= region.height;
  const thick = wide ? region.height : region.width;
  const long = wide ? region.width : region.height;
  const length = Math.min(long, Math.max(1, Math.round(thick * Math.max(aspect, 0.25))));
  if (length >= long) return [{ ...region }];
  const lap = Math.min(Math.max(overlap * thick, 0), length * 0.8);
  const count = Math.ceil((long - length) / (length - lap)) + 1;
  const step = (long - length) / (count - 1);
  const tiles: Region[] = [];
  for (let i = 0; i < count; i++) {
    const offset = Math.round(i * step);
    tiles.push(
      wide
        ? { x: region.x + offset, y: region.y, width: length, height: region.height }
        : { x: region.x, y: region.y + offset, width: region.width, height: length },
    );
  }
  return tiles;
}

function contains(rect: Region, x: number, y: number): boolean {
  return x >= rect.x && x <= rect.x + rect.width && y >= rect.y && y <= rect.y + rect.height;
}

/** Fraction of `a` that lies inside `b`. */
function coveredFraction(a: Region, b: Region): number {
  const w = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
  const h = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (a.width * a.height);
}

interface Followed {
  box: Box;
  /** Analysed frames since it was last seen. */
  missed: number;
}

export interface Planner {
  /** The picture's size; forgets everything when it changes. */
  setPicture(width: number, height: number): void;
  /** Search only here (null = everywhere). */
  setRegion(region: Region | null): void;
  /** The pieces of the next frame to run the model on. */
  plan(): Job[];
  /**
   * What the model found in each job of the last `plan()`, in job order.
   * Returns the hands of that frame in video pixels.
   */
  ingest(jobs: readonly Job[], found: readonly (readonly RawHand[])[]): HandObservation[];
  /** Forget every hand. */
  reset(): void;
  /** The search region in force, for drawing. */
  region(): Region | null;
  /** The strategy in force: 0 to 3 (see TrackerSettings). */
  strategy(): number;
}

export function createPlanner(
  maxHands: number,
  overrides: Partial<TrackerSettings> = {},
): Planner {
  const settings: TrackerSettings = { ...DEFAULT_TRACKER_SETTINGS, ...overrides };
  let pictureWidth = 0;
  let pictureHeight = 0;
  let region: Region | null = null;
  let tiles: Region[] = [];
  let followed: Followed[] = [];
  let sweepAt = 0;
  let frames = 0;
  /** The strategy in force: `settings.strategy` with 4 resolved and no region meaning 0. */
  let strategy = 0;

  function rebuild(): void {
    followed = [];
    sweepAt = 0;
    tiles = region ? tilesAcross(region, settings.tileAspect, settings.tileOverlap) : [];
    strategy = region ? Math.round(settings.strategy) : 0;
    if (region && strategy === 4) {
      const thick = Math.min(region.width, region.height);
      const large = thick >= settings.wholeMinRegion * Math.max(pictureWidth, pictureHeight);
      strategy = large ? 0 : 3;
    }
  }

  function followTile(box: Box): Region {
    const thick = region ? Math.min(region.width, region.height) : 0;
    const side = Math.max(settings.followScale * box.size, settings.followMinSide * thick, 32);
    return tileAround(box.cx, box.cy, side, side, pictureWidth, pictureHeight);
  }

  /** The next sweep tile not already mostly inside a tile that is being searched anyway. */
  function nextSweep(busy: readonly Region[]): Region | null {
    for (let tries = 0; tries < tiles.length; tries++) {
      const tile = tiles[sweepAt % tiles.length];
      sweepAt = (sweepAt + 1) % tiles.length;
      if (!busy.some((other) => coveredFraction(tile, other) > 0.8)) return tile;
    }
    return null;
  }

  function sweepFrom(x: number, y: number): void {
    let best = -1;
    let bestDistance = Infinity;
    tiles.forEach((tile, index) => {
      const d = Math.hypot(tile.x + tile.width / 2 - x, tile.y + tile.height / 2 - y);
      if (d < bestDistance) {
        bestDistance = d;
        best = index;
      }
    });
    if (best >= 0) sweepAt = best;
  }

  return {
    setPicture(width, height) {
      if (width === pictureWidth && height === pictureHeight) return;
      pictureWidth = width;
      pictureHeight = height;
      region = region && clampRegion(region, width, height);
      rebuild();
    },

    setRegion(next) {
      region = next && pictureWidth ? clampRegion(next, pictureWidth, pictureHeight) : next;
      rebuild();
    },

    plan() {
      if (!pictureWidth || !pictureHeight) return [];
      frames++;
      const whole = wholePicture(pictureWidth, pictureHeight);
      if (strategy <= 0 || !region) return [{ rect: whole, stream: 'whole', kind: 'whole' }];
      if (strategy === 1) return [{ rect: region, stream: 'region', kind: 'fixed' }];
      if (strategy === 2) {
        return tiles
          .slice(0, settings.maxJobs)
          .map((rect, index) => ({ rect, stream: `tile${index}`, kind: 'fixed' as const }));
      }

      const jobs: Job[] = [];
      for (const hand of followed) {
        const rect = followTile(hand.box);
        // Two hands close together are both whole in one tile: search it once.
        const shared = jobs.some(
          (job) =>
            contains(job.rect, hand.box.x0, hand.box.y0) &&
            contains(job.rect, hand.box.x1, hand.box.y1) &&
            coveredFraction(rect, job.rect) > 0.7,
        );
        if (!shared && jobs.length < settings.maxJobs) {
          jobs.push({ rect, stream: '', kind: 'follow' });
        }
      }
      const missing = followed.filter((hand) => hand.missed === 0).length < maxHands;
      const resweep = settings.resweepEvery > 0 && frames % Math.round(settings.resweepEvery) === 0;
      if (missing || resweep) {
        const want = missing ? Math.max(1, Math.round(settings.sweepPerFrame)) : 1;
        const busy = jobs.map((job) => job.rect);
        for (let i = 0; i < want && jobs.length < settings.maxJobs; i++) {
          const tile = nextSweep(busy);
          if (!tile) break;
          busy.push(tile);
          jobs.push({ rect: tile, stream: '', kind: 'sweep' });
        }
      }
      return jobs;
    },

    ingest(jobs, found) {
      const all: HandObservation[] = [];
      jobs.forEach((job, index) => {
        for (const raw of found[index] ?? []) all.push(toVideo(raw, job.rect));
      });
      const hands = mergeHands(all, maxHands);
      if (!region || strategy !== 3) return hands;

      // Carry each followed hand on to the nearest detection.
      const boxes = hands.map((hand) => boxOf(hand.landmarks));
      const taken = new Set<number>();
      const next: Followed[] = [];
      for (const hand of followed) {
        let best = -1;
        let bestDistance = Infinity;
        boxes.forEach((box, index) => {
          if (taken.has(index)) return;
          const d = Math.hypot(box.cx - hand.box.cx, box.cy - hand.box.cy);
          if (d < bestDistance) {
            bestDistance = d;
            best = index;
          }
        });
        if (best >= 0 && bestDistance < 2 * Math.max(hand.box.size, boxes[best].size)) {
          taken.add(best);
          next.push({ box: boxes[best], missed: 0 });
        } else if (hand.missed + 1 <= settings.lostAfterFrames) {
          next.push({ box: hand.box, missed: hand.missed + 1 });
          // Start looking where it was.
          if (hand.missed === 0) sweepFrom(hand.box.cx, hand.box.cy);
        }
      }
      boxes.forEach((box, index) => {
        if (!taken.has(index)) next.push({ box, missed: 0 });
      });
      // A newly found hand takes the place of one that is only being waited for.
      if (next.length > maxHands) {
        next.sort((a, b) => a.missed - b.missed);
        next.length = maxHands;
      }
      followed = next;
      return hands;
    },

    reset() {
      followed = [];
      sweepAt = 0;
    },

    region: () => region,
    strategy: () => strategy,
  };
}
