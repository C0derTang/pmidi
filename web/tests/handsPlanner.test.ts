import { describe, expect, it } from 'vitest';
import type { RawHand } from '../src/hands/detector';
import {
  boxOf,
  clampRegion,
  createPlanner,
  DEFAULT_TRACKER_SETTINGS,
  mergeHands,
  regionForCalibration,
  tileAround,
  tilesAcross,
  toVideo,
  type Region,
} from '../src/hands/planner';
import { regionForCalibration as exported } from '../src/hands/handTracker';
import type { Calibration, Quad } from '../src/keyboard/homography';
import { LANDMARKS_PER_HAND, type HandObservation } from '../src/hands/types';

const W = 1920;
const H = 1080;

function calibration(quad: Quad, videoWidth = W, videoHeight = H): Calibration {
  return { quad, up: { x: 0, y: -1 }, videoWidth, videoHeight };
}

/** Keys across the middle of the picture, player at the bottom: 1400 x 160 px. */
const MIDDLE: Quad = [
  { x: 250, y: 450 },
  { x: 1650, y: 450 },
  { x: 1650, y: 610 },
  { x: 250, y: 610 },
];

/** A hand as the model reports it: 21 points spread over a box, 0..1 in its crop. */
function raw(cx: number, cy: number, size: number, score = 0.9): RawHand {
  const points = new Float32Array(LANDMARKS_PER_HAND * 2);
  for (let i = 0; i < LANDMARKS_PER_HAND; i++) {
    points[i * 2] = cx + ((i % 5) / 4 - 0.5) * size;
    points[i * 2 + 1] = cy + (Math.floor(i / 5) / 4 - 0.5) * size;
  }
  return { points, handedness: 'Right', score };
}

/** The same in video pixels. */
function seen(cx: number, cy: number, size: number, score = 0.9): HandObservation {
  return toVideo(raw(cx, cy, size, score), { x: 0, y: 0, width: 1, height: 1 });
}

function inside(inner: Region, outer: Region): boolean {
  return (
    inner.x >= outer.x &&
    inner.y >= outer.y &&
    inner.x + inner.width <= outer.x + outer.width &&
    inner.y + inner.height <= outer.y + outer.height
  );
}

describe('settings', () => {
  it('are all numbers, so that each can be set from the URL', () => {
    for (const value of Object.values(DEFAULT_TRACKER_SETTINGS)) {
      expect(typeof value).toBe('number');
    }
  });
});

describe('regionForCalibration', () => {
  it('is what handTracker exports to the page', () => {
    expect(exported).toBe(regionForCalibration);
  });

  it('covers the keys with room for wrists below and raised hands above', () => {
    const region = regionForCalibration(calibration(MIDDLE));
    // Key length is 160 px: at least half of that above, well over one below.
    expect(region.y).toBeLessThanOrEqual(450 - 80);
    expect(region.y).toBeGreaterThan(450 - 200);
    expect(region.y + region.height).toBeGreaterThanOrEqual(610 + 200);
    expect(region.y + region.height).toBeLessThan(610 + 330);
    // And past both ends of the keyboard.
    expect(region.x).toBeLessThan(250 - 50);
    expect(region.x + region.width).toBeGreaterThan(1650 + 50);
    expect(inside(region, { x: 0, y: 0, width: W, height: H })).toBe(true);
  });

  it('puts the wrist room on the player side when the camera is on the far side', () => {
    // Turned half round: back edge at the bottom, low keys on the right.
    const turned: Quad = [
      { x: 1650, y: 610 },
      { x: 250, y: 610 },
      { x: 250, y: 450 },
      { x: 1650, y: 450 },
    ];
    const region = regionForCalibration(calibration(turned));
    const above = 450 - region.y;
    const below = region.y + region.height - 610;
    expect(above).toBeGreaterThan(200);
    expect(below).toBeLessThan(above);
    expect(below).toBeGreaterThanOrEqual(80);
  });

  it('follows a keyboard that runs up the picture', () => {
    const upright: Quad = [
      { x: 700, y: 1000 },
      { x: 700, y: 100 },
      { x: 800, y: 100 },
      { x: 800, y: 1000 },
    ];
    const region = regionForCalibration(calibration(upright));
    expect(region.height).toBeGreaterThan(region.width);
    expect(region.x).toBeLessThan(700 - 40);
    // The player is on the right here.
    expect(region.x + region.width).toBeGreaterThan(800 + 120);
  });

  it('is cut to the picture and lies on whole pixels', () => {
    const low: Quad = [
      { x: 20.5, y: 695.2 },
      { x: 1870, y: 712 },
      { x: 1892, y: 937 },
      { x: 0, y: 930 },
    ];
    const region = regionForCalibration(calibration(low));
    expect(region).toEqual({ x: 0, y: region.y, width: W, height: H - region.y });
    expect(Number.isInteger(region.y)).toBe(true);
    expect(region.y).toBeLessThan(695 - 100);
  });

  it('falls back to the whole picture for a quad it cannot use', () => {
    const p = { x: 100, y: 100 };
    expect(regionForCalibration(calibration([p, p, p, p]))).toEqual({
      x: 0,
      y: 0,
      width: W,
      height: H,
    });
    // So strong a perspective that the wrist room would be behind the camera.
    const steep: Quad = [
      { x: 900, y: 300 },
      { x: 1020, y: 300 },
      { x: 1900, y: 900 },
      { x: 20, y: 900 },
    ];
    const region = regionForCalibration(calibration(steep));
    expect(inside(region, { x: 0, y: 0, width: W, height: H })).toBe(true);
    expect(region.width).toBeGreaterThan(0);
  });
});

describe('clampRegion', () => {
  it('cuts to the picture and returns null when nothing is left', () => {
    expect(clampRegion({ x: -10.5, y: 5.2, width: 50, height: 2000 }, 100, 80)).toEqual({
      x: 0,
      y: 5,
      width: 40,
      height: 75,
    });
    expect(clampRegion({ x: 200, y: 0, width: 50, height: 50 }, 100, 80)).toBeNull();
  });
});

describe('tilesAcross', () => {
  const region: Region = { x: 140, y: 353, width: 1624, height: 490 };

  it('covers the region end to end with tiles of the wanted shape', () => {
    const tiles = tilesAcross(region, 1.5, 0.6);
    expect(tiles.length).toBeGreaterThan(1);
    expect(tiles[0].x).toBe(region.x);
    const last = tiles[tiles.length - 1];
    expect(last.x + last.width).toBe(region.x + region.width);
    for (const tile of tiles) {
      expect(tile.width).toBe(735);
      expect(tile.y).toBe(region.y);
      expect(tile.height).toBe(region.height);
    }
  });

  it('overlaps neighbours by at least the overlap asked for', () => {
    const tiles = tilesAcross(region, 1.5, 0.6);
    for (let i = 1; i < tiles.length; i++) {
      const overlap = tiles[i - 1].x + tiles[i - 1].width - tiles[i].x;
      expect(overlap).toBeGreaterThanOrEqual(Math.floor(0.6 * region.height) - 1);
    }
  });

  it('is one tile when a tile is as long as the region', () => {
    expect(tilesAcross(region, 4, 0.6)).toEqual([region]);
  });

  it('runs down a region that is taller than wide', () => {
    const tall: Region = { x: 600, y: 0, width: 300, height: 1000 };
    const tiles = tilesAcross(tall, 1.5, 0.5);
    expect(tiles.length).toBeGreaterThan(1);
    for (const tile of tiles) {
      expect(tile.x).toBe(600);
      expect(tile.width).toBe(300);
      expect(tile.height).toBe(450);
    }
    const last = tiles[tiles.length - 1];
    expect(last.y + last.height).toBe(1000);
  });
});

describe('tileAround', () => {
  it('is centred where asked, and pushed back inside the picture at its edges', () => {
    expect(tileAround(500, 500, 200, 200, W, H)).toEqual({ x: 400, y: 400, width: 200, height: 200 });
    expect(tileAround(30, 1070, 200, 200, W, H)).toEqual({ x: 0, y: 880, width: 200, height: 200 });
    expect(tileAround(500, 500, 4000, 4000, W, H)).toEqual({ x: 0, y: 0, width: W, height: H });
  });
});

describe('toVideo', () => {
  it('moves landmarks from a crop into whole-picture pixels', () => {
    const points = new Float32Array(LANDMARKS_PER_HAND * 2);
    points[0] = 0.5;
    points[1] = 0.25;
    points[40] = 1;
    points[41] = 1;
    const hand = toVideo({ points, handedness: 'Left', score: 0.7 }, { x: 100, y: 200, width: 400, height: 300 });
    expect(hand.landmarks.length).toBe(LANDMARKS_PER_HAND);
    expect(hand.landmarks[0]).toEqual({ x: 300, y: 275 });
    expect(hand.landmarks[20]).toEqual({ x: 500, y: 500 });
    expect(hand.handedness).toBe('Left');
    expect(hand.score).toBeCloseTo(0.7);
  });
});

describe('mergeHands', () => {
  it('keeps one of a hand seen in two overlapping tiles, the better-scoring one', () => {
    const merged = mergeHands([seen(500, 600, 200, 0.8), seen(504, 598, 204, 0.95), seen(1100, 600, 200, 0.9)], 2);
    expect(merged.length).toBe(2);
    expect(merged.map((hand) => hand.score).sort()).toEqual([0.9, 0.95].map((x) => expect.closeTo(x, 5)));
    expect(merged.map((hand) => Math.round(boxOf(hand.landmarks).cx)).sort((a, b) => a - b)).toEqual([504, 1100]);
  });

  it('keeps two hands that are side by side', () => {
    expect(mergeHands([seen(500, 600, 200), seen(690, 600, 200)], 2).length).toBe(2);
  });

  it('keeps at most the number of hands asked for, best first', () => {
    const merged = mergeHands([seen(300, 600, 150, 0.6), seen(900, 600, 150, 0.9), seen(1500, 600, 150, 0.8)], 2);
    expect(merged.map((hand) => Math.round(boxOf(hand.landmarks).cx))).toEqual([900, 1500]);
  });
});

describe('planner', () => {
  const region = regionForCalibration(calibration(MIDDLE));

  function planner(strategy: number, extra: Partial<typeof DEFAULT_TRACKER_SETTINGS> = {}) {
    const made = createPlanner(2, { strategy, ...extra });
    made.setPicture(W, H);
    made.setRegion(region);
    return made;
  }

  /** What the model would find in each job, given where the hands really are. */
  function look(jobs: readonly { rect: Region }[], hands: { cx: number; cy: number; size: number }[]): RawHand[][] {
    return jobs.map(({ rect }) =>
      hands
        .filter(
          (hand) =>
            hand.cx - hand.size / 2 >= rect.x &&
            hand.cx + hand.size / 2 <= rect.x + rect.width &&
            hand.cy - hand.size / 2 >= rect.y &&
            hand.cy + hand.size / 2 <= rect.y + rect.height,
        )
        .map((hand) =>
          raw((hand.cx - rect.x) / rect.width, (hand.cy - rect.y) / rect.height, hand.size / Math.max(rect.width, rect.height)),
        ),
    );
  }

  it('plans nothing before it knows the size of the picture', () => {
    expect(createPlanner(2).plan()).toEqual([]);
  });

  it('searches the whole picture until there is a region', () => {
    const made = createPlanner(2, { strategy: 3 });
    made.setPicture(W, H);
    expect(made.plan()).toEqual([{ rect: { x: 0, y: 0, width: W, height: H }, stream: 'whole', kind: 'whole' }]);
    made.setRegion(region);
    made.setRegion(null);
    expect(made.plan()[0].kind).toBe('whole');
  });

  it('strategy 0 searches the whole picture, strategy 1 the region, each as one stream', () => {
    expect(planner(0).plan()).toEqual([{ rect: { x: 0, y: 0, width: W, height: H }, stream: 'whole', kind: 'whole' }]);
    expect(planner(1).plan()).toEqual([{ rect: region, stream: 'region', kind: 'fixed' }]);
  });

  it('strategy 4, the default, searches the whole picture when the hands are large in it', () => {
    expect(DEFAULT_TRACKER_SETTINGS.strategy).toBe(4);
    // Keys 160 px long in a picture 1920 px wide: the region is about 500 px thick.
    const made = createPlanner(2);
    made.setPicture(W, H);
    made.setRegion(region);
    expect(made.strategy()).toBe(0);
    expect(made.plan()).toEqual([{ rect: { x: 0, y: 0, width: W, height: H }, stream: 'whole', kind: 'whole' }]);
  });

  it('strategy 4 follows the hands with tiles when they are small in the picture', () => {
    // The same keyboard at half the size: keys 80 px long.
    const small = regionForCalibration(
      calibration([
        { x: 600, y: 500 },
        { x: 1300, y: 500 },
        { x: 1300, y: 580 },
        { x: 600, y: 580 },
      ]),
    );
    const made = createPlanner(2);
    made.setRegion(small);
    made.setPicture(W, H);
    expect(made.strategy()).toBe(3);
    const jobs = made.plan();
    expect(jobs.length).toBeGreaterThan(0);
    expect(jobs.every((job) => job.kind === 'sweep' && inside(job.rect, small))).toBe(true);
    // And back, when the keyboard turns out to be large after all.
    made.setRegion(region);
    expect(made.strategy()).toBe(0);
    made.setRegion(null);
    expect(made.strategy()).toBe(0);
  });

  it('strategy 4 can be told where the line is', () => {
    const made = planner(4, { wholeMinRegion: 0.5 });
    expect(made.strategy()).toBe(3);
  });

  it('strategy 2 searches fixed tiles, each a stream of its own', () => {
    const jobs = planner(2, { tileAspect: 2.2 }).plan();
    expect(jobs.length).toBe(2);
    expect(new Set(jobs.map((job) => job.stream)).size).toBe(2);
    expect(jobs.every((job) => job.stream !== '' && inside(job.rect, region))).toBe(true);
  });

  it('reports hands in video pixels whatever the crop', () => {
    const made = planner(1);
    const jobs = made.plan();
    const hands = made.ingest(jobs, look(jobs, [{ cx: 700, cy: 600, size: 180 }]));
    expect(hands.length).toBe(1);
    const box = boxOf(hands[0].landmarks);
    expect(box.cx).toBeCloseTo(700, 0);
    expect(box.cy).toBeCloseTo(600, 0);
    expect(box.size).toBeCloseTo(180, 0);
  });

  describe('strategy 3', () => {
    const left = { cx: 700, cy: 600, size: 180 };
    const right = { cx: 1250, cy: 590, size: 180 };

    it('sweeps the region until it has found the hands, then follows them', () => {
      const made = planner(3);
      let found = 0;
      let frames = 0;
      while (found < 2 && frames < 20) {
        const jobs = made.plan();
        expect(jobs.length).toBeGreaterThan(0);
        expect(jobs.every((job) => job.stream === '')).toBe(true);
        found = made.ingest(jobs, look(jobs, [left, right])).length;
        frames++;
      }
      expect(found).toBe(2);
      // One sweep of the region is all it takes.
      expect(frames).toBeLessThanOrEqual(tilesAcross(region, DEFAULT_TRACKER_SETTINGS.tileAspect, DEFAULT_TRACKER_SETTINGS.tileOverlap).length);

      const jobs = made.plan();
      expect(jobs.map((job) => job.kind)).toEqual(['follow', 'follow']);
      for (const [index, hand] of [left, right].entries()) {
        const rect = jobs[index].rect;
        expect(Math.abs(rect.x + rect.width / 2 - hand.cx)).toBeLessThan(2);
        expect(rect.width).toBe(rect.height);
        // The hand is large in its tile, with room to move before it leaves.
        expect(hand.size / rect.width).toBeGreaterThan(0.3);
        expect(hand.size / rect.width).toBeLessThan(0.6);
      }
    });

    function settle(made: ReturnType<typeof planner>, hands: (typeof left)[]): void {
      for (let i = 0; i < 12; i++) {
        const jobs = made.plan();
        made.ingest(jobs, look(jobs, hands));
      }
    }

    it('keeps up with a hand that moves', () => {
      const made = planner(3);
      settle(made, [left, right]);
      const moving = { ...right };
      for (let i = 0; i < 30; i++) {
        moving.cx += i < 12 ? -25 : 25;
        const jobs = made.plan();
        expect(jobs.length).toBeLessThanOrEqual(2);
        expect(made.ingest(jobs, look(jobs, [left, moving])).length).toBe(2);
      }
    });

    it('searches one tile for two hands that are close together', () => {
      const made = planner(3);
      const near = { cx: 800, cy: 600, size: 180 };
      settle(made, [left, near]);
      const jobs = made.plan();
      expect(jobs.length).toBe(1);
      expect(made.ingest(jobs, look(jobs, [left, near])).length).toBe(2);
    });

    it('waits a few frames for a hand it lost, sweeping meanwhile, then lets it go', () => {
      const made = planner(3, { lostAfterFrames: 3 });
      settle(made, [left, right]);
      // The frame in which the right hand is first missed was planned before that was known.
      const first = made.plan();
      expect(first.map((job) => job.kind)).toEqual(['follow', 'follow']);
      expect(made.ingest(first, look(first, [left])).length).toBe(1);
      for (let i = 0; i < 3; i++) {
        const jobs = made.plan();
        expect(jobs.filter((job) => job.kind === 'follow').length).toBe(2);
        expect(jobs.filter((job) => job.kind === 'sweep').length).toBe(1);
        expect(made.ingest(jobs, look(jobs, [left])).length).toBe(1);
      }
      const later = made.plan();
      expect(later.filter((job) => job.kind === 'follow').length).toBe(1);
      expect(later.filter((job) => job.kind === 'sweep').length).toBe(1);
    });

    it('finds again, by sweeping, a hand that jumped out of its tile', () => {
      const made = planner(3);
      settle(made, [left, right]);
      const jumped = { cx: 1650, cy: 600, size: 180 };
      let frames = 0;
      let found = 0;
      while (found < 2 && frames < 20) {
        const jobs = made.plan();
        found = made.ingest(jobs, look(jobs, [left, jumped])).length;
        frames++;
      }
      expect(found).toBe(2);
      expect(frames).toBeLessThanOrEqual(6);
    });

    it('never asks for more jobs than allowed, or for a crop outside the picture', () => {
      const made = planner(3, { maxJobs: 2, sweepPerFrame: 3 });
      const picture = { x: 0, y: 0, width: W, height: H };
      const hands = [{ cx: 60, cy: 1040, size: 180 }, right];
      for (let i = 0; i < 40; i++) {
        const jobs = made.plan();
        expect(jobs.length).toBeLessThanOrEqual(2);
        for (const job of jobs) {
          expect(inside(job.rect, picture)).toBe(true);
          expect(job.rect.width).toBeGreaterThan(0);
          expect(Number.isInteger(job.rect.x) && Number.isInteger(job.rect.width)).toBe(true);
        }
        made.ingest(jobs, look(jobs, i % 7 === 0 ? [] : hands));
      }
    });

    it('starts over when the region or the picture changes, and on reset', () => {
      const made = planner(3);
      settle(made, [left, right]);
      expect(made.plan().every((job) => job.kind === 'follow')).toBe(true);
      made.reset();
      expect(made.plan().every((job) => job.kind === 'sweep')).toBe(true);
      settle(made, [left, right]);
      made.setRegion({ ...region, width: region.width - 10 });
      expect(made.plan().every((job) => job.kind === 'sweep')).toBe(true);
      settle(made, [left, right]);
      made.setPicture(1280, 720);
      const jobs = made.plan();
      expect(jobs.every((job) => job.kind === 'sweep')).toBe(true);
      expect(jobs.every((job) => inside(job.rect, { x: 0, y: 0, width: 1280, height: 720 }))).toBe(true);
    });
  });
});
