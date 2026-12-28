/**
 * Demo mode (`?demo=1`): a drawn keyboard and scripted notes, so bars can be
 * seen with no camera, microphone or server.
 *
 * The keyboard is drawn through the homography of the very quad the scene
 * hands back as its calibration, so bars land exactly on the drawn keys.
 *
 * `?demo=1&demoScript=off` shows the keyboard without the scripted notes
 * (tests use it to inject their own).
 */

import {
  DEFAULT_UP,
  homographyFromQuad,
  project,
  type Calibration,
  type Mat3,
  type Pt,
  type Quad,
} from './keyboard/homography';
import { KEYS, type KeyGeom } from './keyboard/layout';
import type { NoteEvent } from './protocol';

export interface DemoScene {
  /** Size of the scene in "video" pixels. */
  width: number;
  height: number;
  /** A picture of a keyboard that stands in for the camera image. */
  background: HTMLCanvasElement;
  /** Where the keyboard sits in that picture. */
  calibration: Calibration;
  /**
   * Begin emitting scripted note events (with `timeMs` from
   * `performance.now()`). Returns a function that stops them.
   */
  start(onNote: (event: NoteEvent) => void): () => void;
}

const WIDTH = 1280;
const HEIGHT = 720;

/** Low in the frame and slightly wider at the front, as a phone on a stand sees it. */
const QUAD: Quad = [
  { x: 150, y: 574 },
  { x: 1130, y: 574 },
  { x: 1176, y: 664 },
  { x: 104, y: 664 },
];

// ---------------------------------------------------------------- script

interface ScriptEvent {
  atMs: number;
  kind: 'on' | 'off';
  midi: number;
}

/**
 * The looped sequence. Covers: single notes, both ends of the keyboard (A0
 * and C8), a chord, overlapping notes, black keys, a rapidly repeated note
 * and a note held for more than four seconds.
 */
function buildScript(): { events: ScriptEvent[]; lengthMs: number } {
  const events: ScriptEvent[] = [];
  const note = (midi: number, startMs: number, durationMs: number): void => {
    events.push({ atMs: startMs, kind: 'on', midi });
    events.push({ atMs: startMs + durationMs, kind: 'off', midi });
  };

  // Single notes, starting at the two extremes.
  note(21, 0, 650); // A0
  note(108, 450, 650); // C8
  note(60, 1300, 380); // C4
  note(64, 1800, 380); // E4
  note(67, 2300, 380); // G4

  // A long bass note (4.6 s) under everything that follows.
  note(36, 2900, 4600); // C2

  // A chord.
  for (const midi of [55, 60, 64, 67, 72]) note(midi, 3100, 1100);

  // Overlapping notes: each starts well before the previous one ends.
  [62, 65, 69, 72, 76, 79].forEach((midi, i) => note(midi, 4600 + i * 260, 700));

  // Black keys.
  [54, 56, 58, 61, 63, 66, 68, 70].forEach((midi, i) => note(midi, 6500 + i * 210, 330));

  // One note repeated quickly, the last few re-struck with no note-off
  // between them.
  for (let i = 0; i < 7; i++) note(84, 8500 + i * 130, 85);
  for (let i = 0; i < 4; i++) events.push({ atMs: 9500 + i * 150, kind: 'on', midi: 86 });
  events.push({ atMs: 10100, kind: 'off', midi: 86 });

  // Close on a wide chord that includes both extremes again.
  for (const midi of [21, 33, 45, 57, 61, 64, 69, 81, 108]) note(midi, 10700, 1500);

  events.sort((a, b) => a.atMs - b.atMs);
  return { events, lengthMs: 13200 };
}

function startScript(onNote: (event: NoteEvent) => void): () => void {
  const { events, lengthMs } = buildScript();
  const sounding = new Set<number>();
  let loopStartMs = performance.now() + 400;
  let next = 0;

  const emit = (kind: 'on' | 'off', midi: number, timeMs: number): void => {
    if (kind === 'on') sounding.add(midi);
    else sounding.delete(midi);
    onNote({ kind, midi, timeMs });
  };

  // Events carry their scheduled time, not the time the timer happened to
  // fire, so the bars are as even as the script whatever the timer does.
  const pump = (): void => {
    const now = performance.now();
    // After a long stall (a background tab), do not replay what was missed.
    if (now - loopStartMs > lengthMs * 2) {
      for (const midi of [...sounding]) emit('off', midi, now);
      loopStartMs = now;
      next = 0;
    }
    for (;;) {
      if (next >= events.length) {
        loopStartMs += lengthMs;
        next = 0;
      }
      const event = events[next];
      const timeMs = loopStartMs + event.atMs;
      if (timeMs > now) break;
      emit(event.kind, event.midi, timeMs);
      next++;
    }
  };

  const timer = setInterval(pump, 20);
  return () => {
    clearInterval(timer);
    const now = performance.now();
    for (const midi of [...sounding]) emit('off', midi, now);
  };
}

// ---------------------------------------------------------------- picture

function tracePolygon(ctx: CanvasRenderingContext2D, points: Pt[]): void {
  ctx.beginPath();
  points.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
  ctx.closePath();
}

function keyOutline(m: Mat3, key: KeyGeom, inset = 0): Pt[] {
  return [
    project(m, key.u0 + inset, key.v0),
    project(m, key.u1 - inset, key.v0),
    project(m, key.u1 - inset, key.v1),
    project(m, key.u0 + inset, key.v1),
  ];
}

function drawKeyboard(ctx: CanvasRenderingContext2D, m: Mat3): void {
  // A dark room; the bars rise into it.
  const room = ctx.createLinearGradient(0, 0, 0, HEIGHT);
  room.addColorStop(0, '#07080b');
  room.addColorStop(0.7, '#101218');
  room.addColorStop(1, '#0a0b0e');
  ctx.fillStyle = room;
  ctx.fillRect(0, 0, WIDTH, HEIGHT);

  const backLeft = project(m, 0, 0);
  const backRight = project(m, 1, 0);
  const frontLeft = project(m, 0, 1);
  const frontRight = project(m, 1, 1);

  // Cheek blocks and key slip around the keys.
  const drop = 26;
  ctx.fillStyle = '#16181e';
  tracePolygon(ctx, [
    { x: backLeft.x - 26, y: backLeft.y - 4 },
    { x: backRight.x + 26, y: backRight.y - 4 },
    { x: frontRight.x + 34, y: frontRight.y + drop + 12 },
    { x: frontLeft.x - 34, y: frontLeft.y + drop + 12 },
  ]);
  ctx.fill();

  // Felt strip where the keys meet the fallboard.
  ctx.strokeStyle = '#5a1f24';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(backLeft.x, backLeft.y - 2.5);
  ctx.lineTo(backRight.x, backRight.y - 2.5);
  ctx.stroke();

  // Front faces of the white keys.
  ctx.fillStyle = '#8f8a80';
  tracePolygon(ctx, [
    frontLeft,
    frontRight,
    { x: frontRight.x, y: frontRight.y + drop },
    { x: frontLeft.x, y: frontLeft.y + drop },
  ]);
  ctx.fill();

  // White key tops: one sheet, then the gaps between keys.
  const tops = ctx.createLinearGradient(0, backLeft.y, 0, frontLeft.y);
  tops.addColorStop(0, '#b9b6ae');
  tops.addColorStop(1, '#e4e1d8');
  ctx.fillStyle = tops;
  tracePolygon(ctx, [backLeft, backRight, frontRight, frontLeft]);
  ctx.fill();

  ctx.strokeStyle = 'rgba(20, 20, 24, 0.75)';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (const key of KEYS) {
    if (key.isBlack || key.u0 === 0) continue;
    const top = project(m, key.u0, 0);
    const bottom = project(m, key.u0, 1);
    ctx.moveTo(top.x, top.y);
    ctx.lineTo(bottom.x, bottom.y + drop);
  }
  ctx.stroke();

  // Black keys, with a lighter top surface to give them some height.
  for (const key of KEYS) {
    if (!key.isBlack) continue;
    ctx.fillStyle = '#0b0b0d';
    tracePolygon(ctx, keyOutline(m, key));
    ctx.fill();
    const width = key.u1 - key.u0;
    const top = [
      project(m, key.u0 + width * 0.16, 0),
      project(m, key.u1 - width * 0.16, 0),
      project(m, key.u1 - width * 0.16, key.v1 * 0.9),
      project(m, key.u0 + width * 0.16, key.v1 * 0.9),
    ];
    ctx.fillStyle = '#26272c';
    tracePolygon(ctx, top);
    ctx.fill();
  }
}

export function createDemoScene(): DemoScene {
  const background = document.createElement('canvas');
  background.width = WIDTH;
  background.height = HEIGHT;
  const ctx = background.getContext('2d');
  if (ctx) drawKeyboard(ctx, homographyFromQuad(QUAD));

  const scripted =
    typeof location === 'undefined' ||
    new URLSearchParams(location.search).get('demoScript') !== 'off';

  return {
    width: WIDTH,
    height: HEIGHT,
    background,
    calibration: {
      quad: QUAD.map((p) => ({ ...p })) as Quad,
      up: { ...DEFAULT_UP },
      videoWidth: WIDTH,
      videoHeight: HEIGHT,
    },
    start: (onNote) => (scripted ? startScript(onNote) : () => {}),
  };
}
