// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  clearCalibration,
  createCalibration,
  loadCalibration,
  saveCalibration,
  type CalibrationController,
  type CalibrationStep,
} from '../src/calibration/calibration';
import { STORAGE_KEY } from '../src/calibration/storage';
import { DEFAULT_UP, isValidQuad, type Calibration, type Quad } from '../src/keyboard/homography';
import { KEYBOARD_WIDTH_M, WHITE_KEY_LENGTH_M } from '../src/keyboard/layout';

const W = 1280;
const H = 720;
const SVG_NS = 'http://www.w3.org/2000/svg';

const QUAD: Quad = [
  { x: 100, y: 400 },
  { x: 1100, y: 400 },
  { x: 1100, y: 520 },
  { x: 100, y: 520 },
];

function calibrationOf(quad: Quad = QUAD): Calibration {
  return {
    quad: quad.map((p) => ({ ...p })) as Quad,
    up: { ...DEFAULT_UP },
    videoWidth: W,
    videoHeight: H,
  };
}

interface Harness {
  svg: SVGSVGElement;
  controller: CalibrationController;
  changes: (Calibration | null)[];
  steps: CalibrationStep[];
}

let harness: Harness;

function mount(): Harness {
  const svg = document.createElementNS(SVG_NS, 'svg');
  document.body.appendChild(svg);
  const changes: (Calibration | null)[] = [];
  const steps: CalibrationStep[] = [];
  const controller = createCalibration({
    svg,
    videoWidth: W,
    videoHeight: H,
    // jsdom has no layout: let client coordinates be video pixels.
    clientToVideo: (x, y) => ({ x, y }),
    onChange: (calibration) => changes.push(calibration),
    onStep: (step) => steps.push(step),
  });
  return { svg, controller, changes, steps };
}

function find(selector: string): Element {
  const found = harness.svg.querySelector(selector);
  if (!found) throw new Error(`nothing matches ${selector}`);
  return found;
}

function isShown(element: Element): boolean {
  for (let node: Element | null = element; node; node = node.parentElement) {
    if (node.getAttribute('display') === 'none') return false;
  }
  return true;
}

function pointer(
  target: Element,
  type: string,
  x: number,
  y: number,
  init: PointerEventInit = {},
): PointerEvent {
  const event = new PointerEvent(type, {
    bubbles: true,
    cancelable: true,
    clientX: x,
    clientY: y,
    pointerId: 1,
    button: 0,
    buttons: type === 'pointerup' ? 0 : 1,
    ...init,
  });
  target.dispatchEvent(event);
  return event;
}

/** The hit area of a corner handle, as a real pointer would find it. */
function handle(index: number): Element {
  return find(`.pmidi-cal-handle[data-corner="${index}"] .pmidi-cal-hit`);
}

function click(x: number, y: number): void {
  const target = find('.pmidi-cal-catch');
  pointer(target, 'pointerdown', x, y);
  pointer(target, 'pointerup', x, y);
}

function drag(target: Element, from: [number, number], ...to: [number, number][]): void {
  pointer(target, 'pointerdown', from[0], from[1]);
  for (const [x, y] of to) pointer(target, 'pointermove', x, y);
  const last = to[to.length - 1] ?? from;
  pointer(target, 'pointerup', last[0], last[1]);
}

function key(
  name: string,
  init: KeyboardEventInit = {},
  target: EventTarget = window,
): KeyboardEvent {
  const event = new KeyboardEvent('keydown', {
    key: name,
    bubbles: true,
    cancelable: true,
    ...init,
  });
  target.dispatchEvent(event);
  return event;
}

function quad(): Quad {
  const current = harness.controller.current();
  if (!current) throw new Error('no calibration');
  return current.quad;
}

beforeEach(() => {
  localStorage.clear();
  harness = mount();
});

afterEach(() => {
  harness.controller.destroy();
  document.body.innerHTML = '';
});

describe('two-click flow', () => {
  it('starts idle with nothing to show and no callbacks', () => {
    const { controller, changes, steps } = harness;
    expect(controller.step()).toBe('idle');
    expect(controller.current()).toBeNull();
    expect(changes).toEqual([]);
    expect(steps).toEqual([]);
    expect(isShown(find('.pmidi-cal-wire'))).toBe(false);
    expect(isShown(find('.pmidi-cal-edit'))).toBe(false);
  });

  it('edit() without a calibration waits for the left end', () => {
    const { controller, steps, changes } = harness;
    controller.edit();
    expect(controller.step()).toBe('left');
    expect(steps).toEqual(['left']);
    expect(changes).toEqual([]);
    expect(isShown(find('.pmidi-cal-catch'))).toBe(true);
    expect(isShown(handle(0))).toBe(false);
  });

  it('goes left -> right -> adjust and proposes a quad from the two clicks', () => {
    const { controller, steps, changes } = harness;
    controller.edit();
    click(100, 500);
    expect(controller.step()).toBe('right');
    expect(controller.current()).toBeNull();
    expect(changes).toEqual([]);
    // The first click is marked while waiting for the second.
    expect(isShown(handle(3))).toBe(true);
    expect(isShown(handle(0))).toBe(false);

    click(1100, 500);
    expect(controller.step()).toBe('adjust');
    expect(steps).toEqual(['left', 'right', 'adjust']);
    expect(changes).toHaveLength(1);
    const result = changes[0];
    expect(result).toBe(controller.current());
    expect(result?.videoWidth).toBe(W);
    expect(result?.videoHeight).toBe(H);
    expect(result?.up).toEqual({ x: 0, y: -1 });
    const depth = 1000 * (WHITE_KEY_LENGTH_M / KEYBOARD_WIDTH_M);
    expect(result?.quad[3]).toEqual({ x: 100, y: 500 });
    expect(result?.quad[2]).toEqual({ x: 1100, y: 500 });
    expect(result?.quad[0].x).toBeCloseTo(100, 9);
    expect(result?.quad[0].y).toBeCloseTo(500 - depth, 9);
    expect(result?.quad[1].x).toBeCloseTo(1100, 9);
    expect(result?.quad[1].y).toBeCloseTo(500 - depth, 9);
    for (let i = 0; i < 4; i++) expect(isShown(handle(i))).toBe(true);
    expect(isShown(find('.pmidi-cal-catch'))).toBe(false);
  });

  it('the calibration already exists when onStep reports adjust', () => {
    const seen: boolean[] = [];
    harness.controller.destroy();
    const svg = document.createElementNS(SVG_NS, 'svg');
    document.body.appendChild(svg);
    const controller: CalibrationController = createCalibration({
      svg,
      videoWidth: W,
      videoHeight: H,
      clientToVideo: (x, y) => ({ x, y }),
      onStep: (step) => {
        if (step === 'adjust') seen.push(controller.current() !== null);
      },
    });
    harness = { svg, controller, changes: [], steps: [] };
    controller.edit();
    click(100, 500);
    click(1100, 500);
    expect(seen).toEqual([true]);
  });

  it('respects click order when the left end is on the right of the picture', () => {
    harness.controller.edit();
    click(1100, 300);
    click(100, 300);
    expect(quad()[3]).toEqual({ x: 1100, y: 300 });
    expect(quad()[2]).toEqual({ x: 100, y: 300 });
    expect(isValidQuad(quad())).toBe(true);
  });

  it('ignores a second click on top of the first', () => {
    const { controller, steps, changes } = harness;
    controller.edit();
    click(400, 400);
    click(403, 401);
    expect(controller.step()).toBe('right');
    expect(controller.current()).toBeNull();
    expect(changes).toEqual([]);
    click(900, 400);
    expect(controller.step()).toBe('adjust');
    expect(steps).toEqual(['left', 'right', 'adjust']);
  });

  it('ignores other mouse buttons', () => {
    harness.controller.edit();
    const target = find('.pmidi-cal-catch');
    pointer(target, 'pointerdown', 300, 300, { button: 2, buttons: 2 });
    expect(harness.controller.step()).toBe('left');
  });

  it('previews the quad under the pointer before the second click', () => {
    const { controller, changes } = harness;
    controller.edit();
    click(100, 500);
    expect(isShown(find('.pmidi-cal-wire'))).toBe(false);
    pointer(find('.pmidi-cal-catch'), 'pointermove', 900, 480, { buttons: 0 });
    expect(isShown(find('.pmidi-cal-wire'))).toBe(true);
    expect(isShown(find('.pmidi-cal-body'))).toBe(true);
    // Still only a preview.
    expect(controller.current()).toBeNull();
    expect(changes).toEqual([]);
    controller.stop();
    expect(isShown(find('.pmidi-cal-wire'))).toBe(false);
  });
});

describe('set, edit, reset, stop', () => {
  it('set() stores a copy, reports it, and does not enter edit mode', () => {
    const { controller, changes, steps } = harness;
    const input = calibrationOf();
    controller.set(input);
    expect(controller.step()).toBe('idle');
    expect(steps).toEqual([]);
    expect(changes).toEqual([input]);
    expect(controller.current()).toEqual(input);
    input.quad[0].x = 999;
    expect(controller.current()?.quad[0].x).toBe(100);
    expect(isShown(find('.pmidi-cal-wire'))).toBe(true);
    expect(isShown(find('.pmidi-cal-edit'))).toBe(false);
  });

  it('set() normalises the bar direction', () => {
    harness.controller.set({ ...calibrationOf(), up: { x: 3, y: -4 } });
    expect(harness.controller.current()?.up).toEqual({ x: 0.6, y: -0.8 });
    harness.controller.set({ ...calibrationOf(), up: { x: 0, y: 0 } });
    expect(harness.controller.current()?.up).toEqual({ x: 0, y: -1 });
  });

  it('set(null) clears the calibration', () => {
    const { controller, changes } = harness;
    controller.set(calibrationOf());
    controller.set(null);
    expect(controller.current()).toBeNull();
    expect(changes[changes.length - 1]).toBeNull();
    expect(isShown(find('.pmidi-cal-wire'))).toBe(false);
  });

  it('set() rejects a quad that is not convex', () => {
    const bowTie: Quad = [QUAD[0], QUAD[2], QUAD[1], QUAD[3]];
    expect(() => harness.controller.set(calibrationOf(bowTie))).toThrow();
    expect(harness.controller.current()).toBeNull();
  });

  it('set() while editing keeps the step in line with what exists', () => {
    const { controller, steps } = harness;
    controller.edit();
    controller.set(calibrationOf());
    expect(controller.step()).toBe('adjust');
    controller.set(null);
    expect(controller.step()).toBe('left');
    expect(steps).toEqual(['left', 'adjust', 'left']);
  });

  it('edit() with a calibration goes straight to adjust', () => {
    const { controller, steps, changes } = harness;
    controller.set(calibrationOf());
    controller.edit();
    expect(controller.step()).toBe('adjust');
    expect(steps).toEqual(['adjust']);
    expect(changes).toHaveLength(1);
    for (let i = 0; i < 4; i++) expect(isShown(handle(i))).toBe(true);
    expect(isShown(find('.pmidi-cal-up-head'))).toBe(true);
  });

  it('reset() discards the calibration and starts again from left', () => {
    const { controller, steps, changes } = harness;
    controller.set(calibrationOf());
    controller.edit();
    controller.reset();
    expect(controller.step()).toBe('left');
    expect(controller.current()).toBeNull();
    expect(steps).toEqual(['adjust', 'left']);
    expect(changes).toEqual([calibrationOf(), null]);
    expect(isShown(find('.pmidi-cal-wire'))).toBe(false);
    expect(isShown(handle(0))).toBe(false);
  });

  it('reset() forgets a tilted bar direction', () => {
    const { controller } = harness;
    controller.set({ ...calibrationOf(), up: { x: 0.6, y: -0.8 } });
    controller.reset();
    click(100, 500);
    click(1100, 500);
    expect(controller.current()?.up).toEqual({ x: 0, y: -1 });
  });

  it('stop() hides the handles, keeps calibration and wireframe, and ignores the pointer', () => {
    const { controller, steps, changes } = harness;
    controller.set(calibrationOf());
    controller.edit();
    controller.stop();
    expect(controller.step()).toBe('idle');
    expect(steps).toEqual(['adjust', 'idle']);
    expect(controller.current()).toEqual(calibrationOf());
    expect(isShown(find('.pmidi-cal-wire'))).toBe(true);
    expect(isShown(find('.pmidi-cal-edit'))).toBe(false);
    expect(isShown(handle(0))).toBe(false);

    // Even an event that somehow reaches a handle or the keyboard does nothing.
    drag(handle(0), [100, 400], [150, 350]);
    key('ArrowLeft');
    expect(controller.current()).toEqual(calibrationOf());
    expect(changes).toHaveLength(1);
  });

  it('stop() in the middle of the two clicks forgets the first click', () => {
    const { controller } = harness;
    controller.edit();
    click(100, 500);
    controller.stop();
    expect(controller.step()).toBe('idle');
    expect(controller.current()).toBeNull();
    controller.edit();
    expect(controller.step()).toBe('left');
    expect(isShown(handle(3))).toBe(false);
  });

  it('stop() in the middle of a drag ends the drag', () => {
    const { controller } = harness;
    controller.set(calibrationOf());
    controller.edit();
    pointer(handle(0), 'pointerdown', 100, 400);
    pointer(handle(0), 'pointermove', 120, 380);
    controller.stop();
    controller.edit();
    pointer(handle(0), 'pointermove', 200, 300);
    expect(quad()[0]).toEqual({ x: 120, y: 380 });
  });

  it('current() is the same object until something changes', () => {
    const { controller } = harness;
    controller.set(calibrationOf());
    const first = controller.current();
    expect(controller.current()).toBe(first);
    controller.edit();
    drag(handle(0), [100, 400], [120, 380]);
    expect(controller.current()).not.toBe(first);
    // What was handed out earlier is not edited behind the caller's back.
    expect(first?.quad[0]).toEqual({ x: 100, y: 400 });
  });
});

describe('adjusting', () => {
  beforeEach(() => {
    harness.controller.set(calibrationOf());
    harness.controller.edit();
    harness.changes.length = 0;
    harness.steps.length = 0;
  });

  it('dragging a handle moves that corner and reports every move', () => {
    const { changes } = harness;
    const target = handle(0);
    pointer(target, 'pointerdown', 100, 400);
    expect(changes).toHaveLength(0);
    pointer(target, 'pointermove', 110, 390);
    pointer(target, 'pointermove', 150, 350);
    pointer(target, 'pointerup', 150, 350);
    expect(changes).toHaveLength(2);
    expect(changes[0]?.quad[0]).toEqual({ x: 110, y: 390 });
    expect(changes[1]?.quad[0]).toEqual({ x: 150, y: 350 });
    expect(quad().slice(1)).toEqual(QUAD.slice(1));
    // After release the pointer no longer drags anything.
    pointer(target, 'pointermove', 300, 300, { buttons: 0 });
    expect(quad()[0]).toEqual({ x: 150, y: 350 });
    expect(harness.steps).toEqual([]);
  });

  it('a handle grabbed off-centre does not jump to the pointer', () => {
    drag(handle(1), [1105, 396], [1125, 376]);
    expect(quad()[1]).toEqual({ x: 1120, y: 380 });
  });

  it('only the pointer that started a drag continues it', () => {
    const target = handle(0);
    pointer(target, 'pointerdown', 100, 400, { pointerId: 5 });
    pointer(target, 'pointermove', 300, 300, { pointerId: 6 });
    expect(quad()[0]).toEqual({ x: 100, y: 400 });
    pointer(target, 'pointermove', 120, 380, { pointerId: 5 });
    expect(quad()[0]).toEqual({ x: 120, y: 380 });
    pointer(target, 'pointerup', 120, 380, { pointerId: 5 });
  });

  it('refuses a drag that would make the quad invalid and keeps the last valid one', () => {
    const { changes } = harness;
    const target = handle(0);
    pointer(target, 'pointerdown', 100, 400);
    pointer(target, 'pointermove', 140, 380);
    expect(changes).toHaveLength(1);
    // Through the front edge and out the other side: inside out.
    pointer(target, 'pointermove', 600, 700);
    // Past the opposite corner: a bow-tie.
    pointer(target, 'pointermove', 1250, 600);
    // Into the quad beyond its diagonal: concave.
    pointer(target, 'pointermove', 900, 500);
    expect(changes).toHaveLength(1);
    expect(quad()[0]).toEqual({ x: 140, y: 380 });
    expect(isValidQuad(quad())).toBe(true);
    // Back in valid territory the drag carries on.
    pointer(target, 'pointermove', 90, 410);
    pointer(target, 'pointerup', 90, 410);
    expect(changes).toHaveLength(2);
    expect(quad()[0]).toEqual({ x: 90, y: 410 });
  });

  it('keeps handles inside the video', () => {
    drag(handle(0), [100, 400], [-500, -500]);
    expect(quad()[0]).toEqual({ x: 0, y: 0 });
    drag(handle(2), [1100, 520], [5000, 5000]);
    expect(quad()[2]).toEqual({ x: W, y: H });
  });

  it('dragging the body moves the whole quad and stops at the border', () => {
    const body = find('.pmidi-cal-body');
    drag(body, [600, 460], [650, 430]);
    expect(quad()).toEqual(QUAD.map((p) => ({ x: p.x + 50, y: p.y - 30 })));
    // 130 pixels of room on the right, 230 below.
    drag(body, [650, 430], [5000, 5000]);
    expect(quad()).toEqual(QUAD.map((p) => ({ x: p.x + 180, y: p.y + 200 })));
  });

  it('arrow keys nudge the handle touched last by one pixel, ten with Shift', () => {
    const { changes } = harness;
    pointer(handle(2), 'pointerdown', 1100, 520);
    pointer(handle(2), 'pointerup', 1100, 520);
    expect(changes).toHaveLength(0);
    expect(find('.pmidi-cal-handle[data-active]').getAttribute('data-corner')).toBe('2');

    expect(key('ArrowRight').defaultPrevented).toBe(true);
    expect(quad()[2]).toEqual({ x: 1101, y: 520 });
    key('ArrowDown', { shiftKey: true });
    expect(quad()[2]).toEqual({ x: 1101, y: 530 });
    key('ArrowLeft', { shiftKey: true });
    key('ArrowUp');
    expect(quad()[2]).toEqual({ x: 1091, y: 529 });
    expect(quad()[0]).toEqual(QUAD[0]);
    expect(changes).toHaveLength(4);
  });

  it('arrow keys move the whole quad after the body was touched', () => {
    const body = find('.pmidi-cal-body');
    pointer(body, 'pointerdown', 600, 460);
    pointer(body, 'pointerup', 600, 460);
    key('ArrowUp', { shiftKey: true });
    expect(quad()).toEqual(QUAD.map((p) => ({ x: p.x, y: p.y - 10 })));
  });

  it('a nudge that would make the quad invalid is refused', () => {
    harness.controller.set(
      calibrationOf([
        { x: 100, y: 400 },
        { x: 1100, y: 400 },
        { x: 1100, y: 520 },
        { x: 600, y: 461 },
      ]),
    );
    harness.changes.length = 0;
    pointer(handle(3), 'pointerdown', 600, 461);
    pointer(handle(3), 'pointerup', 600, 461);
    // One pixel up puts the corner on the line between its neighbours.
    key('ArrowUp');
    expect(quad()[3]).toEqual({ x: 600, y: 461 });
    expect(harness.changes).toEqual([]);
  });

  it('leaves the arrow keys alone in form controls and with modifiers', () => {
    const select = document.createElement('select');
    document.body.appendChild(select);
    expect(key('ArrowRight', {}, select).defaultPrevented).toBe(false);
    expect(key('ArrowRight', { metaKey: true }).defaultPrevented).toBe(false);
    expect(key('ArrowRight', { ctrlKey: true }).defaultPrevented).toBe(false);
    expect(key('w').defaultPrevented).toBe(false);
    expect(quad()).toEqual(QUAD);
  });

  it('F puts the back edge on the other side of the front edge', () => {
    key('f');
    expect(quad()[0].y).toBeCloseTo(640, 9);
    expect(quad()[1].y).toBeCloseTo(640, 9);
    expect(quad()[2]).toEqual(QUAD[2]);
    expect(quad()[3]).toEqual(QUAD[3]);
    key('f');
    expect(quad()[0].y).toBeCloseTo(400, 9);
  });

  it('dragging the arrow sets the bar direction as a unit vector', () => {
    const { controller, changes } = harness;
    const head = find('.pmidi-cal-up-head .pmidi-cal-hit');
    // The arrow starts at the middle of the back edge (600, 400), 64 px long.
    pointer(head, 'pointerdown', 600, 336);
    pointer(head, 'pointermove', 664, 336);
    pointer(head, 'pointerup', 664, 336);
    const up = controller.current()?.up;
    expect(up?.x).toBeCloseTo(Math.SQRT1_2, 9);
    expect(up?.y).toBeCloseTo(-Math.SQRT1_2, 9);
    expect(changes).toHaveLength(1);
    expect(controller.current()?.quad).toEqual(QUAD);

    // Too close to the arrow's foot there is no clear direction: ignored.
    pointer(head, 'pointerdown', 645, 355);
    pointer(head, 'pointermove', 604, 403);
    pointer(head, 'pointerup', 604, 403);
    expect(changes).toHaveLength(1);
  });

  it('double-clicking the arrow resets the bar direction to straight up', () => {
    const { controller, changes } = harness;
    controller.set({ ...calibrationOf(), up: { x: 0.6, y: -0.8 } });
    changes.length = 0;
    find('.pmidi-cal-up-head .pmidi-cal-hit').dispatchEvent(
      new MouseEvent('dblclick', { bubbles: true }),
    );
    expect(controller.current()?.up).toEqual({ x: 0, y: -1 });
    expect(changes).toHaveLength(1);
  });
});

describe('wireframe', () => {
  function keys(): Element[] {
    return [...harness.svg.querySelectorAll('.pmidi-cal-key')];
  }

  it('has one polygon per key, drawn through the calibration', () => {
    harness.controller.set(calibrationOf());
    expect(keys()).toHaveLength(88);
    expect(harness.svg.querySelectorAll('.pmidi-cal-key[data-black]')).toHaveLength(36);
    expect(keys()[0].getAttribute('data-midi')).toBe('21');
    expect(keys()[87].getAttribute('data-midi')).toBe('108');
    // A0 starts at the quad's back-left corner and ends at its front-left.
    const a0 = keys()[0].getAttribute('points')?.split(' ') ?? [];
    expect(a0[0]).toBe('100,400');
    expect(a0[a0.length - 1]).toBe('100,520');
    // The second key is A#0, a black key that stops short of the front edge.
    expect(keys()[1].hasAttribute('data-black')).toBe(true);
    const points = keys()[1].getAttribute('points') ?? '';
    const ys = points.split(' ').map((p) => Number(p.split(',')[1]));
    expect(Math.max(...ys)).toBeCloseTo(475.6, 1);
  });

  it('is shown and hidden independently of edit mode', () => {
    const { controller } = harness;
    const wire = find('.pmidi-cal-wire');
    controller.set(calibrationOf());
    expect(isShown(wire)).toBe(true);
    expect(wire.getAttribute('opacity')).toBe('1');
    controller.setWireframe(true, 0.35);
    expect(wire.getAttribute('opacity')).toBe('0.35');
    controller.setWireframe(false);
    expect(isShown(wire)).toBe(false);
    controller.edit();
    expect(isShown(wire)).toBe(false);
    expect(isShown(handle(0))).toBe(true);
    controller.setWireframe(true);
    expect(isShown(wire)).toBe(true);
    expect(wire.getAttribute('opacity')).toBe('1');
    controller.stop();
    expect(isShown(wire)).toBe(true);
  });

  it('catches up with changes made while it was hidden', () => {
    const { controller } = harness;
    controller.set(calibrationOf());
    controller.setWireframe(false);
    controller.set(calibrationOf(QUAD.map((p) => ({ x: p.x + 10, y: p.y })) as Quad));
    controller.setWireframe(true);
    expect(keys()[0].getAttribute('points')?.startsWith('110,400')).toBe(true);
  });

  it('updates the same elements during a drag instead of rebuilding them', () => {
    const { controller } = harness;
    controller.set(calibrationOf());
    controller.edit();
    const before = keys();
    const pointsBefore = before[40].getAttribute('points');
    drag(handle(0), [100, 400], [160, 360]);
    const after = keys();
    expect(after).toHaveLength(88);
    after.forEach((element, i) => expect(element).toBe(before[i]));
    expect(after[40].getAttribute('points')).not.toBe(pointsBefore);
  });

  it('destroy() removes everything it added and stops listening', () => {
    const { controller, svg, changes } = harness;
    controller.set(calibrationOf());
    controller.edit();
    controller.destroy();
    expect(svg.childNodes).toHaveLength(0);
    key('ArrowLeft');
    expect(changes).toHaveLength(1);
  });
});

describe('persistence in localStorage', () => {
  it('keeps different cameras and files separate at the same resolution', () => {
    saveCalibration(calibrationOf(), 'camera.front');
    expect(loadCalibration(W, H, 'camera.back')).toBeNull();
    expect(loadCalibration(W, H, 'file.17.23')).toBeNull();
    clearCalibration('camera.back');
    expect(loadCalibration(W, H, 'camera.front')).toEqual(calibrationOf());
  });

  it('round-trips a calibration', () => {
    const saved = { ...calibrationOf(), up: { x: 0.6, y: -0.8 } };
    expect(loadCalibration(W, H)).toBeNull();
    saveCalibration(saved);
    expect(loadCalibration(W, H)).toEqual(saved);
  });

  it('saves what the controller produced and loads it into a fresh one', () => {
    const { controller } = harness;
    controller.edit();
    click(100, 500);
    click(1100, 500);
    drag(handle(0), [100, 377], [130, 350]);
    const produced = controller.current();
    if (!produced) throw new Error('no calibration');
    saveCalibration(produced);

    const loaded = loadCalibration(W, H);
    expect(loaded).toEqual(produced);
    const second = mount();
    second.controller.set(loaded);
    expect(second.controller.current()).toEqual(produced);
    second.controller.destroy();
  });

  it('returns null for another video size', () => {
    saveCalibration(calibrationOf());
    expect(loadCalibration(1920, 1080)).toBeNull();
    expect(loadCalibration(W, H)).not.toBeNull();
  });

  it('returns null after clearCalibration', () => {
    saveCalibration(calibrationOf());
    clearCalibration();
    expect(loadCalibration(W, H)).toBeNull();
    expect(localStorage.getItem(STORAGE_KEY)).toBeNull();
  });

  it('returns null, without throwing, for bad stored data', () => {
    saveCalibration(calibrationOf());
    const good = localStorage.getItem(STORAGE_KEY) ?? '';
    const bowTie = JSON.parse(good);
    [bowTie.quad[1], bowTie.quad[2]] = [bowTie.quad[2], bowTie.quad[1]];
    const bad = ['', 'garbage', '{', 'null', '[1,2,3]', good.slice(0, -5), JSON.stringify(bowTie)];
    for (const text of bad) {
      localStorage.setItem(STORAGE_KEY, text);
      expect(loadCalibration(W, H)).toBeNull();
    }
    localStorage.setItem(STORAGE_KEY, good);
    expect(loadCalibration(W, H)).toEqual(calibrationOf());
  });
});
