/**
 * Interactive keyboard calibration, drawn into the stage's SVG overlay.
 *
 * The SVG's viewBox is `0 0 videoWidth videoHeight`, so everything is drawn
 * directly in video pixels. Things that must keep a constant size on screen
 * (handles, labels, the arrowhead) sit in groups that undo the viewBox
 * scaling, separately in x and y, and strokes use `non-scaling-stroke`.
 *
 * The geometry lives in ./geometry and the persistence in ./storage; this
 * file is the DOM and the pointer and keyboard handling.
 */

import {
  DEFAULT_UP,
  isValidQuad,
  type Calibration,
  type Pt,
  type Quad,
} from '../keyboard/homography';
import { KEYS } from '../keyboard/layout';
import {
  clampToVideo,
  cloneQuad,
  dragCorner,
  flipQuad,
  pathAttr,
  pointsAttr,
  projectKeyOutlines,
  proposeQuad,
  reachInside,
  sameQuad,
  translateQuad,
  unitVector,
} from './geometry';

export { clearCalibration, loadCalibration, saveCalibration } from './storage';

/**
 * Where the user is in the flow:
 *   idle    not editing; the wireframe may still be shown
 *   left    waiting for a click on the keyboard's left end
 *   right   waiting for a click on the keyboard's right end
 *   adjust  all four corners exist and can be dragged
 */
export type CalibrationStep = 'idle' | 'left' | 'right' | 'adjust';

export interface CalibrationOptions {
  svg: SVGSVGElement;
  videoWidth: number;
  videoHeight: number;
  /** Convert pointer client coordinates to video pixels (from the stage). */
  clientToVideo(clientX: number, clientY: number): { x: number; y: number };
  /** Called whenever the calibration changes; null while incomplete. */
  onChange?(calibration: Calibration | null): void;
  /** Called whenever the step changes. */
  onStep?(step: CalibrationStep): void;
}

export interface CalibrationController {
  /** Replace the calibration without entering edit mode. Null clears it. */
  set(calibration: Calibration | null): void;
  /** The current calibration, or null when incomplete. */
  current(): Calibration | null;
  /**
   * Enter edit mode. With a calibration present this goes straight to
   * `adjust`; otherwise it starts at `left`.
   */
  edit(): void;
  /** Discard the calibration and start again from `left`. */
  reset(): void;
  /** Leave edit mode (step becomes `idle`). Keeps the calibration. */
  stop(): void;
  step(): CalibrationStep;
  /** Show or hide the 88-key wireframe; `opacity` in 0..1. */
  setWireframe(visible: boolean, opacity?: number): void;
  destroy(): void;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

/** Corner names in quad order; A0 is the lowest key, C8 the highest. */
const CORNER_LABELS = ['A0 back', 'C8 back', 'C8 front', 'A0 front'] as const;
const FRONT_RIGHT = 2;
const FRONT_LEFT = 3;

/** Sizes on screen, in CSS pixels. */
const HANDLE_RADIUS = 9;
const HANDLE_HIT_RADIUS = 16;
const LABEL_OFFSET = 15;
const LABEL_WIDTH = 62;
const LABEL_HEIGHT = 14;
const ARROW_LENGTH = 64;
const ARROW_MIN_DRAG = 10;

const ARROW_KEYS: Record<string, Pt> = {
  ArrowLeft: { x: -1, y: 0 },
  ArrowRight: { x: 1, y: 0 },
  ArrowUp: { x: 0, y: -1 },
  ArrowDown: { x: 0, y: 1 },
};

const STYLE = `
.pmidi-cal { --pmidi-cal-accent: #ffc233; }
.pmidi-cal-wire { pointer-events: none; }
.pmidi-cal-wire path, .pmidi-cal-wire polygon {
  fill: none; vector-effect: non-scaling-stroke; stroke-linejoin: round;
}
.pmidi-cal-halo { stroke: rgba(0, 0, 0, 0.5); stroke-width: 3px; }
.pmidi-cal-key { stroke: #fff; stroke-width: 1px; }
.pmidi-cal-wire .pmidi-cal-key[data-black] { fill: rgba(255, 255, 255, 0.16); }
.pmidi-cal-catch { fill: transparent; pointer-events: all; cursor: crosshair; }
.pmidi-cal-body {
  fill: transparent; pointer-events: all; cursor: move;
  stroke: #fff; stroke-width: 1.5px; vector-effect: non-scaling-stroke; stroke-linejoin: round;
}
.pmidi-cal[data-step='right'] .pmidi-cal-body { pointer-events: none; stroke-dasharray: 5 4; }
.pmidi-cal-back, .pmidi-cal-up-line {
  stroke: var(--pmidi-cal-accent); stroke-linecap: round;
  vector-effect: non-scaling-stroke; pointer-events: none;
}
.pmidi-cal-back { stroke-width: 4px; }
.pmidi-cal-up-line { stroke-width: 2px; }
.pmidi-cal-up-head { cursor: grab; }
.pmidi-cal-up-head path {
  fill: var(--pmidi-cal-accent); stroke: rgba(0, 0, 0, 0.6); stroke-width: 1px;
}
.pmidi-cal-handle { cursor: grab; }
.pmidi-cal-hit { fill: transparent; pointer-events: all; }
.pmidi-cal-ring { fill: rgba(0, 0, 0, 0.25); stroke: #fff; stroke-width: 2px; }
.pmidi-cal-handle[data-back] .pmidi-cal-ring { stroke: var(--pmidi-cal-accent); }
.pmidi-cal-handle[data-active] .pmidi-cal-ring {
  stroke-width: 3.5px; fill: rgba(255, 255, 255, 0.25);
}
.pmidi-cal-dot { fill: #fff; }
.pmidi-cal-label {
  font: 600 11px -apple-system, BlinkMacSystemFont, 'Helvetica Neue', sans-serif;
  fill: #fff; stroke: rgba(0, 0, 0, 0.8); stroke-width: 3px; paint-order: stroke;
  stroke-linejoin: round; dominant-baseline: central;
  pointer-events: none; user-select: none; -webkit-user-select: none;
}
.pmidi-cal-handle[data-back] .pmidi-cal-label, .pmidi-cal-up-head .pmidi-cal-label {
  fill: var(--pmidi-cal-accent);
}
.pmidi-cal[data-dragging] * { cursor: grabbing; }
`;

type Attrs = Record<string, string | number>;

function svgEl<K extends keyof SVGElementTagNameMap>(
  doc: Document,
  name: K,
  attrs: Attrs,
  parent: Element,
): SVGElementTagNameMap[K] {
  const node = doc.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  parent.appendChild(node);
  return node;
}

function setShown(node: Element, shown: boolean): void {
  if (shown) node.removeAttribute('display');
  else node.setAttribute('display', 'none');
}

function num(n: number): string {
  return String(Math.round(n * 1000) / 1000);
}

type Drag =
  | { kind: 'corner'; pointerId: number; target: Element; index: number; offset: Pt }
  | { kind: 'body'; pointerId: number; target: Element; start: Pt; startQuad: Quad }
  | { kind: 'up'; pointerId: number; target: Element; offset: Pt };

export function createCalibration(options: CalibrationOptions): CalibrationController {
  const { svg, videoWidth, videoHeight } = options;
  const doc = svg.ownerDocument;
  const view = doc.defaultView;

  let quad: Quad | null = null;
  let up: Pt = { ...DEFAULT_UP };
  let step: CalibrationStep = 'idle';
  /** The first click, while waiting for the second. */
  let leftPoint: Pt | null = null;
  /** What the second click would give, following the pointer. */
  let preview: Quad | null = null;
  /** What the arrow keys move: the corner or body touched most recently. */
  let active: number | 'body' = 0;
  let drag: Drag | null = null;
  let wireVisible = true;
  let wireOpacity = 1;
  let cached: Calibration | null = null;
  let drawnWire: Quad | null = null;

  // ---- elements --------------------------------------------------------

  const root = svgEl(doc, 'g', { class: 'pmidi-cal' }, svg);
  svgEl(doc, 'style', {}, root).textContent = STYLE;

  const wire = svgEl(doc, 'g', { class: 'pmidi-cal-wire', display: 'none' }, root);
  const halo = svgEl(doc, 'path', { class: 'pmidi-cal-halo' }, wire);
  const keyEls = KEYS.map((key) => {
    const attrs: Attrs = { class: 'pmidi-cal-key', 'data-midi': key.midi };
    if (key.isBlack) attrs['data-black'] = '';
    return svgEl(doc, 'polygon', attrs, wire);
  });

  const editLayer = svgEl(doc, 'g', { class: 'pmidi-cal-edit' }, root);
  const catcher = svgEl(
    doc,
    'rect',
    { class: 'pmidi-cal-catch', 'data-role': 'catch', width: videoWidth, height: videoHeight },
    editLayer,
  );
  const body = svgEl(doc, 'polygon', { class: 'pmidi-cal-body', 'data-role': 'body' }, editLayer);
  const backEdge = svgEl(doc, 'line', { class: 'pmidi-cal-back' }, editLayer);
  const upLine = svgEl(doc, 'line', { class: 'pmidi-cal-up-line' }, editLayer);
  const upHead = svgEl(doc, 'g', { class: 'pmidi-cal-up-head', 'data-role': 'up' }, editLayer);
  svgEl(doc, 'title', {}, upHead).textContent =
    'Direction the bars rise. Drag to change, double-click for straight up.';
  svgEl(doc, 'circle', { class: 'pmidi-cal-hit', r: 14 }, upHead);
  svgEl(doc, 'path', { d: 'M0,-9L7,5L-7,5Z' }, upHead);
  const upLabel = svgEl(doc, 'text', { class: 'pmidi-cal-label', x: 13 }, upHead);
  upLabel.textContent = 'bars';

  const handles = CORNER_LABELS.map((text, index) => {
    const attrs: Attrs = { class: 'pmidi-cal-handle', 'data-role': 'corner', 'data-corner': index };
    if (index < 2) attrs['data-back'] = '';
    const g = svgEl(doc, 'g', attrs, editLayer);
    svgEl(doc, 'circle', { class: 'pmidi-cal-hit', r: HANDLE_HIT_RADIUS }, g);
    svgEl(doc, 'circle', { class: 'pmidi-cal-ring', r: HANDLE_RADIUS }, g);
    svgEl(doc, 'circle', { class: 'pmidi-cal-dot', r: 1.5 }, g);
    const label = svgEl(doc, 'text', { class: 'pmidi-cal-label' }, g);
    label.textContent = text;
    return { g, label };
  });

  // ---- drawing ---------------------------------------------------------

  /** Video pixels per CSS pixel, separately in x and y. */
  let scale: Pt | null = null;
  const observer =
    typeof ResizeObserver === 'undefined'
      ? null
      : new ResizeObserver(() => {
          scale = null;
          render();
        });
  observer?.observe(svg);

  function pixelScale(): Pt {
    if (scale) return scale;
    const rect = svg.getBoundingClientRect();
    const measured = {
      x: rect.width > 0 ? videoWidth / rect.width : 1,
      y: rect.height > 0 ? videoHeight / rect.height : 1,
    };
    // Only remember it when the observer will tell us that it changed.
    if (observer) scale = measured;
    return measured;
  }

  /** Transform for a group drawn in CSS pixels around a video-pixel point. */
  function onScreen(at: Pt, k: Pt, rotateDeg = 0): string {
    const turn = rotateDeg ? ` rotate(${num(rotateDeg)})` : '';
    return `translate(${num(at.x)} ${num(at.y)}) scale(${num(k.x)} ${num(k.y)})${turn}`;
  }

  /** Where the bar-direction arrow starts and ends, in video pixels. */
  function arrowGeometry(shape: Quad, k: Pt): { from: Pt; to: Pt } {
    const from = { x: (shape[0].x + shape[1].x) / 2, y: (shape[0].y + shape[1].y) / 2 };
    // Length that comes out as ARROW_LENGTH on screen in this direction.
    const length = ARROW_LENGTH / Math.hypot(up.x / k.x, up.y / k.y);
    const full = { x: up.x * length, y: up.y * length };
    // Shorter when the picture's border is in the way, so the head stays reachable.
    const reach = Math.max(reachInside(from, full, videoWidth, videoHeight), 0.4);
    return { from, to: { x: from.x + full.x * reach, y: from.y + full.y * reach } };
  }

  function drawWire(shape: Quad): void {
    if (shape === drawnWire) return;
    const outlines = projectKeyOutlines(shape);
    halo.setAttribute('d', pathAttr(outlines));
    outlines.forEach((outline, i) => keyEls[i].setAttribute('points', pointsAttr(outline)));
    drawnWire = shape;
  }

  /** Place a corner's label diagonally outside the quad, flipped at the picture's border. */
  function placeLabel(shape: Quad, index: number, k: Pt, label: SVGTextElement): void {
    const corner = shape[index];
    const screen = (p: Pt): Pt => ({ x: p.x / k.x, y: p.y / k.y });
    const here = screen(corner);
    let dir = { x: 0, y: 0 };
    for (const other of [shape[(index + 1) % 4], shape[(index + 3) % 4]]) {
      const from = screen(other);
      const away = unitVector({ x: here.x - from.x, y: here.y - from.y });
      if (away) dir = { x: dir.x + away.x, y: dir.y + away.y };
    }
    const out = unitVector(dir) ?? { x: 0, y: -1 };
    let sx = out.x >= 0 ? 1 : -1;
    let sy = out.y >= 0 ? 1 : -1;
    const width = videoWidth / k.x;
    const height = videoHeight / k.y;
    if (here.x + sx * (LABEL_OFFSET + LABEL_WIDTH) > width) sx = -1;
    if (here.x + sx * (LABEL_OFFSET + LABEL_WIDTH) < 0) sx = 1;
    if (here.y + sy * (LABEL_OFFSET + LABEL_HEIGHT) > height) sy = -1;
    if (here.y + sy * (LABEL_OFFSET + LABEL_HEIGHT) < 0) sy = 1;
    label.setAttribute('x', num(sx * LABEL_OFFSET * 0.75));
    label.setAttribute('y', num(sy * LABEL_OFFSET));
    label.setAttribute('text-anchor', sx > 0 ? 'start' : 'end');
  }

  function render(): void {
    const shape = quad ?? (step === 'right' ? preview : null);
    root.setAttribute('data-step', step);

    wire.setAttribute('opacity', String(wireOpacity));
    setShown(wire, wireVisible && shape !== null);
    if (wireVisible && shape) drawWire(shape);

    const adjusting = step === 'adjust' && quad !== null;
    const outlined = shape !== null && step !== 'idle';
    setShown(editLayer, step !== 'idle');
    setShown(catcher, step === 'left' || step === 'right');
    setShown(body, outlined);
    setShown(backEdge, outlined);
    setShown(upLine, adjusting);
    setShown(upHead, adjusting);
    if (step === 'idle') return;

    const k = pixelScale();
    if (shape && outlined) {
      body.setAttribute('points', pointsAttr(shape));
      backEdge.setAttribute('x1', num(shape[0].x));
      backEdge.setAttribute('y1', num(shape[0].y));
      backEdge.setAttribute('x2', num(shape[1].x));
      backEdge.setAttribute('y2', num(shape[1].y));
    }
    if (shape && adjusting) {
      const { from, to } = arrowGeometry(shape, k);
      upLine.setAttribute('x1', num(from.x));
      upLine.setAttribute('y1', num(from.y));
      upLine.setAttribute('x2', num(to.x));
      upLine.setAttribute('y2', num(to.y));
      // The arrowhead is drawn pointing up the screen; turn it to the direction.
      const angle = (Math.atan2(up.y / k.y, up.x / k.x) * 180) / Math.PI + 90;
      upHead.setAttribute('transform', onScreen(to, k, angle));
      // Keep the word upright next to the turned arrowhead.
      upLabel.setAttribute('transform', `rotate(${num(-angle)})`);
    }
    handles.forEach(({ g, label }, index) => {
      // While waiting for the second click only the first one is marked.
      const marked = step === 'right' && index === FRONT_LEFT && leftPoint !== null;
      setShown(g, adjusting || marked);
      const at = adjusting && shape ? shape[index] : marked ? leftPoint : null;
      if (!at) return;
      g.setAttribute('transform', onScreen(at, k));
      if (adjusting && active === index) g.setAttribute('data-active', '');
      else g.removeAttribute('data-active');
      if (adjusting && shape) {
        placeLabel(shape, index, k, label);
      } else {
        label.setAttribute('x', num(-LABEL_OFFSET * 0.75));
        label.setAttribute('y', num(LABEL_OFFSET));
        label.setAttribute('text-anchor', 'end');
      }
    });
  }

  // ---- state changes ---------------------------------------------------

  function current(): Calibration | null {
    if (!quad) return null;
    cached ??= { quad: cloneQuad(quad), up: { ...up }, videoWidth, videoHeight };
    return cached;
  }

  function emitChange(): void {
    options.onChange?.(current());
  }

  function emitStep(): void {
    options.onStep?.(step);
  }

  /** Take a new quad from a drag or nudge. False when it was refused. */
  function applyQuad(next: Quad): boolean {
    if (quad && sameQuad(next, quad)) return false;
    quad = next;
    cached = null;
    render();
    emitChange();
    return true;
  }

  function applyUp(next: Pt): void {
    if (next.x === up.x && next.y === up.y) return;
    up = next;
    cached = null;
    render();
    emitChange();
  }

  function endDrag(): void {
    if (!drag) return;
    const { target, pointerId } = drag;
    drag = null;
    root.removeAttribute('data-dragging');
    try {
      if (target.hasPointerCapture?.(pointerId)) target.releasePointerCapture(pointerId);
    } catch {
      // The pointer is already gone.
    }
  }

  function clearPending(): void {
    endDrag();
    leftPoint = null;
    preview = null;
  }

  // ---- pointer and keyboard --------------------------------------------

  function videoPoint(event: PointerEvent): Pt {
    return options.clientToVideo(event.clientX, event.clientY);
  }

  function beginDrag(event: PointerEvent, next: Drag): void {
    drag = next;
    root.setAttribute('data-dragging', '');
    try {
      next.target.setPointerCapture?.(event.pointerId);
    } catch {
      // No capture (synthetic event): moves still reach us while over the SVG.
    }
    event.preventDefault();
  }

  function onPointerDown(event: PointerEvent): void {
    if (step === 'idle' || event.button !== 0 || drag) return;
    const p = videoPoint(event);

    if (step === 'left') {
      leftPoint = clampToVideo(p, videoWidth, videoHeight);
      preview = null;
      step = 'right';
      render();
      emitStep();
      event.preventDefault();
      return;
    }

    if (step === 'right') {
      const proposed = leftPoint && proposeQuad(leftPoint, p, videoWidth, videoHeight);
      // Too close to the first click to be the other end: keep waiting.
      if (!proposed) return;
      quad = proposed;
      cached = null;
      leftPoint = null;
      preview = null;
      active = FRONT_RIGHT;
      step = 'adjust';
      render();
      emitChange();
      emitStep();
      event.preventDefault();
      return;
    }

    if (!quad) return;
    const target = (event.target as Element | null)?.closest?.('[data-role]');
    if (!target) return;
    const base = { pointerId: event.pointerId, target };
    const role = target.getAttribute('data-role');
    if (role === 'corner') {
      const index = Number(target.getAttribute('data-corner'));
      const corner = quad[index];
      active = index;
      beginDrag(event, {
        ...base,
        kind: 'corner',
        index,
        offset: { x: corner.x - p.x, y: corner.y - p.y },
      });
      render();
    } else if (role === 'body') {
      active = 'body';
      beginDrag(event, { ...base, kind: 'body', start: p, startQuad: quad });
      render();
    } else if (role === 'up') {
      const { to } = arrowGeometry(quad, pixelScale());
      beginDrag(event, { ...base, kind: 'up', offset: { x: to.x - p.x, y: to.y - p.y } });
    }
  }

  function onPointerMove(event: PointerEvent): void {
    if (!drag) {
      if (step === 'right' && leftPoint) {
        preview = proposeQuad(leftPoint, videoPoint(event), videoWidth, videoHeight);
        render();
      }
      return;
    }
    if (event.pointerId !== drag.pointerId || !quad) return;
    const p = videoPoint(event);
    if (drag.kind === 'corner') {
      const target = { x: p.x + drag.offset.x, y: p.y + drag.offset.y };
      applyQuad(dragCorner(quad, drag.index, target, videoWidth, videoHeight));
    } else if (drag.kind === 'body') {
      const dx = p.x - drag.start.x;
      const dy = p.y - drag.start.y;
      applyQuad(translateQuad(drag.startQuad, dx, dy, videoWidth, videoHeight));
    } else {
      const k = pixelScale();
      const from = arrowGeometry(quad, k).from;
      const v = { x: p.x + drag.offset.x - from.x, y: p.y + drag.offset.y - from.y };
      // Too close to the arrow's foot the direction would jump about.
      if (Math.hypot(v.x / k.x, v.y / k.y) < ARROW_MIN_DRAG) return;
      const next = unitVector(v);
      if (next) applyUp(next);
    }
  }

  function onPointerEnd(event: PointerEvent): void {
    if (drag && event.pointerId === drag.pointerId) endDrag();
  }

  function onDoubleClick(): void {
    if (step === 'adjust' && quad) applyUp({ ...DEFAULT_UP });
  }

  function onKeyDown(event: KeyboardEvent): void {
    if (step !== 'adjust' || !quad || drag) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    // Leave the arrow keys to form controls such as the device pickers.
    const from = event.target as Element | null;
    if (from?.closest?.('input, select, textarea, [contenteditable]')) return;

    const direction = ARROW_KEYS[event.key];
    if (direction) {
      const distance = event.shiftKey ? 10 : 1;
      const dx = direction.x * distance;
      const dy = direction.y * distance;
      if (active === 'body') {
        applyQuad(translateQuad(quad, dx, dy, videoWidth, videoHeight));
      } else {
        const corner = quad[active];
        const target = { x: corner.x + dx, y: corner.y + dy };
        applyQuad(dragCorner(quad, active, target, videoWidth, videoHeight));
      }
      event.preventDefault();
    } else if (event.key === 'f' || event.key === 'F') {
      applyQuad(flipQuad(quad, videoWidth, videoHeight));
    }
  }

  root.addEventListener('pointerdown', onPointerDown);
  root.addEventListener('pointermove', onPointerMove);
  root.addEventListener('pointerup', onPointerEnd);
  root.addEventListener('pointercancel', onPointerEnd);
  root.addEventListener('lostpointercapture', onPointerEnd);
  upHead.addEventListener('dblclick', onDoubleClick);
  view?.addEventListener('keydown', onKeyDown);

  render();

  // ---- the controller --------------------------------------------------

  return {
    set(next) {
      if (next && !isValidQuad(next.quad)) {
        throw new Error('calibration quad is not a convex quadrilateral');
      }
      clearPending();
      quad = next ? cloneQuad(next.quad) : null;
      up = (next && unitVector(next.up)) ?? { ...DEFAULT_UP };
      cached = null;
      const before = step;
      if (step !== 'idle') step = quad ? 'adjust' : 'left';
      render();
      emitChange();
      if (step !== before) emitStep();
    },
    current,
    edit() {
      clearPending();
      step = quad ? 'adjust' : 'left';
      render();
      emitStep();
    },
    reset() {
      clearPending();
      quad = null;
      up = { ...DEFAULT_UP };
      cached = null;
      active = 0;
      step = 'left';
      render();
      emitChange();
      emitStep();
    },
    stop() {
      clearPending();
      step = 'idle';
      render();
      emitStep();
    },
    step: () => step,
    setWireframe(visible, opacity = 1) {
      wireVisible = visible;
      wireOpacity = Number.isFinite(opacity) ? Math.min(Math.max(opacity, 0), 1) : 1;
      render();
    },
    destroy() {
      endDrag();
      observer?.disconnect();
      view?.removeEventListener('keydown', onKeyDown);
      root.remove();
    },
  };
}
