/**
 * Draws the note bars, and the effects around them, on a transparent canvas
 * over the video. The look (colours, glow, particles, the keyboard skin, the
 * dim) is set by `setEffects`; see effects.ts.
 *
 * Behaviour:
 *  - A bar starts at the middle of its key's back edge and rises along
 *    `calibration.up`.
 *  - While the note is on, the bar's bottom stays on the key and its top
 *    rises at `riseSpeedMps`. After note-off the length is frozen and the
 *    whole bar rises at the same speed.
 *  - Opacity falls from 1 to 0 over `fadeHeightM` above the keys; a bar that
 *    has fully faded is removed.
 *  - Metres are converted to pixels with `pixelsPerMetreAt` at the key's u.
 *  - Each output commits notes at its own frame time. The screen responds
 *    to live strikes while a delayed recording can use the second pass.
 *    A release always begins at the key, even when reported late.
 *  - The player stays in front: where the person mask (`setPerson`) says
 *    the player is, everything drawn is taken away again, so the bars seem to
 *    rise behind them when the camera is on the player's side of the
 *    keyboard (front edge below back edge). From beyond the keyboard,
 *    the bars stay in front.
 *
 * How: barModel.ts owns the bars and their geometry. This file uploads
 * and draws them. Every bar is one instance of
 * a shared quad, drawn by three shared materials (glow, side faces, front
 * faces; see barShaders.ts) with an orthographic camera whose units are
 * video pixels. The canvas's drawing buffer follows its displayed size, so
 * bars stay sharp however the stage is scaled.
 *
 * The past: a note is only known some time after its key was struck, so the
 * live picture can never show a bar starting on the strike. A recording can,
 * by showing everything a little late. `openPastView` gives it a second
 * canvas, at the video's own size, on which the same bars can
 * be drawn as they should have looked at a moment in the recent past, with
 * everything learned since. The live canvas is not touched by it.
 */

import {
  BufferGeometry,
  CustomBlending,
  DataTexture,
  DoubleSide,
  DynamicDrawUsage,
  Float32BufferAttribute,
  GLSL3,
  InstancedBufferGeometry,
  InstancedInterleavedBuffer,
  InterleavedBufferAttribute,
  LinearFilter,
  Mesh,
  OneFactor,
  OneMinusDstAlphaFactor,
  OneMinusSrcAlphaFactor,
  OrthographicCamera,
  RawShaderMaterial,
  RedFormat,
  Scene,
  SRGBColorSpace,
  Texture,
  UnsignedByteType,
  Vector2,
  Vector3,
  WebGLRenderer,
  ZeroFactor,
} from 'three';
import { homographyFromQuad, invert, project, type Calibration, type Mat3 } from '../keyboard/homography';
import { KEYBOARD_WIDTH_M, KEYS, NUM_KEYS } from '../keyboard/layout';
import { createBarModel, FLOATS_PER_BAR } from './barModel';
import { NotePlayback } from './notePlayback';
import type { NoteEvent } from '../protocol';
import {
  DIM_FRAGMENT_SHADER,
  DIM_VERTEX_SHADER,
  FRAGMENT_SHADER,
  LOOK,
  OCCLUDE_FRAGMENT_SHADER,
  OCCLUDE_VERTEX_SHADER,
  PARTICLE_FRAGMENT_SHADER,
  PARTICLE_VERTEX_SHADER,
  SKIN_FRAGMENT_SHADER,
  SKIN_VERTEX_SHADER,
  VERTEX_SHADER,
  type BarPass,
} from './barShaders';
import { preset, rgb, type Effects } from './effects';
import { createParticleField, FLOATS_PER_PARTICLE } from './particles';
import type { HandFrame } from '../hands/types';
import type { PersonMask } from '../person/personTracker';

export interface BarConfig {
  riseSpeedMps: number;
  fadeHeightM: number;
  barDepthM: number;
}

export interface BarRenderer {
  /** Set or clear the calibration. Clearing removes all bars. */
  setCalibration(calibration: Calibration | null): void;
  /** Change the look: colours, glow, particles, skin. Takes effect on the next frame. */
  setEffects(effects: Effects): void;
  noteOn(midi: number, timeMs: number, historical?: boolean): void;
  noteOff(midi: number, timeMs: number): void;
  /** Cancel an unseen attack or release a visible one normally. */
  retract(midi: number, timeMs: number): void;
  /** Where the hands are, so the skin and the bars can be drawn behind them. */
  setHands(frame: HandFrame): void;
  /** Where the player is in a video frame, so the bars can be drawn behind them. */
  setPerson(mask: PersonMask): void;
  /** Keep the player (`setPerson`) in front of the bars. On by default. */
  setOcclusion(on: boolean): void;
  /** Advance to `nowMs` (a `performance.now()` value) and draw. */
  frame(nowMs: number): void;
  /** Re-read the canvas's displayed size after a layout change. */
  resize(): void;
  /** Remove every bar immediately. */
  clear(): void;
  /** Number of bars currently alive (held or still fading). */
  barCount(): number;
  /**
   * A second picture of the bars, for moments up to
   * `reachMs` in the past. Costs nothing until `draw` is called. Throws if
   * the browser will not give another WebGL context.
   */
  openPastView(reachMs: number): BarPastView;
  destroy(): void;
}

export interface BarPastView {
  /** Transparent, premultiplied, the size of the video. Not in the document. */
  readonly canvas: HTMLCanvasElement;
  /**
   * Draw consecutive frames in time order, no more than `reachMs` before
   * the renderer's latest `frame`. Each draw commits that frame.
   */
  draw(timeMs: number): void;
  close(): void;
}

const INITIAL_CAPACITY = 256;
/** Drawing-buffer pixels per CSS pixel are capped; the bars are soft anyway. */
const MAX_PIXEL_RATIO = 2;
/** Columns in the texture that says how lit each part of the keyboard is. */
const LIGHT_COLUMNS = 512;
/** How far the skin's quad reaches beyond the keyboard, for the rim's glow (u, v). */
const SKIN_MARGIN_U = 0.03;
const SKIN_MARGIN_BACK_V = 0.35;
const SKIN_MARGIN_FRONT_V = 0.15;

const BLENDING = {
  transparent: true,
  depthTest: false,
  depthWrite: false,
  side: DoubleSide,
  // Premultiplied "over": colour with little alpha behaves as added light.
  blending: CustomBlending,
  blendSrc: OneFactor,
  blendDst: OneMinusSrcAlphaFactor,
  blendSrcAlpha: OneFactor,
  blendDstAlpha: OneMinusSrcAlphaFactor,
} as const;

const QUAD_CORNERS = [-1, -1, 0, 1, -1, 0, -1, 1, 0, 1, 1, 0];
const QUAD_INDEX = [0, 1, 2, 2, 1, 3];
const PARTICLE_STYLES = { sparkle: 0, petal: 1, mote: 2 } as const;
const COLOR_MODES = { single: 0, gradient: 1, rainbow: 2 } as const;

/** Everything a frame needs besides the packed bars. */
interface Extras {
  particles: number;
  /** How lit each key is (NUM_KEYS), or null when no key light is wanted. */
  keyLight: Float32Array | null;
  /** The hands to keep in front of the skin and help refine the person mask. */
  hands: HandShot | null;
  /** Where the player is, or null when not known. */
  person: PersonMask | null;
}

/** Up to two hands as seen in one video frame. */
interface HandShot {
  timeMs: number;
  /** 21 points per hand, x and y in video px. */
  points: Float32Array;
  count: number;
  /** Wrist to middle knuckle, px, per hand. */
  sizes: [number, number];
}

/** How long hand frames are kept for views of the past, beyond their reach, ms. */
const HAND_MEMORY_MS = 600;
/** A hand frame older than this is not used to cut out the hands, ms. */
const HAND_STALE_MS = 250;
/** How long person masks are kept for views of the past, beyond their reach, ms. */
const PERSON_MEMORY_MS = 600;
/** A person mask older than this is not used, ms: the player then shows no more. */
const PERSON_STALE_MS = 600;

/** One canvas the bars can be drawn on: its WebGL context and everything in it. */
interface Painter {
  /** Make room for `bars` bars and return the array to pack them into. */
  reserve(bars: number): Float32Array;
  /** Make room for `particles` particles and return the array to pack them into. */
  reserveParticles(particles: number): Float32Array;
  /** Size of the drawing buffer, in its own pixels. */
  setBufferSize(width: number, height: number): void;
  setGeometry(up: { x: number; y: number }): void;
  /** Where the keyboard is, for the skin and the rim light. */
  setKeyboard(calibration: Calibration | null): void;
  setEffects(effects: Effects): void;
  /** Draw the first `bars` packed bars, the particles, and the skin. */
  draw(bars: number, extras: Extras): void;
  /**
   * `releaseContext` gives the WebGL context back at once (the browser only
   * allows so many). Not for a canvas that will be drawn on again: a new
   * renderer on it would be handed the lost context.
   */
  dispose(releaseContext: boolean): void;
}

/**
 * Compare the front of the keyboard with the line through the back edge
 * at the same screen x. In a shallow side view the end of a white key can
 * be hundreds of pixels to the left of its base and nearly level with it.
 * A vertical comparison along that key would make the player translucent.
 * The direction chosen for the light effect must not affect depth order.
 */
function playerInFront({ quad }: Calibration): boolean {
  const [a, b, c, d] = quad;
  const dx = b.x - a.x;
  if (Math.abs(dx) < 1) return c.y + d.y >= a.y + b.y;
  const x = (c.x + d.x) / 2;
  const backY = a.y + (b.y - a.y) * (x - a.x) / dx;
  return (c.y + d.y) / 2 >= backY;
}

/** Spread per-key light over the keyboard's width, a key's light over its own span. */
function rasterizeLight(keyLight: Float32Array, out: Uint8Array): void {
  out.fill(0);
  for (let k = 0; k < NUM_KEYS; k++) {
    const level = keyLight[k];
    if (level <= 0) continue;
    const key = KEYS[k];
    const from = Math.max(0, Math.floor(key.u0 * LIGHT_COLUMNS));
    const to = Math.min(LIGHT_COLUMNS - 1, Math.ceil(key.u1 * LIGHT_COLUMNS) - 1);
    const value = Math.round(Math.min(1, level) * 255);
    for (let i = from; i <= to; i++) if (value > out[i]) out[i] = value;
  }
}

function createPainter(
  canvas: HTMLCanvasElement,
  videoWidth: number,
  videoHeight: number,
): Painter {
  const renderer = new WebGLRenderer({
    canvas,
    alpha: true,
    premultipliedAlpha: true,
    antialias: false,
    depth: false,
    stencil: false,
  });
  renderer.setClearColor(0x000000, 0);

  // Video pixel space: origin top-left, y down.
  const camera = new OrthographicCamera(0, videoWidth, 0, videoHeight, -1, 1);
  const scene = new Scene();

  const up = new Vector2(0, -1);
  /** Video pixels per drawing-buffer pixel, and the quad margin that needs. */
  const px = { value: 1 };
  const edgePadPx = { value: 2 };

  // The look, shared by every material that colours by key.
  const colors = {
    uColorA: { value: new Vector3(1, 1, 1) },
    uColorB: { value: new Vector3(1, 1, 1) },
    uMode: { value: 0 },
  };
  const core = { value: 1 };
  const opacity = { value: 1 };
  const glow = { value: 1 };
  const glowReach = { value: LOOK.glowReachM as number };
  const inv0 = { value: new Vector3() };
  const inv2 = { value: new Vector3() };
  const emptyImage = new DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  emptyImage.needsUpdate = true;

  // The skin and the note reveal can be replaced independently, even
  // while a previous picture is decoding. Clearing also cancels a load.
  function picture(srgb: boolean) {
    const sampler = { value: emptyImage as Texture };
    const amount = { value: 0 };
    let current: HTMLImageElement | null = null;
    let source = '';
    let strength = 1;
    function set(url: string, mix = 1): void {
      strength = mix;
      if (url === source) {
        if (sampler.value !== emptyImage) amount.value = strength;
        return;
      }
      source = url;
      if (sampler.value !== emptyImage) sampler.value.dispose();
      sampler.value = emptyImage;
      amount.value = 0;
      current = null;
      if (!url) return;
      const image = new Image();
      current = image;
      image.onload = () => {
        if (current !== image) return;
        const texture = new Texture(image);
        // The raw bar shader outputs display RGB directly. Keep the skin's
        // existing linear-light treatment separate.
        if (srgb) texture.colorSpace = SRGBColorSpace;
        texture.flipY = false;
        texture.needsUpdate = true;
        sampler.value = texture;
        amount.value = strength;
      };
      image.src = url;
    }
    return { sampler, amount, set };
  }

  const skin = picture(true);
  const reveal = picture(false);
  const revealPosition = { value: 0.5 };
  const planeAspect = { value: 1 };

  // Draw order: the dim, the skin, then every glow, every
  // side face, every front face, and the particles over all.
  const passes: BarPass[] = ['HALO', 'SIDES', 'FRONT'];
  const materials = passes.map(
    (pass) =>
      new RawShaderMaterial({
        glslVersion: GLSL3,
        vertexShader: VERTEX_SHADER,
        fragmentShader: FRAGMENT_SHADER,
        defines: { [pass]: 1 },
        uniforms: {
          uUp: { value: up },
          uPx: px,
          // The halo quad reaches as far as the glow; the slab quad only
          // needs room for its antialiased edge.
          uPad: pass === 'HALO' ? glowReach : { value: 0 },
          uPadPx: edgePadPx,
          uRadiusM: { value: LOOK.cornerRadiusM },
          uCapShade: { value: LOOK.capShade },
          uSideShade: { value: LOOK.sideShade },
          uCore: core,
          uOpacity: opacity,
          uGlow: glow,
          uInv0: inv0,
          uInv2: inv2,
          uReveal: reveal.sampler,
          uRevealMix: reveal.amount,
          uRevealPosition: revealPosition,
          uPlaneAspect: planeAspect,
          ...colors,
        },
        ...BLENDING,
      }),
  );
  const meshes = materials.map((material, i) => {
    const mesh = new Mesh<InstancedBufferGeometry, RawShaderMaterial>(undefined, material);
    mesh.renderOrder = i;
    mesh.frustumCulled = false;
    mesh.matrixAutoUpdate = false;
    scene.add(mesh);
    return mesh;
  });

  function quadGeometry(): BufferGeometry {
    const geometry = new BufferGeometry();
    geometry.setIndex(QUAD_INDEX);
    geometry.setAttribute('position', new Float32BufferAttribute(QUAD_CORNERS, 3));
    return geometry;
  }

  function fixedMesh<T extends BufferGeometry>(geometry: T, material: RawShaderMaterial, order: number) {
    const mesh = new Mesh(geometry, material);
    mesh.renderOrder = order;
    mesh.frustumCulled = false;
    mesh.matrixAutoUpdate = false;
    mesh.visible = false;
    scene.add(mesh);
    return mesh;
  }

  // --- dim --------------------------------------------------------------------
  const dim = { value: 0 };
  // Drawn last but behind everything ("destination over"), which for
  // premultiplied colour is the same picture as drawing it first. Last, so
  // that the player's cut-out takes the effects away but not the dim.
  const dimMaterial = new RawShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: DIM_VERTEX_SHADER,
    fragmentShader: DIM_FRAGMENT_SHADER,
    uniforms: { uDim: dim },
    ...BLENDING,
    blendSrc: OneMinusDstAlphaFactor,
    blendDst: OneFactor,
    blendSrcAlpha: OneMinusDstAlphaFactor,
    blendDstAlpha: OneFactor,
  });
  const dimGeometry = quadGeometry();
  const dimMesh = fixedMesh(dimGeometry, dimMaterial, 30);

  // --- the player in front ----------------------------------------------------
  const emptyMask = new DataTexture(new Uint8Array([0]), 1, 1, RedFormat, UnsignedByteType);
  emptyMask.needsUpdate = true;
  let maskTexture: DataTexture | null = null;
  let maskShown: PersonMask | null = null;
  let inFront = true;
  const handUniforms = {
    uHand: { value: Array.from({ length: 42 }, () => new Vector2()) },
    uHandCount: { value: 0 },
    uHandSize: { value: new Vector2() },
  };
  const occludeUniforms = {
    ...handUniforms,
    uVideoSize: { value: new Vector2(videoWidth, videoHeight) },
    uMask: { value: emptyMask as Texture },
    uBackEdge: { value: new Vector3() },
  };
  const occludeMaterial = new RawShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: OCCLUDE_VERTEX_SHADER,
    fragmentShader: OCCLUDE_FRAGMENT_SHADER,
    uniforms: occludeUniforms,
    ...BLENDING,
    blendSrc: ZeroFactor,
    blendDst: OneMinusSrcAlphaFactor,
    blendSrcAlpha: ZeroFactor,
    blendDstAlpha: OneMinusSrcAlphaFactor,
  });
  const occludeGeometry = quadGeometry();
  const occludeMesh = fixedMesh(occludeGeometry, occludeMaterial, 20);

  function showMask(mask: PersonMask | null): void {
    if (mask === maskShown) return;
    maskShown = mask;
    if (!mask) {
      occludeUniforms.uMask.value = emptyMask;
      return;
    }
    if (!maskTexture || maskTexture.image.width !== mask.width || maskTexture.image.height !== mask.height) {
      maskTexture?.dispose();
      maskTexture = new DataTexture(mask.data, mask.width, mask.height, RedFormat, UnsignedByteType);
      maskTexture.magFilter = LinearFilter;
      maskTexture.minFilter = LinearFilter;
      maskTexture.unpackAlignment = 1;
    } else {
      maskTexture.image.data = mask.data;
    }
    maskTexture.needsUpdate = true;
    occludeUniforms.uMask.value = maskTexture;
  }

  // --- skin and rim -----------------------------------------------------------
  const lightData = new Uint8Array(LIGHT_COLUMNS);
  const lightTexture = new DataTexture(lightData, LIGHT_COLUMNS, 1, RedFormat, UnsignedByteType);
  lightTexture.magFilter = LinearFilter;
  lightTexture.minFilter = LinearFilter;
  lightTexture.needsUpdate = true;
  const skinUniforms = {
    uInv0: inv0,
    uInv1: { value: new Vector3() },
    uInv2: inv2,
    uSkin: { value: 0 },
    uRim: { value: 0 },
    uKeyLight: { value: 0 },
    uHasImage: skin.amount,
    uImage: skin.sampler,
    uLight: { value: lightTexture },
    ...handUniforms,
    ...colors,
  };
  const skinMaterial = new RawShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: SKIN_VERTEX_SHADER,
    fragmentShader: SKIN_FRAGMENT_SHADER,
    uniforms: skinUniforms,
    ...BLENDING,
  });
  const skinGeometry = new BufferGeometry();
  skinGeometry.setIndex(QUAD_INDEX);
  const skinCorners = new Float32BufferAttribute(new Float32Array(12), 3);
  skinGeometry.setAttribute('position', skinCorners);
  const skinMesh = fixedMesh(skinGeometry, skinMaterial, -3);
  let hasKeyboard = false;

  // --- particles --------------------------------------------------------------
  const particleUniforms = {
    uPx: px,
    uStyle: { value: 0 },
    uUseOwn: { value: 0 },
    uOwnColor: { value: new Vector3(1, 1, 1) },
    ...colors,
  };
  const particleMaterial = new RawShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: PARTICLE_VERTEX_SHADER,
    fragmentShader: PARTICLE_FRAGMENT_SHADER,
    uniforms: particleUniforms,
    ...BLENDING,
  });
  const particleMesh = new Mesh<InstancedBufferGeometry, RawShaderMaterial>(undefined, particleMaterial);
  particleMesh.renderOrder = 10;
  particleMesh.frustumCulled = false;
  particleMesh.matrixAutoUpdate = false;
  particleMesh.visible = false;
  scene.add(particleMesh);
  let particleCapacity = 0;
  let particleData = new Float32Array(0);
  let particleBuffer: InstancedInterleavedBuffer | null = null;
  let particleGeometry: InstancedBufferGeometry | null = null;
  const particleRange = { start: 0, count: 0 };

  function allocateParticles(count: number): void {
    particleGeometry?.dispose();
    particleCapacity = count;
    particleData = new Float32Array(count * FLOATS_PER_PARTICLE);
    particleBuffer = new InstancedInterleavedBuffer(particleData, FLOATS_PER_PARTICLE, 1);
    particleBuffer.setUsage(DynamicDrawUsage);
    particleGeometry = new InstancedBufferGeometry();
    particleGeometry.setIndex(QUAD_INDEX);
    particleGeometry.setAttribute('position', new Float32BufferAttribute(QUAD_CORNERS, 3));
    particleGeometry.setAttribute('aP0', new InterleavedBufferAttribute(particleBuffer, 4, 0));
    particleGeometry.setAttribute('aP1', new InterleavedBufferAttribute(particleBuffer, 2, 4));
    particleGeometry.instanceCount = 0;
    particleMesh.geometry = particleGeometry;
  }
  allocateParticles(INITIAL_CAPACITY);

  // --- bars -------------------------------------------------------------------
  let capacity = 0;
  let data = new Float32Array(0);
  let buffer: InstancedInterleavedBuffer | null = null;
  let geometry: InstancedBufferGeometry | null = null;
  /** Reused every frame so uploading only the live bars allocates nothing. */
  const uploadRange = { start: 0, count: 0 };

  function allocate(bars: number): void {
    geometry?.dispose();
    capacity = bars;
    data = new Float32Array(capacity * FLOATS_PER_BAR);
    buffer = new InstancedInterleavedBuffer(data, FLOATS_PER_BAR, 1);
    buffer.setUsage(DynamicDrawUsage);
    geometry = new InstancedBufferGeometry();
    geometry.setIndex(QUAD_INDEX);
    geometry.setAttribute('position', new Float32BufferAttribute(QUAD_CORNERS, 3));
    geometry.setAttribute('aKey', new InterleavedBufferAttribute(buffer, 4, 0));
    geometry.setAttribute('aSpan', new InterleavedBufferAttribute(buffer, 4, 4));
    geometry.setAttribute('aDepth', new InterleavedBufferAttribute(buffer, 2, 8));
    geometry.setAttribute('aKeyPos', new InterleavedBufferAttribute(buffer, 1, 10));
    geometry.setAttribute('aAlpha', new InterleavedBufferAttribute(buffer, 1, 11));
    geometry.setAttribute('aJoined', new InterleavedBufferAttribute(buffer, 1, 12));
    geometry.instanceCount = 0;
    for (const mesh of meshes) mesh.geometry = geometry;
  }
  allocate(INITIAL_CAPACITY);
  // Start shader compilation during setup. Waiting until the first
  // note can stall the next frame and skip the start of its rise.
  renderer.compile(scene, camera);

  return {
    reserve(bars) {
      if (bars > capacity) allocate(Math.max(bars, capacity * 2));
      return data;
    },

    reserveParticles(count) {
      if (count > particleCapacity) allocateParticles(Math.max(count, particleCapacity * 2));
      return particleData;
    },

    setBufferSize(width, height) {
      renderer.setPixelRatio(1);
      // false: CSS decides the displayed size, not three.js.
      renderer.setSize(width, height, false);
      px.value = videoWidth / width;
      edgePadPx.value = 1 + 1.5 * px.value;
    },

    setGeometry(nextUp) {
      up.set(nextUp.x, nextUp.y);
    },

    setKeyboard(calibration) {
      hasKeyboard = false;
      if (!calibration) return;
      let m: Mat3;
      let inverse: Mat3;
      try {
        m = homographyFromQuad(calibration.quad);
        inverse = invert(m);
      } catch {
        return;
      }
      // Seen steeply from one end, the margin behind the keys can reach past
      // the horizon, where the picture of it turns inside out. Shrink the
      // margin until every corner is well in front of the camera.
      const w = (u: number, v: number) => m[6] * u + m[7] * v + m[8];
      inFront = playerInFront(calibration);
      // Signed perpendicular distance to the calibrated strike line in
      // video pixels. The actual keyboard may be steeply diagonal.
      const [a, b] = calibration.quad;
      const nx = a.y - b.y, ny = b.x - a.x;
      occludeUniforms.uBackEdge.value.set(nx, ny, -nx * a.x - ny * a.y)
        .divideScalar(Math.max(1, Math.hypot(nx, ny)));
      const minW = Math.min(w(0, 0), w(1, 0), w(0, 1), w(1, 1));
      if (!(minW > 0)) return;
      let corners: { x: number; y: number }[] | null = null;
      for (const scale of [1, 0.6, 0.35, 0.15, 0]) {
        const uv: [number, number][] = [
          [-SKIN_MARGIN_U * scale, -SKIN_MARGIN_BACK_V * scale],
          [1 + SKIN_MARGIN_U * scale, -SKIN_MARGIN_BACK_V * scale],
          [-SKIN_MARGIN_U * scale, 1 + SKIN_MARGIN_FRONT_V * scale],
          [1 + SKIN_MARGIN_U * scale, 1 + SKIN_MARGIN_FRONT_V * scale],
        ];
        if (uv.every(([u, v]) => w(u, v) > 0.3 * minW)) {
          corners = uv.map(([u, v]) => project(m, u, v));
          break;
        }
      }
      if (!corners || !corners.every((c) => Number.isFinite(c.x) && Number.isFinite(c.y))) return;
      corners.forEach((c, i) => skinCorners.setXYZ(i, c.x, c.y, 0));
      skinCorners.needsUpdate = true;
      skinUniforms.uInv0.value.set(inverse[0], inverse[1], inverse[2]);
      skinUniforms.uInv1.value.set(inverse[3], inverse[4], inverse[5]);
      skinUniforms.uInv2.value.set(inverse[6], inverse[7], inverse[8]);
      hasKeyboard = true;
    },

    setEffects(effects) {
      colors.uColorA.value.set(...rgb(effects.colorA));
      colors.uColorB.value.set(...rgb(effects.colorB));
      colors.uMode.value = COLOR_MODES[effects.colorMode];
      core.value = effects.core;
      opacity.value = effects.opacity;
      glow.value = effects.glow;
      glowReach.value = effects.glowReachM;
      dim.value = effects.dim;
      skinUniforms.uSkin.value = effects.skin;
      skinUniforms.uRim.value = effects.rim;
      skinUniforms.uKeyLight.value = effects.keyLight;
      skin.set(effects.skinImage);
      reveal.set(effects.revealImage, effects.revealMix);
      revealPosition.value = effects.revealPosition;
      planeAspect.value = KEYBOARD_WIDTH_M / effects.fadeHeightM;
      particleUniforms.uStyle.value = PARTICLE_STYLES[effects.particleStyle];
      particleUniforms.uUseOwn.value = effects.particleColor ? 1 : 0;
      if (effects.particleColor) particleUniforms.uOwnColor.value.set(...rgb(effects.particleColor));
    },

    draw(bars, extras) {
      if (bars > 0 && buffer) {
        uploadRange.count = bars * FLOATS_PER_BAR;
        buffer.updateRanges.length = 0;
        buffer.updateRanges.push(uploadRange);
        buffer.needsUpdate = true;
      }
      if (geometry) geometry.instanceCount = bars;
      for (const mesh of meshes) mesh.visible = bars > 0;

      if (extras.particles > 0 && particleBuffer) {
        particleRange.count = extras.particles * FLOATS_PER_PARTICLE;
        particleBuffer.updateRanges.length = 0;
        particleBuffer.updateRanges.push(particleRange);
        particleBuffer.needsUpdate = true;
      }
      if (particleGeometry) particleGeometry.instanceCount = extras.particles;
      particleMesh.visible = extras.particles > 0;

      const hands = extras.hands;
      handUniforms.uHandCount.value = hands ? hands.count : 0;
      if (hands) {
        for (let i = 0; i < hands.count * 21; i++) {
          handUniforms.uHand.value[i].set(hands.points[i * 2], hands.points[i * 2 + 1]);
        }
        handUniforms.uHandSize.value.set(hands.sizes[0], hands.sizes[1]);
      }
      showMask(extras.person);
      occludeMesh.visible = hasKeyboard && inFront && maskShown !== null;

      if (extras.keyLight) {
        rasterizeLight(extras.keyLight, lightData);
        lightTexture.needsUpdate = true;
      }
      const lit = extras.keyLight !== null && skinUniforms.uKeyLight.value > 0;
      skinMesh.visible =
        hasKeyboard && (skinUniforms.uSkin.value > 0 || skinUniforms.uRim.value > 0 || lit);
      dimMesh.visible = dim.value > 0;

      renderer.render(scene, camera);
    },

    dispose(releaseContext) {
      renderer.clear();
      geometry?.dispose();
      particleGeometry?.dispose();
      dimGeometry.dispose();
      occludeGeometry.dispose();
      occludeMaterial.dispose();
      maskTexture?.dispose();
      emptyMask.dispose();
      skinGeometry.dispose();
      lightTexture.dispose();
      skin.set('');
      reveal.set('');
      emptyImage.dispose();
      for (const material of materials) material.dispose();
      dimMaterial.dispose();
      skinMaterial.dispose();
      particleMaterial.dispose();
      if (releaseContext) renderer.forceContextLoss();
      renderer.dispose();
    },
  };
}

export function createBarRenderer(
  canvas: HTMLCanvasElement,
  videoWidth: number,
  videoHeight: number,
  config: BarConfig,
  initialEffects?: Effects,
  onVisibleNote?: (event: NoteEvent) => void,
): BarRenderer {
  let effects: Effects =
    initialEffects ??
    preset('classic', {
      riseSpeedMps: config.riseSpeedMps,
      fadeHeightM: config.fadeHeightM,
      thicknessM: config.barDepthM,
    });
  const particleSettings = { amount: effects.particles, style: effects.particleStyle };

  function createTrack(buffered: boolean) {
    const model = createBarModel({
      riseSpeedMps: effects.riseSpeedMps,
      fadeHeightM: effects.fadeHeightM,
      barDepthM: effects.thicknessM,
      barWidth: effects.barWidth,
    });
    const particles = createParticleField(particleSettings);
    const playback = new NotePlayback(buffered);
    function commit(event: NoteEvent): void {
      const { kind, midi, timeMs } = event;
      if (!buffered) onVisibleNote?.(event);
      if (kind === 'on') {
        model.noteOn(midi, timeMs);
        particles.emit(midi, timeMs);
      } else model.noteOff(midi, timeMs);
    }
    return {
      model, particles, playback,
      advance(now: number) {
        playback.advance(now, commit);
        model.advance(now);
        particles.advance(now, 0);
      },
      clear() {
        playback.clear();
        model.clear();
        particles.clear();
      },
    };
  }
  type Track = ReturnType<typeof createTrack>;
  const live = createTrack(false);
  const { model, particles } = live;
  const painter = createPainter(canvas, videoWidth, videoHeight);
  painter.setEffects(effects);
  let calibrationNow: Calibration | null = null;
  const keyLight = new Float32Array(NUM_KEYS);
  /** Recent hand frames, oldest first. */
  let handShots: HandShot[] = [];
  /** Recent person masks, oldest first. */
  let personShots: PersonMask[] = [];
  let occlusionOn = true;

  /** Live uses the last observation. A recording can use the closest one. */
  function observationAt<T extends { timeMs: number }>(
    shots: T[], timeMs: number, exact: boolean, staleMs: number,
  ): T | null {
    let best: T | null = null;
    let bestGap = staleMs;
    for (let i = shots.length - 1; i >= 0; i--) {
      const shot = shots[i];
      if (!exact && shot.timeMs > timeMs + 20) continue;
      const gap = Math.abs(shot.timeMs - timeMs);
      if (gap <= bestGap) {
        best = shot;
        bestGap = gap;
      }
      if (!exact || shot.timeMs <= timeMs) break;
    }
    return best;
  }

  interface OpenView {
    track: Track;
    painter: Painter;
    reachMs: number;
  }
  const views = new Set<OpenView>();
  let reachMs = 0;

  function updateReach(): void {
    reachMs = 0;
    for (const view of views) reachMs = Math.max(reachMs, view.reachMs);
  }

  function eachTrack(change: (track: Track) => void): void {
    change(live);
    for (const view of views) change(view.track);
  }

  function receive(event: NoteEvent): void {
    if (model.hasCalibration()) eachTrack(track => track.playback.note(event));
  }

  function shareGeometry(): void {
    for (const p of [painter, ...[...views].map((v) => v.painter)]) {
      p.setGeometry(model.up());
      p.setKeyboard(model.hasCalibration() ? calibrationNow : null);
    }
  }

  /** Something is on screen whether or not any note is playing. */
  function ambient(): boolean {
    return effects.dim > 0 || (model.hasCalibration() && (effects.skin > 0 || effects.rim > 0));
  }

  /** Draw everything as at `timeMs` on `target`; `exact` for a view of the past. */
  function paint(target: Painter, timeMs: number, track: Track): number {
    const { model, particles } = track;
    const exact = track !== live;
    const visible = model.pack(timeMs, target.reserve(model.stored()), exact);
    const count = model.hasCalibration()
      ? particles.pack(
          timeMs,
          target.reserveParticles(particles.capacity()),
          (midi) => model.keyFrame(midi),
          model.up(),
          exact,
        )
      : 0;
    let light: Float32Array | null = null;
    if (effects.keyLight > 0 && model.hasCalibration()) {
      model.keyLight(timeMs, keyLight, exact);
      light = keyLight;
    }
    const skinShown = effects.skin > 0 || effects.rim > 0 || effects.keyLight > 0;
    const person = occlusionOn ? observationAt(personShots, timeMs, exact, PERSON_STALE_MS) : null;
    const hands = skinShown || person ? observationAt(handShots, timeMs, exact, HAND_STALE_MS) : null;
    target.draw(visible, {
      particles: count,
      keyLight: light,
      hands,
      person,
    });
    return visible + count;
  }

  let bufferWidth = 0;
  let bufferHeight = 0;
  /** True when the canvas holds something other than the current bars. */
  let dirty = true;
  let drawn = 0;
  let drawnAmbient = false;
  let destroyed = false;

  function resize(): void {
    if (destroyed) return;
    const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    // Before the canvas is laid out it has no displayed size; fall back to
    // the video's own.
    const cssWidth = canvas.clientWidth || videoWidth;
    const cssHeight = canvas.clientHeight || videoHeight;
    const width = Math.max(1, Math.round(cssWidth * ratio));
    const height = Math.max(1, Math.round(cssHeight * ratio));
    if (width === bufferWidth && height === bufferHeight) return;
    bufferWidth = width;
    bufferHeight = height;
    painter.setBufferSize(width, height);
    dirty = true;
  }
  resize();

  // Catches layout changes that are not window resizes (the stage changing
  // aspect ratio, the first layout after mounting).
  const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(resize);
  observer?.observe(canvas);

  return {
    setCalibration(calibration) {
      calibrationNow = calibration;
      eachTrack(track => {
        track.model.setCalibration(calibration);
        if (!track.model.hasCalibration()) track.clear();
      });
      shareGeometry();
      dirty = true;
    },

    setEffects(next) {
      effects = { ...next };
      eachTrack(track => track.model.setConfig({
        riseSpeedMps: effects.riseSpeedMps,
        fadeHeightM: effects.fadeHeightM,
        barDepthM: effects.thicknessM,
        barWidth: effects.barWidth,
      }));
      // Particles already in the air keep flying in the new style.
      Object.assign(particleSettings, { amount: effects.particles, style: effects.particleStyle });
      painter.setEffects(effects);
      for (const view of views) view.painter.setEffects(effects);
      dirty = true;
    },

    noteOn(midi, timeMs, historical) {
      receive({ kind: 'on', midi, timeMs, historical });
    },

    noteOff(midi, timeMs) {
      receive({ kind: 'off', midi, timeMs });
    },

    retract(midi, timeMs) {
      receive({ kind: 'retract', midi, timeMs });
    },

    setHands(frame) {
      const count = Math.min(2, frame.hands.length);
      const points = new Float32Array(84);
      const sizes: [number, number] = [0, 0];
      let kept = 0;
      for (let h = 0; h < count; h++) {
        const marks = frame.hands[h].landmarks;
        if (marks.length < 21) continue;
        for (let i = 0; i < 21; i++) {
          points[(kept * 21 + i) * 2] = marks[i].x;
          points[(kept * 21 + i) * 2 + 1] = marks[i].y;
        }
        sizes[kept] = Math.hypot(marks[9].x - marks[0].x, marks[9].y - marks[0].y);
        kept++;
      }
      const last = handShots[handShots.length - 1];
      if (last && frame.timeMs <= last.timeMs) return;
      handShots.push({ timeMs: frame.timeMs, points, count: kept, sizes });
      const oldest = frame.timeMs - reachMs - HAND_MEMORY_MS;
      if (handShots[0].timeMs < oldest) handShots = handShots.filter((s) => s.timeMs >= oldest);
    },

    setPerson(mask) {
      const last = personShots[personShots.length - 1];
      if (last && mask.timeMs <= last.timeMs) return;
      personShots.push(mask);
      const oldest = mask.timeMs - reachMs - PERSON_MEMORY_MS;
      if (personShots[0].timeMs < oldest) personShots = personShots.filter((s) => s.timeMs >= oldest);
    },

    setOcclusion(on) {
      occlusionOn = on;
      dirty = true;
    },

    frame(nowMs) {
      if (destroyed) return;
      live.advance(nowMs);
      // A frozen camera may not request frames for a long time. Keep
      // only the part of the score that a delayed output can still use.
      for (const view of views) view.track.playback.expire(nowMs - view.reachMs);
      const always = ambient();
      // Nothing to draw and nothing on the canvas: leave it alone.
      const busy = model.count() > 0 || particles.count() > 0;
      if (!busy && drawn === 0 && !always && !drawnAmbient && !dirty) {
        return;
      }
      drawn = paint(painter, nowMs, live);
      drawnAmbient = always;
      dirty = false;
    },

    resize,

    clear() {
      eachTrack(track => track.clear());
    },

    barCount: () => model.count() + live.playback.pending,

    openPastView(viewReachMs) {
      if (destroyed) throw new Error('the bar renderer has been destroyed');
      const viewCanvas = canvas.ownerDocument.createElement('canvas');
      viewCanvas.width = videoWidth;
      viewCanvas.height = videoHeight;
      const track = createTrack(true);
      track.model.setCalibration(calibrationNow);
      for (const note of live.playback.held()) track.playback.note(note);
      const view: OpenView = {
        track,
        painter: createPainter(viewCanvas, videoWidth, videoHeight),
        reachMs: Math.max(0, viewReachMs),
      };
      view.painter.setBufferSize(videoWidth, videoHeight);
      view.painter.setEffects(effects);
      views.add(view);
      shareGeometry();
      updateReach();
      return {
        canvas: viewCanvas,
        draw(timeMs) {
          if (!views.has(view)) return;
          track.advance(timeMs);
          paint(view.painter, timeMs, track);
        },
        close() {
          if (!views.delete(view)) return;
          view.painter.dispose(true);
          updateReach();
        },
      };
    },

    destroy() {
      if (destroyed) return;
      destroyed = true;
      observer?.disconnect();
      eachTrack(track => track.clear());
      for (const view of views) view.painter.dispose(true);
      views.clear();
      // The page mounts the next renderer on this same canvas.
      painter.dispose(false);
    },
  };
}
