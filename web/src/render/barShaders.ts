/**
 * GLSL for the note bars. One instanced quad per bar, drawn three times:
 *
 *   halo pass   the soft glow around the slab (and a faint shadow, so a white
 *               bar still stands out where the video itself is bright)
 *   sides pass  the dimmer top and side faces of the slab's extrusion
 *   front pass  the bright rounded front face
 *
 * Each pass covers every bar before the next begins, so no bar's glow washes
 * over a neighbour and no bar's side face lies over a neighbour's front (all
 * fronts stand in one plane, with the sides behind it).
 *
 * All passes work in the "bar frame" described in barModel.ts and output
 * premultiplied colour, blended ONE / ONE_MINUS_SRC_ALPHA. The glow has
 * colour but little alpha, so it adds light to whatever is behind it; the
 * slab has full alpha, so it covers.
 */

export type BarPass = 'HALO' | 'SIDES' | 'FRONT';

/** How the look is tuned. Lengths are real-world metres. */
export const LOOK = {
  /** How far the glow reaches from the slab's edge. */
  glowReachM: 0.025,
  /** Corner radius of the slab. */
  cornerRadiusM: 0.0035,
  /** Brightness of the top and side faces relative to the front face. */
  capShade: 0.9,
  sideShade: 0.74,
} as const;

/**
 * A bar's colour from its key (0 = A0 .. 1 = C8): uMode 0 one colour, 1 a
 * blend from uColorA to uColorB up the keyboard, 2 a rainbow.
 */
export const COLOR_GLSL = /* glsl */ `
uniform vec3 uColorA;
uniform vec3 uColorB;
uniform float uMode;

vec3 hsv(float h, float s, float v) {
  vec3 k = clamp(abs(fract(h + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
  return v * mix(vec3(1.0), k, s);
}

vec3 keyColor(float key) {
  if (uMode > 1.5) return hsv(0.02 + 0.8 * key, 0.62, 1.0);
  if (uMode > 0.5) return mix(uColorA, uColorB, key);
  return uColorA;
}
`;

export const VERTEX_SHADER = /* glsl */ `
precision highp float;

uniform mat4 projectionMatrix;
uniform mat4 modelViewMatrix;
uniform vec2 uUp;        // unit vector bars rise along, video pixels
uniform float uPad;      // margin around the slab in metres (halo) ...
uniform float uPadPx;    // ... plus this many video pixels
uniform float uRadiusM;
#ifdef FRONT
uniform vec3 uInv0;
uniform vec3 uInv2;
out vec2 vImageU;
#endif

in vec3 position;        // quad corner, -1..1
in vec4 aKey;            // cx, cy, halfWidth, slope
in vec4 aSpan;           // bottomPx, topPx, fadePx, pxPerM
in vec2 aDepth;          // slab depth offset in the bar frame
in float aKeyPos;        // 0 (A0) .. 1 (C8)
in float aAlpha;
in float aJoined;        // the next strike shares this bar's bottom edge

out vec2 vP;             // position relative to the front face's centre
flat out vec2 vHalf;     // front face half size
flat out vec2 vDepth;
flat out vec4 vInfo;     // centre height, fadePx, pxPerM, corner radius
flat out float vKey;
flat out float vAlpha;
flat out float vSeamLimit;

void main() {
  vKey = aKeyPos;
  // Keep the 3D cap inside the moving edges, even on the first frame
  // of a thick bar. Leave at least half the span for its front face.
  float span = max(aSpan.y - aSpan.x, 0.0);
  vAlpha = span > 0.0 ? aAlpha : 0.0;
  vSeamLimit = aJoined * 0.5 * span;
  vec2 depth = aDepth * min(1.0, 0.5 * span / max(abs(aDepth.y), 1e-6));
  float bottom = aSpan.x - min(depth.y, 0.0);
  float top = aSpan.y - max(depth.y, 0.0);
  vec2 halfSize = vec2(aKey.z, 0.5 * (top - bottom));
  float centre = 0.5 * (top + bottom);
  float pad = uPad * aSpan.w + uPadPx;

  vec2 lo = -halfSize - pad + min(depth, vec2(0.0));
  vec2 hi = halfSize + pad + max(depth, vec2(0.0));
  vec2 p = mix(lo, hi, position.xy * 0.5 + 0.5);

  vP = p;
  vHalf = halfSize;
  vDepth = depth;
  vInfo = vec4(centre, aSpan.z, aSpan.w, min(uRadiusM * aSpan.w, min(halfSize.x, halfSize.y)));

  vec2 right = vec2(-uUp.y, uUp.x);
  float y = p.y + centre + aKey.w * p.x;
  vec2 px = aKey.xy + right * p.x + uUp * y;
#ifdef FRONT
  // Trace each pixel back down to the strike line. Interpolate homogeneous
  // coordinates so even the edges of adjacent notes share one picture.
  vec3 foot = vec3(px - uUp * (p.y + centre), 1.0);
  vImageU = vec2(dot(uInv0, foot), dot(uInv2, foot));
#endif
  gl_Position = projectionMatrix * modelViewMatrix * vec4(px, 0.0, 1.0);
}
`;

export const FRAGMENT_SHADER = /* glsl */ `
precision highp float;

uniform float uPx;        // video pixels per drawing-buffer pixel
uniform float uPad;
uniform float uCapShade;
uniform float uSideShade;
uniform float uCore;      // 0 all colour .. 1 white middle
uniform float uOpacity;   // the face's opacity
uniform float uGlow;      // glow strength
uniform float uRevealMix;
#ifdef FRONT
in vec2 vImageU;
uniform sampler2D uReveal;
uniform float uRevealPosition;
uniform float uPlaneAspect;
#endif

in vec2 vP;
flat in vec2 vHalf;
flat in vec2 vDepth;
flat in vec4 vInfo;
flat in float vKey;
flat in float vAlpha;
flat in float vSeamLimit;

out vec4 outColor;

float sdBox(vec2 p, vec2 b) {
  vec2 q = abs(p) - b;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
}

// Signed distance to the box of half size b swept along d (d.x, d.y >= 0):
// the outline of an extruded slab, a hexagon.
float sdSweep(vec2 p, vec2 b, vec2 d) {
  vec2 v[6];
  v[0] = vec2(-b.x, -b.y);
  v[1] = vec2(b.x, -b.y);
  v[2] = vec2(b.x + d.x, -b.y + d.y);
  v[3] = b + d;
  v[4] = vec2(-b.x + d.x, b.y + d.y);
  v[5] = vec2(-b.x, b.y);
  float dd = dot(p - v[0], p - v[0]);
  float s = 1.0;
  for (int i = 0, j = 5; i < 6; j = i, i++) {
    vec2 e = v[j] - v[i];
    vec2 w = p - v[i];
    vec2 q = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-8), 0.0, 1.0);
    dd = min(dd, dot(q, q));
    bvec3 c = bvec3(p.y >= v[i].y, p.y < v[j].y, e.x * w.y > e.y * w.x);
    if (all(c) || all(not(c))) s = -s;
  }
  return s * sqrt(dd);
}

${COLOR_GLSL}

float coverage(float dist) {
  return clamp(0.5 - dist / uPx, 0.0, 1.0);
}

void main() {
  // Mirror so the depth offset points into the positive quadrant; the box is
  // symmetric, so this changes nothing but the bookkeeping.
  vec2 p = vP;
  vec2 d = vDepth;
  if (d.x < 0.0) { p.x = -p.x; d.x = -d.x; }
  if (d.y < 0.0) { p.y = -p.y; d.y = -d.y; }

  float radius = vInfo.w;
  vec2 b = vHalf - radius;
  float distHull = sdSweep(p, b, d) - radius;
  float inHull = coverage(distHull);

  // Hold the picture at full contrast for longer so the upper half
  // stays legible. The tip still disappears at the same fade height.
  float height = vP.y + vInfo.x;
  float fadeStart = mix(0.1, 0.55, uRevealMix);
  float t = clamp((height / max(vInfo.y, 1e-3) - fadeStart) / (1.0 - fadeStart), 0.0, 1.0);
  float fade = (1.0 - t * t * (3.0 - 2.0 * t)) * vAlpha;

  // Separate touching repeats with a narrow transparent stripe inside
  // the older tail. Cap its width so short taps remain visible.
  if (vSeamLimit > 0.0) {
    float fromBottom = vP.y + vHalf.y - min(vDepth.y, 0.0);
    float seam = min(vSeamLimit, max(1.5 * uPx, 0.004 * vInfo.z));
    fade *= smoothstep(seam - 0.5 * uPx, seam + 0.5 * uPx, fromBottom);
  }

  float distFront = sdBox(p, b) - radius;
  vec3 tint = keyColor(vKey);

#if defined(HALO)
  // Keep neighbouring lanes clear even on foreshortened keys.
  float reach = max(uPad * min(vInfo.z, 240.0 * vHalf.x), 1e-3);
  float g = max(distHull, 0.0) / reach;
  float window = clamp(1.0 - g, 0.0, 1.0);
  float glow = (0.32 * exp(-g * 9.0) + 0.12 * exp(-g * 3.2)) * window * window;
  // Wider and flatter than the glow: over a bright picture the light has
  // nothing to add to, and this is what keeps the bar's outline readable.
  float shadow = 0.28 * exp(-g * 2.8) * window * min(uGlow, 1.0);
  float outside = (1.0 - inHull) * fade * fade;
  // The glow takes the bar's colour, lifted toward white where it is
  // strongest so that a dark colour still reads as light.
  vec3 light = mix(tint, vec3(1.0), 0.25 * exp(-g * 6.0));
  outColor = vec4(light * glow * uGlow * outside, shadow * outside);
#elif defined(SIDES)
  // Reach one pixel under the front face so no background shows through the
  // seam between the two.
  float notFront = 1.0 - coverage(distFront + uPx);
  // Above the line from the front face's corner along the depth offset is the
  // top (or bottom) face, below it the side face.
  vec2 fromCorner = p - b;
  float split = (d.x * fromCorner.y - d.y * fromCorner.x) / max(length(d), 1e-4);
  float cap = clamp(0.5 + split / uPx, 0.0, 1.0);
  // Let the extrusion disappear before its translucent front.
  float alpha = min(inHull, notFront) * fade * fade * uOpacity;
  outColor = vec4(tint * mix(uSideShade, uCapShade, cap) * alpha, alpha);
#else
  // Brightest along the middle, tinted toward the edges: a plane of light.
  float across = clamp(abs(p.x) / max(b.x + radius, 1e-3), 0.0, 1.0);
  float coreMix = uCore * (1.0 - across * across * 0.85);
  vec3 face = mix(tint, vec3(1.0), coreMix);
  if (uRevealMix > 0.0) {
    // Same cover crop as the panel preview. Height is measured from the
    // keyboard, independent of where the moving note starts and ends.
    vec2 uv = vec2(vImageU.x / max(vImageU.y, 1e-6), 1.0 - height / vInfo.y);
    vec2 size = vec2(textureSize(uReveal, 0));
    float ratio = uPlaneAspect * size.y / size.x;
    vec2 crop = min(vec2(ratio, 1.0 / ratio), vec2(1.0));
    vec3 picture = texture(uReveal, uv * crop + (1.0 - crop) * uRevealPosition).rgb;
    face = mix(face, picture, uRevealMix);
  }
  float alpha = coverage(distFront) * fade * uOpacity;
  // A glass face lets light through: keep its colour while its alpha drops.
  outColor = vec4(face * coverage(distFront) * fade * mix(1.0, uOpacity, 0.5), alpha);
#endif
}
`;

/** A full-picture darkening under the effects, a little stronger at the corners. */
export const DIM_VERTEX_SHADER = /* glsl */ `
precision highp float;
in vec3 position;
out vec2 vUv;
void main() {
  vUv = position.xy;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

export const DIM_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
uniform float uDim;
in vec2 vUv;
out vec4 outColor;
void main() {
  float vignette = smoothstep(0.5, 1.6, length(vUv));
  float a = clamp(uDim * (0.8 + 0.5 * vignette), 0.0, 0.95);
  outColor = vec4(0.0, 0.0, 0.0, a);
}
`;

/**
 * The skin over the keyboard: a picture (or the bar colours) laid on the
 * keys in perspective, keys lighting up while their notes sound, and a rim
 * of light along the back and front edges. The quad is drawn a little larger
 * than the keyboard for the rim's glow; each fragment finds its keyboard
 * coordinates (u across, v back to front) through the inverse homography.
 */
export const SKIN_VERTEX_SHADER = /* glsl */ `
precision highp float;
uniform mat4 projectionMatrix;
uniform mat4 modelViewMatrix;
in vec3 position;        // video pixels
out vec2 vPx;
void main() {
  vPx = position.xy;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position.xy, 0.0, 1.0);
}
`;

const HAND_GLSL = /* glsl */ `
uniform vec2 uHand[42];    // landmarks of up to two hands, video px
uniform float uHandCount;
uniform vec2 uHandSize;    // wrist to middle knuckle, px, per hand
const int BONE_A[20] = int[20](0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 0, 0, 0, 5);
const int BONE_B[20] = int[20](1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 5, 9, 17, 17);

float segment(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a;
  float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-4), 0.0, 1.0);
  return length(p - a - ab * t);
}

/** 1 where no hand is, 0 under a hand: the hands stay in front of the skin. */
float handMask(vec2 p) {
  float covered = 0.0;
  for (int h = 0; h < 2; h++) {
    if (float(h) >= uHandCount) break;
    int o = h * 21;
    float size = h == 0 ? uHandSize.x : uHandSize.y;
    if (size < 1.0) continue;
    float finger = 0.16 * size;
    float d = 1e9;
    for (int i = 0; i < 20; i++) {
      // The last four join the palm, which is wider than a finger.
      float width = i < 16 ? finger : 0.3 * size;
      d = min(d, segment(p, uHand[o + BONE_A[i]], uHand[o + BONE_B[i]]) - width);
    }
    // The middle of the palm.
    vec2 palm = (uHand[o] + uHand[o + 5] + uHand[o + 9] + uHand[o + 13] + uHand[o + 17]) / 5.0;
    d = min(d, length(p - palm) - 0.55 * size);
    covered = max(covered, 1.0 - smoothstep(0.0, 0.12 * size, d));
  }
  return 1.0 - covered;
}
`;

export const SKIN_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
uniform vec3 uInv0;      // rows of the inverse homography, video px -> (u, v)
uniform vec3 uInv1;
uniform vec3 uInv2;
uniform float uSkin;
uniform float uRim;
uniform float uKeyLight;
uniform float uHasImage;
uniform sampler2D uImage;
uniform sampler2D uLight;  // how lit the keyboard is at u (red channel)
${HAND_GLSL}
${COLOR_GLSL}
in vec2 vPx;
out vec4 outColor;

void main() {
  vec3 p = vec3(vPx, 1.0);
  vec3 h = vec3(dot(uInv0, p), dot(uInv1, p), dot(uInv2, p));
  vec2 uv = h.xy / h.z;
  float u = uv.x;
  float v = uv.y;

  float inU = smoothstep(-0.004, 0.002, u) * (1.0 - smoothstep(0.998, 1.004, u));
  float inV = smoothstep(-0.02, 0.01, v) * (1.0 - smoothstep(0.97, 1.0, v));
  float inside = inU * inV;

  vec3 base = uHasImage > 0.5 ? texture(uImage, vec2(u, v)).rgb : keyColor(clamp(u, 0.0, 1.0));
  float skin = uSkin * inside * (0.75 + 0.25 * (1.0 - v));

  float lit = uKeyLight * texture(uLight, vec2(clamp(u, 0.0, 1.0), 0.5)).r * inside;
  vec3 litColor = mix(keyColor(clamp(u, 0.0, 1.0)), vec3(1.0), 0.35);

  float rimBack = exp(-abs(v) / 0.035);
  float rimFront = 0.6 * exp(-abs(v - 1.0) / 0.03);
  float rim = uRim * (rimBack + rimFront) * inU;
  vec3 rimColor = mix(keyColor(clamp(u, 0.0, 1.0)), vec3(1.0), 0.45);

  vec3 light = litColor * lit * 0.9 + rimColor * rim;
  float mask = uHandCount > 0.5 ? handMask(vPx) : 1.0;
  outColor = vec4(base * skin + light, skin + 0.2 * min(1.0, lit + rim)) * mask;
}
`;

/**
 * Particles: one instanced quad each, the shape chosen by uStyle (0
 * sparkle, 1 petal, 2 mote). Positions come in video pixels from
 * particles.ts.
 */
export const PARTICLE_VERTEX_SHADER = /* glsl */ `
precision highp float;
uniform mat4 projectionMatrix;
uniform mat4 modelViewMatrix;
uniform float uPx;
in vec3 position;        // quad corner, -1..1
in vec4 aP0;             // x, y, size (px), alpha
in vec2 aP1;             // angle, key
out vec2 vQ;
flat out float vAlpha;
flat out float vKey;
void main() {
  // The quad is twice the particle's size, for its glow; never under a few
  // drawing-buffer pixels, or it would flicker.
  float size = max(aP0.z, 1.5 * uPx);
  float c = cos(aP1.x);
  float s = sin(aP1.x);
  vec2 q = position.xy * 2.0;
  vec2 r = vec2(c * q.x - s * q.y, s * q.x + c * q.y) * size;
  vQ = q;
  vAlpha = aP0.w;
  vKey = aP1.y;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(aP0.xy + r, 0.0, 1.0);
}
`;

export const PARTICLE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
uniform float uStyle;
uniform float uUseOwn;   // 1: uOwnColor, 0: the bar colour of the key
uniform vec3 uOwnColor;
${COLOR_GLSL}
in vec2 vQ;
flat in float vAlpha;
flat in float vKey;
out vec4 outColor;
void main() {
  vec3 tint = uUseOwn > 0.5 ? uOwnColor : keyColor(vKey);
  float r2 = dot(vQ, vQ);
  vec3 color;
  float alpha;
  if (uStyle < 0.5) {
    // Sparkle: a hot core and four thin rays.
    float core = exp(-r2 * 7.0);
    float rays = exp(-abs(vQ.x) * 16.0) * exp(-abs(vQ.y) * 2.4)
               + exp(-abs(vQ.y) * 16.0) * exp(-abs(vQ.x) * 2.4);
    float a = core + 0.55 * rays;
    color = mix(tint, vec3(1.0), core * 0.7) * a;
    alpha = 0.35 * a;
  } else if (uStyle < 1.5) {
    // Petal: a soft-edged oval with a notch at its tip, and a faint glow.
    vec2 e = vec2(vQ.x * 1.25, vQ.y * 2.1);
    float d = length(e);
    float notch = smoothstep(0.0, 0.35, abs(vQ.x)) + smoothstep(-0.2, -0.45, vQ.y);
    float body = (1.0 - smoothstep(0.7, 0.95, d)) * clamp(notch, 0.0, 1.0);
    float glow = 0.25 * exp(-r2 * 2.0);
    color = mix(tint, vec3(1.0), 0.35 * (1.0 - d)) * body + tint * glow;
    alpha = 0.85 * body + 0.15 * glow;
  } else {
    // Mote: a soft round glow.
    float a = exp(-r2 * 3.2);
    color = mix(tint, vec3(1.0), 0.3 * a) * a;
    alpha = 0.3 * a;
  }
  outColor = vec4(color, alpha) * vAlpha;
}
`;

/**
 * Keeps the player in front of everything drawn: a full-picture pass, drawn
 * after the bars, particles and skin, that scales what is on the
 * canvas by (1 - cover), where cover is how surely the segmenter saw the
 * player at that pixel. Blended ZERO / ONE_MINUS_SRC_ALPHA, so it only takes
 * away. The renderer skips this pass when looking at the player from
 * beyond the keyboard.
 */
export const OCCLUDE_VERTEX_SHADER = /* glsl */ `
precision highp float;
in vec3 position;
out vec2 vUv;
void main() {
  // Texture coordinates with rows from the top, as the mask is stored.
  vUv = vec2(position.x + 1.0, 1.0 - position.y) * 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

export const OCCLUDE_FRAGMENT_SHADER = /* glsl */ `
precision highp float;
uniform vec2 uVideoSize;
uniform sampler2D uMask;   // the player, red channel
uniform vec3 uBackEdge;
${HAND_GLSL}
in vec2 vUv;
out vec4 outColor;
void main() {
  float confidence = texture(uMask, vUv).r;
  // Dark piano panels can look like a continuation of the player's arm.
  // Require strong evidence away from the tracked fingers.
  float cover = smoothstep(0.55, 0.84, confidence);
  // The low-resolution segmenter blurs fingers into the keys. Use the
  // landmarks only to reinforce uncertain edges. A hand-shaped cutout on
  // its own can erase neighbouring bars, especially from a side camera.
  if (uHandCount > 0.5 && confidence > 0.28 && confidence < 0.84) {
    float hand = 1.0 - handMask(vUv * uVideoSize);
    cover = max(cover, hand * smoothstep(0.28, 0.50, confidence));
  }
  // A blurred fingertip can cover the entire first frame of a treble
  // note. Within a few mask pixels of the strike line, only a definite
  // foreground silhouette can hide it. Feather into normal occlusion.
  float distancePx = abs(dot(uBackEdge, vec3(vUv * uVideoSize, 1.0)));
  float nearKey = 1.0 - smoothstep(0.006, 0.021, distancePx / uVideoSize.y);
  cover = mix(cover, smoothstep(0.88, 0.97, confidence), nearKey);
  outColor = vec4(0.0, 0.0, 0.0, cover);
}
`;
