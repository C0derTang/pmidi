/**
 * A fast-moving hand may score barely above background from the wrist
 * onwards. Extend the model's confident body-skin region through connected
 * pixels of similar colour. Sample the player afresh for each frame so
 * lighting and skin tone aren't assumptions, and a moving hand can't leave
 * a trail of cutouts over the keys.
 */
export function refineFingers(mask: Uint8Array, skin: Float32Array, rgba: Uint8ClampedArray, width: number): void {
  let count = 0, red = 0, green = 0, blue = 0;
  for (let i = 0; i < mask.length; i++) {
    if (skin[i] < 0.75) continue;
    count++;
    red += rgba[i * 4];
    green += rgba[i * 4 + 1];
    blue += rgba[i * 4 + 2];
  }
  if (count < 32) return;
  red /= count;
  green /= count;
  blue /= count;

  const queue = new Int32Array(mask.length);
  const candidate = new Uint8Array(mask.length);
  let end = 0;
  let backgroundMatches = 0;
  for (let i = 0; i < mask.length; i++) {
    const r = rgba[i * 4] - red;
    const g = rgba[i * 4 + 1] - green;
    const b = rgba[i * 4 + 2] - blue;
    // Allow variation in brightness across the hand, less in chroma.
    const distance = (r - g) ** 2 + (g - b) ** 2 + 0.25 * g * g;
    if (distance < 32 * 32) {
      if (mask[i] < 40) backgroundMatches++;
      if (skin[i] > 0.75) queue[end++] = i;
      else if (skin[i] > 0.025) candidate[i] = 1;
    } else if (distance > 48 * 48 && mask[i] < 220 && skin[i] > 0.6 * (mask[i] / 255)) {
      // Disagreeing colour at an uncertain edge is often a key between fingers.
      mask[i] = Math.round(mask[i] * 0.5);
    }
  }

  // When the keys or wall share the sampled colour, extending the hand
  // could swallow a large part of the background. Keep the model outline.
  if (backgroundMatches > mask.length * 0.05) return;

  function visit(i: number): void {
    if (candidate[i]) {
      candidate[i] = 0;
      queue[end++] = i;
    }
  }
  for (let n = 0; n < end; n++) {
    const i = queue[n];
    mask[i] = 255;
    if (i % width > 0) visit(i - 1);
    if (i % width < width - 1) visit(i + 1);
    visit(i - width);
    visit(i + width);
  }
}
