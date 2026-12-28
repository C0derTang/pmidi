import { expect, test } from 'vitest';
import { refineFingers } from '../src/person/refineFingers';

test('a blurred finger continues onto a key, but a matching colour beyond it does not', () => {
  const width = 16;
  const skin = new Float32Array(width * 8).fill(0.04);
  const mask = new Uint8Array(skin.length).fill(64);
  const pixels = new Uint8ClampedArray(mask.length * 4);
  for (let i = 0; i < mask.length; i++) {
    pixels.set([85, 62, 51, 255], i * 4);
    if (i % width < 6) skin[i] = 0.9;
    if (i % width === 11) {
      pixels.set([228, 222, 203, 255], i * 4);
      mask[i] = 180;
      skin[i] = 0.65;
    }
  }
  refineFingers(mask, skin, pixels, width);
  expect(mask[10]).toBe(255);
  expect(mask[11]).toBeLessThan(128);
  expect(mask[12]).toBe(64);
});

test('without confident body-skin samples the original mask survives unchanged', () => {
  const mask = new Uint8Array(64).fill(110);
  const before = mask.slice();
  refineFingers(mask, new Float32Array(64).fill(0.35), new Uint8ClampedArray(256), 8);
  expect(mask).toEqual(before);
});

test('do not grow into a piano indistinguishable in colour from the hand', () => {
  const mask = new Uint8Array(128).fill(30);
  mask.fill(245, 0, 48);
  const skin = new Float32Array(128).fill(0.04);
  skin.fill(0.9, 0, 48);
  const before = mask.slice();
  refineFingers(mask, skin, new Uint8ClampedArray(512).fill(80), 16);
  expect(mask).toEqual(before);
});
