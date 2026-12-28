/**
 * MediaPipe's multiclass selfie segmenter, wrapped so that nothing else
 * touches MediaPipe: a picture goes in, a mask of where the person is comes
 * out, one byte per pixel of the picture given (0 not a person, 255 surely).
 *
 * The small "selfie" model was tried first and rejected: seen from beside a
 * piano it marks much of the keyboard as person. The multiclass one (16 MB)
 * also provides a body-skin class to help locate blurred fingertips.
 *
 * Runs inside personWorker.ts. Like hand tracking it loads only from the
 * page's own server, where scripts/fetch_hand_model.sh puts the files.
 */

import { ImageSegmenter } from '@mediapipe/tasks-vision';
import {
  checkAsset,
  fetchAsset,
  HAND_WASM_BINARY,
  HAND_WASM_LOADER,
  type Delegate,
} from '../hands/detector';
import { refineFingers } from './refineFingers';

export const PERSON_MODEL_PATH = 'models/selfie_multiclass_256x256.tflite';

export interface SegmenterOptions {
  wasmBase: string;
  modelUrl: string;
}

export interface Segmenter {
  delegate: Delegate;
  /** Where the person is in `image`: width * height bytes, row by row from the top. */
  segment(image: TexImageSource, timestampMs: number): { data: Uint8Array; width: number; height: number };
  close(): void;
}

export async function createSegmenter(options: SegmenterOptions): Promise<Segmenter> {
  const loaderUrl = `${options.wasmBase}/${HAND_WASM_LOADER}`;
  const wasmBinaryPath = `${options.wasmBase}/${HAND_WASM_BINARY}`;
  const model = await fetchAsset(options.modelUrl);
  await Promise.all([checkAsset(loaderUrl, 'javascript'), checkAsset(wasmBinaryPath, 'wasm')]);

  // See detector.ts: a module Worker has to load MediaPipe's runtime itself.
  const globals = globalThis as { ModuleFactory?: unknown };
  const loaded = (await import(/* @vite-ignore */ loaderUrl)) as { default?: unknown };
  const factory = loaded.default ?? globals.ModuleFactory;
  if (typeof factory !== 'function') throw new Error(`cannot load ${loaderUrl}`);

  async function make(delegate: Delegate): Promise<ImageSegmenter> {
    globals.ModuleFactory = factory;
    return ImageSegmenter.createFromOptions(
      { wasmLoaderPath: '', wasmBinaryPath },
      {
        baseOptions: { modelAssetBuffer: model.slice(), delegate },
        runningMode: 'VIDEO',
        outputConfidenceMasks: true,
        outputCategoryMask: false,
      },
    );
  }

  let delegate: Delegate = 'GPU';
  let segmenter: ImageSegmenter;
  try {
    segmenter = await make('GPU');
  } catch (error) {
    console.warn('person: no GPU delegate, using the CPU', error);
    delegate = 'CPU';
    segmenter = await make('CPU');
  }

  const canvas = typeof OffscreenCanvas === 'undefined' ? null : new OffscreenCanvas(1, 1);
  const context = canvas?.getContext('2d', { willReadFrequently: true });
  let lastMs = -Infinity;
  return {
    delegate,
    segment(image, timestampMs) {
      // MediaPipe refuses a timestamp that is not later than the last.
      const ms = Math.max(Math.round(timestampMs), lastMs + 1);
      lastMs = ms;
      const result = segmenter.segmentForVideo(image, ms);
      try {
        const background = result.confidenceMasks?.[0];
        if (!background) throw new Error('the segmenter gave no mask');
        const { width, height } = background;
        const values = background.getAsFloat32Array();
        const data = new Uint8Array(width * height);
        for (let i = 0; i < data.length; i++) {
          const person = 1 - values[i];
          data[i] = person <= 0 ? 0 : person >= 1 ? 255 : Math.round(person * 255);
        }
        const skin = result.confidenceMasks?.[2];
        if (canvas && context && skin && !(image instanceof ImageData)) {
          if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
          }
          context.drawImage(image, 0, 0, width, height);
          const pixels = context.getImageData(0, 0, width, height).data;
          refineFingers(data, skin.getAsFloat32Array(), pixels, width);
        }
        return { data, width, height };
      } finally {
        result.close();
      }
    },
    close() {
      segmenter.close();
    },
  };
}
