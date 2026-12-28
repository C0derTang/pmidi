/**
 * The stage: the letterboxed box holding the video, the bar canvas and the
 * calibration SVG. All three exactly overlap, so one coordinate space, video
 * pixels, serves them all. Lead-owned.
 */

import type { Pt } from './keyboard/homography';

export interface Stage {
  el: HTMLElement;
  video: HTMLVideoElement;
  barsCanvas: HTMLCanvasElement;
  overlaySvg: SVGSVGElement;
  /** Intrinsic size of what is being shown; 0 until `setSize`. */
  width: number;
  height: number;
  /** Set the video-pixel size. Updates aspect ratio and the SVG viewBox. */
  setSize(width: number, height: number): void;
  /** Show `el` in place of the video (demo mode), or pass null to restore it. */
  setBackground(el: HTMLElement | null): void;
  /** Convert a pointer event's position to video pixels. */
  clientToVideo(clientX: number, clientY: number): Pt;
}

function need<T extends Element>(selector: string): T {
  const el = document.querySelector<T>(selector);
  if (!el) throw new Error(`missing element ${selector}`);
  return el;
}

export function createStage(): Stage {
  const el = need<HTMLElement>('#stage');
  const video = need<HTMLVideoElement>('#video');
  const barsCanvas = need<HTMLCanvasElement>('#bars');
  const overlaySvg = need<SVGSVGElement>('#overlay');
  let background: HTMLElement | null = null;

  const stage: Stage = {
    el,
    video,
    barsCanvas,
    overlaySvg,
    width: 0,
    height: 0,

    setSize(width, height) {
      stage.width = width;
      stage.height = height;
      el.style.setProperty('--stage-aspect', `${width} / ${height}`);
      el.style.setProperty('--stage-aspect-number', String(width / height));
      overlaySvg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      overlaySvg.setAttribute('preserveAspectRatio', 'none');
    },

    setBackground(next) {
      background?.remove();
      background = next;
      if (next) {
        el.insertBefore(next, el.firstChild);
        video.style.display = 'none';
      } else {
        video.style.display = '';
      }
    },

    clientToVideo(clientX, clientY) {
      const rect = el.getBoundingClientRect();
      return {
        x: ((clientX - rect.left) / rect.width) * stage.width,
        y: ((clientY - rect.top) / rect.height) * stage.height,
      };
    },
  };
  return stage;
}
