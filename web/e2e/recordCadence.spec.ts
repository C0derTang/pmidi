import { expect, test } from '@playwright/test';
import type { BarRenderer } from '../src/render/bars';

test('the delayed overlay advances once per new video picture, including across a freeze', async ({ page }) => {
  await page.route('**/cadence', (route) => route.fulfill({ contentType: 'text/html', body: '<video muted></video>' }));
  await page.goto('/cadence');
  const { captured, drawn, size } = await page.evaluate(async () => {
    const path = '/src/record/recorder.ts';
    const { createRecorder } = await import(path) as typeof import('../src/record/recorder');
    const source = document.createElement('canvas');
    const ctx = source.getContext('2d')!;
    const video = document.querySelector('video')!;
    const stream = source.captureStream(0);
    const track = stream.getVideoTracks()[0] as CanvasCaptureMediaStreamTrack;
    video.srcObject = stream;
    function paint(value: number): void {
      ctx.fillStyle = `rgb(${value} 0 0)`;
      ctx.fillRect(0, 0, source.width, source.height);
      track.requestFrame();
    }
    paint(10);
    await video.play();

    const drawn: number[] = [];
    const canvas = document.createElement('canvas');
    const bars = {
      openPastView: () => ({ canvas, draw: (t: number) => drawn.push(t), close() {} }),
    } as unknown as BarRenderer;
    const recorder = createRecorder({
      picture: () => video,
      barsCanvas: canvas,
      size: () => source,
      audioTrack: () => null,
      bars: () => bars,
    });
    await recorder.start();
    const captured: number[] = [];
    let previous = -1;
    let tick = 0;
    let stopped = false;
    const step = (now: number): void => {
      if (!stopped) {
        const frame = new VideoFrame(video);
        if (frame.timestamp !== previous) captured.push(now);
        previous = frame.timestamp;
        frame.close();
        if (tick % 12 === 0 && tick !== 36 && tick !== 48) paint(tick + 40);
      }
      recorder.frame(now);
      if (++tick === 96) stopped = true;
      if (recorder.state().recording || recorder.state().busy) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
    while (!stopped) await new Promise((resolve) => setTimeout(resolve, 20));
    const result = await recorder.stop();
    track.stop();
    recorder.destroy();
    return { captured, drawn, size: result?.blob.size };
  });
  expect(size).toBeGreaterThan(0);
  expect(captured.length).toBeGreaterThanOrEqual(4);
  expect(drawn).toEqual(captured);
});
