/**
 * AudioWorklet processor for pmidi: collects render quanta of the first
 * (mono) input channel into fixed-size chunks and posts each one to the main
 * thread, together with the context frame number of its first sample.
 *
 * Message out:  { samples: Float32Array(blockSize), frame: number }
 *               (the sample buffer is transferred, not copied)
 * Message in:   'stop'  ends the processor
 *
 * Plain JavaScript in public/ on purpose. Vite serves this file unchanged in
 * both `vite dev` and `vite build`, whereas a TypeScript worklet is
 * transformed in dev but copied verbatim (and so fails to parse) when it is
 * referenced by URL in a build. tests/captureWorklet.test.ts runs this exact
 * file in node against stand-ins for the worklet globals.
 */

/* global AudioWorkletProcessor, registerProcessor, currentFrame */

class PmidiBlockProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const requested = options && options.processorOptions && options.processorOptions.blockSize;
    this.blockSize = Number.isInteger(requested) && requested > 0 ? requested : 512;
    this.buffer = new Float32Array(this.blockSize);
    this.fill = 0;
    this.startFrame = 0;
    this.stopped = false;
    this.port.onmessage = (event) => {
      if (event.data === 'stop') this.stopped = true;
    };
  }

  process(inputs) {
    if (this.stopped) return false;

    // With nothing connected (or a track that has ended) the input has no
    // channels. Count that as silence so chunk timing never stalls.
    const channel = inputs[0] && inputs[0][0];
    const frames = channel ? channel.length : 128;

    let read = 0;
    while (read < frames) {
      if (this.fill === 0) this.startFrame = currentFrame + read;
      const count = Math.min(frames - read, this.blockSize - this.fill);
      if (channel) {
        this.buffer.set(channel.subarray(read, read + count), this.fill);
      } else {
        this.buffer.fill(0, this.fill, this.fill + count);
      }
      this.fill += count;
      read += count;
      if (this.fill === this.blockSize) {
        const samples = this.buffer;
        this.port.postMessage({ samples, frame: this.startFrame }, [samples.buffer]);
        this.buffer = new Float32Array(this.blockSize);
        this.fill = 0;
      }
    }
    return true;
  }
}

registerProcessor('pmidi-block', PmidiBlockProcessor);
