/**
 * Streaming sample-rate converter (windowed-sinc interpolation).
 *
 * Only used when the browser refuses to run the AudioContext at the rate the
 * note server wants; normally the browser resamples for us. Pure arithmetic,
 * so it runs under vitest in node.
 *
 * Output sample n is the band-limited input signal evaluated at input
 * position n * ratio (ratio = inputRate / outputRate), with position 0 being
 * the first sample ever passed in. The filter is symmetric, so it adds no
 * time shift: only a wait of `latencySamples` input samples before an output
 * sample can be produced.
 */

export interface ResamplerOptions {
  /** Zero crossings of the sinc on each side of the centre. More is sharper. */
  zeroCrossings?: number;
  /** Cutoff as a fraction of the lower Nyquist frequency. */
  rolloff?: number;
  /** Kaiser window beta. 7 gives roughly 70 dB of stopband rejection. */
  kaiserBeta?: number;
}

const TABLE_STEPS = 256;

function besselI0(x: number): number {
  let sum = 1;
  let term = 1;
  const quarter = (x * x) / 4;
  for (let k = 1; k < 64; k++) {
    term *= quarter / (k * k);
    sum += term;
    if (term < sum * 1e-12) break;
  }
  return sum;
}

function sinc(x: number): number {
  if (Math.abs(x) < 1e-9) return 1;
  const a = Math.PI * x;
  return Math.sin(a) / a;
}

export class StreamResampler {
  /** Input samples per output sample. */
  readonly ratio: number;
  /** Input samples that must follow a position before it can be output. */
  readonly latencySamples: number;

  private readonly halfWidth: number;
  private readonly table: Float32Array;
  /** Unconsumed input. buffer[0] is input sample number `bufferStart`. */
  private buffer: Float32Array;
  private bufferStart: number;
  private length: number;
  private outIndex = 0;

  constructor(
    readonly inputRate: number,
    readonly outputRate: number,
    options: ResamplerOptions = {},
  ) {
    if (!(inputRate > 0) || !(outputRate > 0)) {
      throw new Error(`invalid sample rates ${inputRate} -> ${outputRate}`);
    }
    const zeroCrossings = options.zeroCrossings ?? 16;
    const rolloff = options.rolloff ?? 0.92;
    const beta = options.kaiserBeta ?? 7;

    this.ratio = inputRate / outputRate;
    // Cutoff in cycles per input sample, relative to the input Nyquist.
    const cutoff = Math.min(1, outputRate / inputRate) * rolloff;
    this.halfWidth = Math.ceil(zeroCrossings / cutoff);
    this.latencySamples = this.halfWidth;

    const size = this.halfWidth * TABLE_STEPS;
    this.table = new Float32Array(size + 2);
    const i0Beta = besselI0(beta);
    for (let i = 0; i <= size; i++) {
      const x = i / TABLE_STEPS;
      const u = x / this.halfWidth;
      const window = besselI0(beta * Math.sqrt(Math.max(0, 1 - u * u))) / i0Beta;
      this.table[i] = sinc(cutoff * x) * window;
    }

    this.buffer = new Float32Array(Math.max(4096, this.halfWidth * 4));
    this.bufferStart = 0;
    this.length = 0;
    this.reset();
  }

  /** Number of output samples produced since construction or `reset`. */
  get produced(): number {
    return this.outIndex;
  }

  /** Forget all history; the next input sample becomes position 0. */
  reset(): void {
    // Silence before the start of the stream.
    this.buffer.fill(0, 0, this.halfWidth);
    this.bufferStart = -this.halfWidth;
    this.length = this.halfWidth;
    this.outIndex = 0;
  }

  /** Feed input; returns the output samples that became computable. */
  process(input: Float32Array): Float32Array {
    this.append(input);

    const { table, halfWidth, ratio, buffer } = this;
    const end = this.bufferStart + this.length;
    const out = new Float32Array(Math.ceil(input.length / ratio) + 2);
    let count = 0;

    for (;;) {
      const position = this.outIndex * ratio;
      const centre = Math.floor(position);
      if (centre + halfWidth >= end) break;
      const frac = position - centre;
      const base = centre - this.bufferStart;
      let sum = 0;
      let norm = 0;
      for (let k = -halfWidth + 1; k <= halfWidth; k++) {
        const t = Math.abs(k - frac) * TABLE_STEPS;
        const i = Math.floor(t);
        const weight = table[i] + (t - i) * (table[i + 1] - table[i]);
        sum += buffer[base + k] * weight;
        norm += weight;
      }
      out[count++] = sum / norm;
      this.outIndex++;
    }

    // Keep only what the next output sample still needs.
    const keepFrom = Math.floor(this.outIndex * ratio) - halfWidth + 1;
    const drop = Math.min(this.length, Math.max(0, keepFrom - this.bufferStart));
    if (drop > 0) {
      this.buffer.copyWithin(0, drop, this.length);
      this.bufferStart += drop;
      this.length -= drop;
    }
    return out.slice(0, count);
  }

  private append(input: Float32Array): void {
    const needed = this.length + input.length;
    if (needed > this.buffer.length) {
      const grown = new Float32Array(Math.max(needed, this.buffer.length * 2));
      grown.set(this.buffer.subarray(0, this.length));
      this.buffer = grown;
    }
    this.buffer.set(input, this.length);
    this.length += input.length;
  }
}
