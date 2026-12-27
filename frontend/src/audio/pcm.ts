// PCM conversion for microphone capture (Implementation Phase 1, A5).
//
// Pure functions and one stateful streaming resampler. Nothing here touches
// the browser, logs samples or keeps audio beyond the call that needs it.
//
// Wire format (A1, D-033): audio/L16;rate=16000;channels=1, RFC 2586 linear
// PCM, signed 16-bit, network byte order (big-endian), 16 kHz, mono.

import { AUDIO_CONTENT_TYPE } from "../api/contracts.ts";

export const TARGET_SAMPLE_RATE = 16000;
/** About 0.5 s per chunk at 16 kHz (plan §3.1; final limits are an A6 setting). */
export const CHUNK_SAMPLES = 8000;
export const WIRE_CONTENT_TYPE = AUDIO_CONTENT_TYPE;

export class InvalidAudioError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InvalidAudioError";
  }
}

/**
 * Average all channels into one. Every channel must be a Float32Array of the
 * same length, and every sample a finite number (NaN or ±Infinity means the
 * audio pipeline produced garbage, which is reported, not hidden).
 */
export function downmixToMono(channels: readonly Float32Array[]): Float32Array {
  if (channels.length === 0) {
    throw new InvalidAudioError("an audio frame has no channels");
  }
  const length = channels[0].length;
  for (const channel of channels) {
    if (!(channel instanceof Float32Array)) {
      throw new InvalidAudioError("audio channels must be Float32Array");
    }
    if (channel.length !== length) {
      throw new InvalidAudioError("audio channels have different lengths");
    }
  }
  const mono = new Float32Array(length);
  const scale = 1 / channels.length;
  for (let i = 0; i < length; i++) {
    let sum = 0;
    for (const channel of channels) {
      sum += channel[i];
    }
    if (!Number.isFinite(sum)) {
      throw new InvalidAudioError("an audio frame contains a non-finite sample");
    }
    mono[i] = channels.length === 1 ? sum : sum * scale;
  }
  return mono;
}

/**
 * One float sample in [-1, 1] to signed 16-bit. Values outside the range are
 * clamped (never wrapped), so loud input saturates instead of flipping sign.
 */
export function floatToInt16(sample: number): number {
  if (Number.isNaN(sample)) {
    throw new InvalidAudioError("cannot convert NaN to PCM");
  }
  const s = sample > 1 ? 1 : sample < -1 ? -1 : sample;
  const v = Math.round(s < 0 ? s * 32768 : s * 32767);
  return v === 0 ? 0 : v; // no negative zero
}

export function floatsToInt16(samples: Float32Array): Int16Array {
  const out = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = floatToInt16(samples[i]);
  }
  return out;
}

/** Signed 16-bit samples as RFC 2586 L16 bytes: big-endian, two bytes per sample. */
export function encodeL16BigEndian(samples: Int16Array): ArrayBuffer {
  const buffer = new ArrayBuffer(samples.length * 2);
  const view = new DataView(buffer);
  for (let i = 0; i < samples.length; i++) {
    view.setInt16(i * 2, samples[i], false);
  }
  return buffer;
}

/** The inverse of encodeL16BigEndian (tests and diagnostics; no audio is kept). */
export function decodeL16BigEndian(buffer: ArrayBuffer): Int16Array {
  if (buffer.byteLength % 2 !== 0) {
    throw new InvalidAudioError("L16 data must have an even number of bytes");
  }
  const view = new DataView(buffer);
  const out = new Int16Array(buffer.byteLength / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = view.getInt16(i * 2, false);
  }
  return out;
}

function sinc(x: number): number {
  if (x === 0) {
    return 1;
  }
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

/** Blackman window on [-1, 1]. */
function blackman(u: number): number {
  if (u <= -1 || u >= 1) {
    return 0;
  }
  const t = (u + 1) / 2; // 0..1
  return 0.42 - 0.5 * Math.cos(2 * Math.PI * t) + 0.08 * Math.cos(4 * Math.PI * t);
}

/**
 * Streaming band-limited resampler (windowed-sinc interpolation).
 *
 * - Output sample n sits at input time n * inRate / outRate. That position is
 *   computed with integer arithmetic for every n, so the timing never drifts,
 *   however the input is split into blocks.
 * - When downsampling, the kernel is a low-pass filter below the output
 *   Nyquist frequency (anti-aliasing). Each output's weights are normalised,
 *   so DC gain is exactly 1.
 * - Splitting the input into blocks gives exactly the same output as one
 *   block: no sample is lost or repeated between chunks.
 * - flush() ends a segment: the remaining outputs are computed with zero
 *   padding past the end. A segment of N input samples gives exactly
 *   ceil(N * outRate / inRate) outputs.
 * - At 16 kHz input it is an exact pass-through.
 */
export class StreamingResampler {
  readonly inRate: number;
  readonly outRate: number;
  private readonly passthrough: boolean;
  private readonly halfWidth: number; // kernel half-width, in input samples
  private readonly cutoff: number; // relative to the input Nyquist frequency
  private buffer = new Float32Array(0);
  private bufferStart = 0; // absolute input index of buffer[0]
  private totalIn = 0;
  private nextOut = 0;

  constructor(inRate: number, outRate: number = TARGET_SAMPLE_RATE) {
    for (const [name, rate] of [
      ["input", inRate],
      ["output", outRate],
    ] as const) {
      if (!Number.isInteger(rate) || rate < 1000 || rate > 1_000_000) {
        throw new InvalidAudioError(`unsupported ${name} sample rate: ${rate}`);
      }
    }
    this.inRate = inRate;
    this.outRate = outRate;
    this.passthrough = inRate === outRate;
    const ratio = Math.min(1, outRate / inRate);
    // Cut off a little below the output Nyquist frequency, so the transition band
    // lies below it; widen the kernel as the ratio falls.
    this.cutoff = 0.9 * ratio;
    this.halfWidth = Math.ceil(16 / ratio);
  }

  /** Input samples consumed so far in this segment. */
  get inputSamples(): number {
    return this.totalIn;
  }

  /** Output samples produced so far in this segment. */
  get outputSamples(): number {
    return this.nextOut;
  }

  push(input: Float32Array): Float32Array {
    if (this.passthrough) {
      this.totalIn += input.length;
      this.nextOut += input.length;
      return input.slice();
    }
    this.append(input);
    return this.produce(false);
  }

  flush(): Float32Array {
    const out = this.passthrough ? new Float32Array(0) : this.produce(true);
    this.buffer = new Float32Array(0);
    this.bufferStart = 0;
    this.totalIn = 0;
    this.nextOut = 0;
    return out;
  }

  private append(input: Float32Array): void {
    const merged = new Float32Array(this.buffer.length + input.length);
    merged.set(this.buffer, 0);
    merged.set(input, this.buffer.length);
    this.buffer = merged;
    this.totalIn += input.length;
  }

  private produce(final: boolean): Float32Array {
    const out: number[] = [];
    const h = this.halfWidth;
    for (;;) {
      const n = this.nextOut;
      const num = n * this.inRate;
      const i0 = Math.floor(num / this.outRate);
      if (final) {
        // Outputs exist only for positions inside the segment.
        if (num >= this.totalIn * this.outRate) {
          break;
        }
      } else if (i0 + h >= this.totalIn) {
        break; // not enough look-ahead yet
      }
      const frac = (num - i0 * this.outRate) / this.outRate;
      let acc = 0;
      let weights = 0;
      for (let k = i0 - h + 1; k <= i0 + h; k++) {
        const d = i0 + frac - k;
        const w = this.cutoff * sinc(this.cutoff * d) * blackman(d / h);
        weights += w;
        if (k >= 0 && k < this.totalIn) {
          acc += w * this.buffer[k - this.bufferStart];
        }
      }
      out.push(weights !== 0 ? acc / weights : 0);
      this.nextOut = n + 1;
    }
    // Drop input no future output needs.
    const nextI0 = Math.floor((this.nextOut * this.inRate) / this.outRate);
    const keepFrom = Math.max(this.bufferStart, nextI0 - h + 1);
    if (keepFrom > this.bufferStart) {
      this.buffer = this.buffer.slice(Math.min(keepFrom - this.bufferStart, this.buffer.length));
      this.bufferStart = keepFrom;
    }
    return Float32Array.from(out);
  }
}
