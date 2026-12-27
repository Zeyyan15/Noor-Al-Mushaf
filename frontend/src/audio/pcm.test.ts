import assert from "node:assert/strict";
import { test } from "node:test";

import { rms, seeded, sine } from "../test-support/fakeAudio.ts";
import {
  CHUNK_SAMPLES,
  decodeL16BigEndian,
  downmixToMono,
  encodeL16BigEndian,
  floatsToInt16,
  floatToInt16,
  InvalidAudioError,
  StreamingResampler,
  TARGET_SAMPLE_RATE,
  WIRE_CONTENT_TYPE,
} from "./pcm.ts";

// ---- format constants ----

test("the wire format is the A1 L16 media type at 16 kHz mono, 0.5 s chunks", () => {
  assert.equal(WIRE_CONTENT_TYPE, "audio/L16;rate=16000;channels=1");
  assert.equal(TARGET_SAMPLE_RATE, 16000);
  assert.equal(CHUNK_SAMPLES, 8000);
  assert.equal(CHUNK_SAMPLES / TARGET_SAMPLE_RATE, 0.5);
});

// ---- signed 16-bit conversion ----

test("float samples map to signed 16-bit with full range", () => {
  assert.equal(floatToInt16(0), 0);
  assert.equal(floatToInt16(-0), 0);
  assert.ok(Object.is(floatToInt16(-0), 0), "no negative zero");
  assert.equal(floatToInt16(1), 32767);
  assert.equal(floatToInt16(-1), -32768);
  assert.equal(floatToInt16(0.5), 16384);
  assert.equal(floatToInt16(-0.5), -16384);
  assert.equal(floatToInt16(1 / 32767), 1);
});

test("out-of-range samples are clamped, never wrapped", () => {
  assert.equal(floatToInt16(1.0001), 32767);
  assert.equal(floatToInt16(7), 32767);
  assert.equal(floatToInt16(-1.5), -32768);
  assert.equal(floatToInt16(Infinity), 32767);
  assert.equal(floatToInt16(-Infinity), -32768);
});

test("NaN cannot become PCM", () => {
  assert.throws(() => floatToInt16(Number.NaN), InvalidAudioError);
});

test("an array conversion matches the sample conversion", () => {
  const input = Float32Array.from([0, 0.25, -0.25, 1, -1, 2]);
  assert.deepEqual(Array.from(floatsToInt16(input)), [0, 8192, -8192, 32767, -32768, 32767]);
});

// ---- big-endian L16 ----

test("L16 bytes are big-endian (most significant byte first)", () => {
  const bytes = new Uint8Array(encodeL16BigEndian(Int16Array.from([0x0102, -2, 32767, -32768, 0])));
  assert.deepEqual(Array.from(bytes), [0x01, 0x02, 0xff, 0xfe, 0x7f, 0xff, 0x80, 0x00, 0x00, 0x00]);
});

test("L16 encoding round-trips and needs an even byte count", () => {
  const samples = Int16Array.from([1, -1, 1000, -1000, 32767, -32768]);
  const body = encodeL16BigEndian(samples);
  assert.equal(body.byteLength, samples.length * 2);
  assert.deepEqual(Array.from(decodeL16BigEndian(body)), Array.from(samples));
  assert.throws(() => decodeL16BigEndian(new ArrayBuffer(3)), InvalidAudioError);
});

test("an empty sample array encodes to zero bytes", () => {
  assert.equal(encodeL16BigEndian(new Int16Array(0)).byteLength, 0);
});

// ---- mono ----

test("stereo is averaged to mono; mono passes through", () => {
  const left = Float32Array.from([1, 0.5, -1, 0]);
  const right = Float32Array.from([0, 0.5, 1, -0.5]);
  assert.deepEqual(Array.from(downmixToMono([left, right])), [0.5, 0.5, 0, -0.25]);
  assert.deepEqual(Array.from(downmixToMono([left])), Array.from(left));
});

test("invalid frames are rejected", () => {
  assert.throws(() => downmixToMono([]), InvalidAudioError);
  assert.throws(() => downmixToMono([new Float32Array(4), new Float32Array(3)]), InvalidAudioError);
  assert.throws(() => downmixToMono([[0.1, 0.2] as unknown as Float32Array]), InvalidAudioError);
  assert.throws(() => downmixToMono([Float32Array.from([0, Number.NaN])]), InvalidAudioError);
  assert.throws(() => downmixToMono([Float32Array.from([Infinity])]), InvalidAudioError);
});

test("an empty frame gives an empty mono frame", () => {
  assert.equal(downmixToMono([new Float32Array(0), new Float32Array(0)]).length, 0);
});

// ---- resampling ----

function resampleAll(rate: number, input: Float32Array, blocks?: number[]): Float32Array {
  const r = new StreamingResampler(rate);
  const parts: Float32Array[] = [];
  if (blocks) {
    let offset = 0;
    for (const size of blocks) {
      parts.push(r.push(input.subarray(offset, offset + size)));
      offset += size;
    }
    parts.push(r.push(input.subarray(offset)));
  } else {
    parts.push(r.push(input));
  }
  parts.push(r.flush());
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

test("16 kHz input passes through unchanged", () => {
  const input = sine(440, 16000, 3000);
  assert.deepEqual(Array.from(resampleAll(16000, input)), Array.from(input));
});

for (const rate of [8000, 11025, 22050, 24000, 32000, 44100, 48000, 96000]) {
  test(`${rate} Hz input gives ceil(N × 16000 / ${rate}) samples at 16 kHz`, () => {
    for (const n of [rate, Math.floor(rate * 1.37), 1, 7]) {
      const out = resampleAll(rate, new Float32Array(n));
      assert.equal(out.length, Math.ceil((n * 16000) / rate), `n=${n}`);
    }
  });
}

test("one second at 48 kHz and at 44.1 kHz is exactly 16,000 samples", () => {
  assert.equal(resampleAll(48000, new Float32Array(48000)).length, 16000);
  assert.equal(resampleAll(44100, new Float32Array(44100)).length, 16000);
});

for (const rate of [48000, 44100, 22050, 8000]) {
  test(`a 440 Hz tone at ${rate} Hz matches the ideal 16 kHz tone`, () => {
    const out = resampleAll(rate, sine(440, rate, rate));
    const ideal = sine(440, 16000, out.length);
    const edge = 200; // skip start/end, where zero padding applies
    const error = new Float32Array(out.length);
    for (let i = 0; i < out.length; i++) {
      error[i] = out[i] - ideal[i];
    }
    assert.ok(rms(error, edge, out.length - edge) < 0.005, `rms error ${rms(error, edge, out.length - edge)}`);
  });
}

test("DC passes with gain 1", () => {
  const out = resampleAll(44100, new Float32Array(44100).fill(0.5));
  for (let i = 200; i < out.length - 200; i++) {
    assert.ok(Math.abs(out[i] - 0.5) < 1e-6, `sample ${i}: ${out[i]}`);
  }
});

test("tones above 8 kHz are filtered out before downsampling (no aliasing)", () => {
  for (const freq of [9500, 12000, 20000]) {
    const out = resampleAll(48000, sine(freq, 48000, 48000, 0.5));
    const level = rms(out, 200, out.length - 200);
    assert.ok(level < 0.005, `${freq} Hz leaked at rms ${level}`);
  }
});

test("splitting the input into any blocks gives identical output (no lost or repeated samples)", () => {
  const random = seeded(7);
  for (const rate of [44100, 48000, 22050, 8000]) {
    const input = sine(523, rate, rate + 333, 0.8);
    const whole = resampleAll(rate, input);
    const blocks: number[] = [];
    let total = 0;
    while (total < input.length - 600) {
      const size = 1 + Math.floor(random() * 500);
      blocks.push(size);
      total += size;
    }
    const split = resampleAll(rate, input, blocks);
    assert.equal(split.length, whole.length);
    for (let i = 0; i < whole.length; i++) {
      assert.ok(Math.abs(split[i] - whole[i]) < 1e-6, `${rate} Hz sample ${i}`);
    }
  }
});

test("flush starts a fresh segment", () => {
  const r = new StreamingResampler(48000);
  r.push(new Float32Array(4800).fill(0.3));
  r.flush();
  assert.equal(r.inputSamples, 0);
  assert.equal(r.outputSamples, 0);
  const out = [...r.push(new Float32Array(480).fill(0.3)), ...r.flush()];
  assert.equal(out.length, 160);
});

test("unsupported sample rates are rejected", () => {
  for (const rate of [0, -48000, 44100.5, 500, Number.NaN]) {
    assert.throws(() => new StreamingResampler(rate), InvalidAudioError, String(rate));
  }
});
