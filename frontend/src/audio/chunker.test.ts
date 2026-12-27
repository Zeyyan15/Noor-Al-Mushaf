import assert from "node:assert/strict";
import { test } from "node:test";

import { seeded } from "../test-support/fakeAudio.ts";
import { ChunkAssembler, type CapturedChunk } from "./chunker.ts";
import { decodeL16BigEndian } from "./pcm.ts";

function ramp(from: number, count: number): Int16Array {
  const out = new Int16Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = ((from + i) % 65536) - 32768;
  }
  return out;
}

function samplesOf(chunks: CapturedChunk[]): number[] {
  return chunks.flatMap((c) => Array.from(decodeL16BigEndian(c.body)));
}

test("full chunks hold exactly 8,000 samples (0.5 s at 16 kHz)", () => {
  const a = new ChunkAssembler();
  a.beginSegment(0);
  const chunks = a.push(ramp(0, 24000));
  assert.equal(chunks.length, 3);
  for (const [i, c] of chunks.entries()) {
    assert.equal(c.index, i);
    assert.equal(c.sampleCount, 8000);
    assert.equal(c.durationMs, 500);
    assert.equal(c.body.byteLength, 16000);
    assert.equal(c.streamStartSample, i * 8000);
    assert.equal(c.streamStartMs, i * 500);
    assert.equal(c.end, "full");
  }
});

test("a partial final chunk is emitted on flush; an empty one never is", () => {
  const a = new ChunkAssembler();
  a.beginSegment(0);
  assert.equal(a.push(ramp(0, 9000)).length, 1);
  const last = a.flush("stop");
  assert.ok(last);
  assert.equal(last.sampleCount, 1000);
  assert.equal(last.durationMs, 62.5);
  assert.equal(last.end, "stop");
  assert.equal(last.streamStartSample, 8000);
  a.beginSegment(0);
  assert.equal(a.flush("stop"), null);
});

test("chunks reproduce every pushed sample exactly, however the input is split", () => {
  const random = seeded(11);
  const a = new ChunkAssembler();
  a.beginSegment(0);
  const total = 41_237;
  const input = ramp(5, total);
  const chunks: CapturedChunk[] = [];
  let offset = 0;
  while (offset < total) {
    const size = Math.min(total - offset, 1 + Math.floor(random() * 3000));
    chunks.push(...a.push(input.subarray(offset, offset + size)));
    offset += size;
  }
  const last = a.flush("stop");
  if (last) {
    chunks.push(last);
  }
  assert.deepEqual(samplesOf(chunks), Array.from(input));
  assert.deepEqual(
    chunks.map((c) => c.index),
    chunks.map((_, i) => i),
  );
  for (let i = 1; i < chunks.length; i++) {
    assert.equal(chunks[i].streamStartSample, chunks[i - 1].streamStartSample + chunks[i - 1].sampleCount);
  }
  assert.equal(a.totalSamples, total);
});

test("chunk bodies are big-endian L16", () => {
  const a = new ChunkAssembler(2);
  a.beginSegment(0);
  const [chunk] = a.push(Int16Array.from([0x0102, -2]));
  assert.deepEqual(Array.from(new Uint8Array(chunk.body)), [0x01, 0x02, 0xff, 0xfe]);
});

test("capture timestamps follow the segment anchor; stream offsets exclude paused time", () => {
  const a = new ChunkAssembler();
  a.beginSegment(1000);
  const first = a.push(ramp(0, 12000));
  const pausePart = a.flush("pause");
  assert.equal(first[0].captureStartTs, 1000);
  assert.ok(pausePart);
  assert.equal(pausePart.captureStartTs, 1500);
  assert.equal(pausePart.end, "pause");

  a.beginSegment(9000); // resumed later
  const second = a.push(ramp(0, 8000));
  assert.equal(second[0].captureStartTs, 9000);
  assert.equal(second[0].streamStartSample, 12000);
  assert.equal(second[0].streamStartMs, 750);
  assert.equal(second[0].index, 2);
});

test("segments must be begun and flushed in order", () => {
  const a = new ChunkAssembler();
  assert.throws(() => a.push(ramp(0, 10)));
  a.beginSegment(0);
  a.push(ramp(0, 10));
  assert.throws(() => a.beginSegment(5));
  assert.throws(() => new ChunkAssembler(0), RangeError);
});
