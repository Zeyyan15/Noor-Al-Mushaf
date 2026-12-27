import assert from "node:assert/strict";
import { test } from "node:test";

import { FakeEnvironment, settle, sine, type FakeEnvironmentOptions } from "../test-support/fakeAudio.ts";
import type { CapturedChunk } from "./chunker.ts";
import { MicCapture, type MicState } from "./micCapture.ts";
import { MicError } from "./micErrors.ts";
import { decodeL16BigEndian, floatsToInt16, StreamingResampler } from "./pcm.ts";

function setup(options: FakeEnvironmentOptions = {}) {
  const env = new FakeEnvironment(options);
  const chunks: CapturedChunk[] = [];
  const states: MicState[] = [];
  const capture = new MicCapture(env, {
    onChunk: (c) => chunks.push(c),
    onStateChange: (s) => states.push(s),
  });
  return { env, chunks, states, capture };
}

async function recording(options: FakeEnvironmentOptions = {}) {
  const ctx = setup(options);
  await ctx.capture.start();
  assert.equal(ctx.capture.state, "recording");
  return ctx;
}

function allSamples(chunks: CapturedChunk[]): number[] {
  return chunks.flatMap((c) => Array.from(decodeL16BigEndian(c.body)));
}

/** What the whole input should become: one resampler pass, flushed. */
function reference(rate: number, mono: Float32Array): number[] {
  const r = new StreamingResampler(rate);
  return [...floatsToInt16(r.push(mono)), ...floatsToInt16(r.flush())];
}

// ---- permission only after an explicit start ----

test("creating a capture touches no browser API; only start() asks for the microphone", async () => {
  const { env, capture } = setup();
  assert.equal(env.supportChecks, 0);
  assert.equal(env.requests, 0);
  assert.equal(capture.state, "idle");
  await capture.start();
  assert.equal(env.requests, 1);
});

test("a successful start records at the device rate and reports it", async () => {
  const { env, capture, states } = await recording({ sampleRate: 44100 });
  assert.deepEqual(states, ["requesting", "recording"]);
  assert.equal(capture.stats.nativeSampleRate, 44100);
  assert.equal(env.graphsOpened, 1);
  assert.equal(capture.error, null);
});

test("double start opens one stream", async () => {
  const { env, capture } = setup();
  const a = capture.start();
  const b = capture.start();
  assert.equal(a, b);
  await a;
  await capture.start();
  assert.equal(env.requests, 1);
  assert.equal(env.graphsOpened, 1);
});

// ---- errors ----

test("permission denied is reported and leaves nothing open; retry works", async () => {
  const { env, capture, states } = setup({ requestError: new MicError("PERMISSION_DENIED") });
  await capture.start();
  assert.equal(capture.state, "error");
  assert.equal(capture.error?.code, "PERMISSION_DENIED");
  assert.deepEqual(states, ["requesting", "error"]);
  assert.equal(env.graphsOpened, 0);

  const retry = setup();
  await retry.capture.start();
  assert.equal(retry.capture.state, "recording");
});

test("no microphone is reported", async () => {
  const { capture } = setup({ requestError: new MicError("NO_MICROPHONE") });
  await capture.start();
  assert.equal(capture.error?.code, "NO_MICROPHONE");
});

test("unsupported browsers fail before any permission request", async () => {
  const { env, capture } = setup({ unsupported: new MicError("UNSUPPORTED") });
  await capture.start();
  assert.equal(capture.error?.code, "UNSUPPORTED");
  assert.equal(env.requests, 0);
});

test("a failure to build the audio graph releases the stream", async () => {
  const { env, capture } = setup({ graphError: new MicError("PROCESSING_FAILED") });
  await capture.start();
  assert.equal(capture.error?.code, "PROCESSING_FAILED");
  assert.equal(env.streams[0].stopped, 1);
});

test("an unusable device sample rate is reported as unsupported", async () => {
  const { env, capture } = setup({ sampleRate: 0 });
  await capture.start();
  assert.equal(capture.error?.code, "UNSUPPORTED");
  assert.equal(env.streams[0].stopped, 1);
  assert.equal(env.graphs[0].closed, 1);
});

test("retrying after an error starts a fresh recording", async () => {
  const env = new FakeEnvironment();
  const chunks: CapturedChunk[] = [];
  const capture = new MicCapture(env, { onChunk: (c) => chunks.push(c) });
  await capture.start();
  env.feed([sine(440, 48000, 30000)]);
  env.streams[0].end();
  assert.equal(capture.state, "error");
  await capture.start();
  assert.equal(capture.state, "recording");
  assert.equal(env.requests, 2);
  chunks.length = 0;
  env.feed([sine(440, 48000, 24000)]);
  capture.stop();
  assert.equal(chunks[0].index, 0);
  assert.equal(chunks[0].streamStartSample, 0);
});

// ---- conversion and chunking end to end ----

for (const rate of [48000, 44100, 16000, 22050]) {
  test(`stereo ${rate} Hz input becomes 16 kHz mono chunks with every sample kept`, async () => {
    const { env, capture, chunks } = await recording({ sampleRate: rate });
    const left = sine(300, rate, Math.round(rate * 1.3), 0.6);
    const right = sine(300, rate, left.length, 0.2);
    env.feed([left, right], 128);
    capture.stop();

    const mono = new Float32Array(left.length);
    for (let i = 0; i < mono.length; i++) {
      mono[i] = (left[i] + right[i]) / 2;
    }
    const expected = reference(rate, mono);
    assert.equal(expected.length, Math.ceil((left.length * 16000) / rate));
    assert.deepEqual(allSamples(chunks), expected);
    assert.ok(chunks.slice(0, -1).every((c) => c.sampleCount === 8000 && c.end === "full"));
    const last = chunks[chunks.length - 1];
    assert.ok(last.sampleCount > 0 && last.sampleCount <= 8000);
    assert.equal(capture.stats.samples, expected.length);
  });
}

test("1.3 s of audio gives two full chunks and a partial 0.3 s chunk on stop", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 48000 });
  env.feed([sine(440, 48000, 62400)]);
  assert.equal(chunks.length, 2); // the partial chunk waits for more audio
  capture.stop();
  assert.deepEqual(
    chunks.map((c) => [c.index, c.sampleCount, c.end]),
    [
      [0, 8000, "full"],
      [1, 8000, "full"],
      [2, 4800, "stop"],
    ],
  );
  assert.deepEqual(
    chunks.map((c) => c.streamStartMs),
    [0, 500, 1000],
  );
});

test("frame block size does not change the chunks", async () => {
  const input = sine(250, 44100, 50000, 0.7);
  const results: number[][] = [];
  for (const block of [128, 441, 4096, 50000]) {
    const { env, capture, chunks } = await recording({ sampleRate: 44100 });
    env.feed([input], block);
    capture.stop();
    results.push(allSamples(chunks));
  }
  for (const r of results.slice(1)) {
    assert.deepEqual(r, results[0]);
  }
});

test("loud input is clamped and counted, not wrapped", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  env.feed([Float32Array.from([1.5, -2, 0.5, 1])]);
  capture.stop();
  assert.deepEqual(allSamples(chunks), [32767, -32768, 16384, 32767]);
  assert.equal(capture.stats.clampedSamples, 2);
});

test("capture timestamps come from the client clock at the first frame", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  env.clock = 5000;
  env.feed([new Float32Array(16000)], 160); // first frame: 160 samples = 10 ms
  capture.stop();
  assert.equal(chunks[0].captureStartTs, 4990);
  assert.equal(chunks[1].captureStartTs, 5490);
});

// ---- empty and invalid input ----

test("stopping without audio emits no chunk; empty frames are ignored", async () => {
  const { env, capture, chunks } = await recording();
  env.sink?.frames([new Float32Array(0)]);
  capture.stop();
  assert.equal(chunks.length, 0);
  assert.equal(capture.state, "idle");
});

for (const [name, frames] of [
  ["mismatched channel lengths", [new Float32Array(4), new Float32Array(3)]],
  ["no channels", []],
  ["a NaN sample", [Float32Array.from([0.1, Number.NaN])]],
] as const) {
  test(`invalid audio (${name}) stops capture with INVALID_AUDIO`, async () => {
    const { env, capture, chunks } = await recording({ sampleRate: 16000 });
    env.feed([new Float32Array(3000).fill(0.25)]);
    env.sink?.frames(frames as unknown as Float32Array[]);
    assert.equal(capture.state, "error");
    assert.equal(capture.error?.code, "INVALID_AUDIO");
    // The valid audio before the bad frame is still delivered.
    assert.equal(allSamples(chunks).length, 3000);
    assert.equal(env.streams[0].stopped, 1);
    assert.equal(env.graphs[0].closed, 1);
  });
}

test("an audio processing failure stops capture with PROCESSING_FAILED", async () => {
  const { env, capture } = await recording();
  env.sink?.failed(new Error("worklet crashed"));
  assert.equal(capture.error?.code, "PROCESSING_FAILED");
  assert.equal(env.streams[0].stopped, 1);
  assert.equal(env.graphs[0].closed, 1);
});

// ---- device disconnection ----

test("a disconnected microphone flushes captured audio, reports the error and releases", async () => {
  const { env, capture, chunks, states } = await recording({ sampleRate: 16000 });
  env.feed([new Float32Array(10000).fill(0.1)]);
  env.streams[0].end();
  assert.equal(capture.state, "error");
  assert.equal(capture.error?.code, "DEVICE_DISCONNECTED");
  assert.deepEqual(
    chunks.map((c) => [c.sampleCount, c.end]),
    [
      [8000, "full"],
      [2000, "disconnect"],
    ],
  );
  assert.equal(states[states.length - 1], "error");
  assert.equal(env.graphs[0].closed, 1);
  env.feed([new Float32Array(8000)]);
  assert.equal(chunks.length, 2, "frames after the error are ignored");
});

// ---- pause and resume (pause releases the microphone completely) ----

test("pause emits the partial chunk and releases the microphone, graph and buffers", async () => {
  const { env, capture, chunks, states } = await recording({ sampleRate: 16000 });
  env.feed([new Float32Array(10000).fill(0.2)], 1000);
  capture.pause();
  assert.equal(capture.state, "paused");
  assert.deepEqual(
    chunks.map((c) => [c.index, c.sampleCount, c.end]),
    [
      [0, 8000, "full"],
      [1, 2000, "pause"],
    ],
  );
  assert.equal(env.streams[0].stopped, 1, "tracks stopped: the recording indicator turns off");
  assert.equal(env.graphs[0].closed, 1, "AudioContext and processing node closed");
  assert.equal(env.openStreams, 0);
  assert.equal(env.openGraphs, 0);
  assert.equal(capture.holdsMicrophone, false);
  assert.equal(capture.error, null);
  assert.deepEqual(states, ["requesting", "recording", "paused"]);
});

test("a pause at a chunk boundary emits no empty chunk", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  env.feed([new Float32Array(8000)]);
  capture.pause();
  assert.deepEqual(
    chunks.map((c) => c.sampleCount),
    [8000],
  );
});

test("nothing is captured while paused, even if the old graph delivers late frames", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  env.feed([new Float32Array(3000).fill(0.2)]);
  const oldSink = env.sink;
  capture.pause();
  const before = { chunks: chunks.length, samples: capture.stats.samples };
  oldSink?.frames([new Float32Array(16000).fill(0.9)]);
  assert.equal(chunks.length, before.chunks);
  assert.equal(capture.stats.samples, before.samples);
  assert.equal(env.requests, 1, "no microphone access while paused");
});

test("resume reopens the microphone with a fresh graph and continues the same session", async () => {
  const { env, capture, chunks, states } = await recording({ sampleRate: 16000 });
  env.clock = 2000;
  env.feed([new Float32Array(10000).fill(0.2)], 1000);
  capture.pause();

  env.clock = 9000;
  const resumed = capture.resume();
  assert.equal(capture.state, "resuming");
  await resumed;
  assert.equal(capture.state, "recording");
  assert.equal(env.requests, 2, "the microphone is requested again");
  assert.equal(env.graphsOpened, 2, "a fresh graph is built");
  assert.equal(env.openStreams, 1);
  assert.equal(env.openGraphs, 1);

  env.feed([new Float32Array(9000).fill(-0.2)], 1000);
  capture.stop();
  assert.deepEqual(
    chunks.map((c) => [c.index, c.streamStartSample, c.sampleCount, c.end]),
    [
      [0, 0, 8000, "full"],
      [1, 8000, 2000, "pause"],
      [2, 10000, 8000, "full"],
      [3, 18000, 1000, "stop"],
    ],
  );
  assert.equal(chunks[2].captureStartTs, 9000 - 1000 / 16, "new segment anchored on the new graph");
  assert.equal(chunks[2].streamStartMs, 625);
  assert.deepEqual(states, ["requesting", "recording", "paused", "resuming", "recording", "idle"]);
  assert.equal(env.openStreams, 0);
  assert.equal(env.openGraphs, 0);
});

test("several pause/resume cycles keep every sample in order", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  const expected: number[] = [];
  for (let cycle = 0; cycle < 3; cycle++) {
    const part = new Float32Array(5000).fill((cycle + 1) / 10);
    env.feed([part], 700);
    expected.push(...floatsToInt16(part));
    capture.pause();
    await capture.resume();
  }
  capture.stop();
  assert.deepEqual(allSamples(chunks), expected);
  assert.deepEqual(
    chunks.map((c) => c.index),
    chunks.map((_, i) => i),
  );
  assert.equal(env.requests, 4);
  assert.ok(env.streams.every((s) => s.stopped === 1));
  assert.ok(env.graphs.every((g) => g.closed === 1));
});

test("a resumed device may run at a different rate", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 48000 });
  env.feed([new Float32Array(48000).fill(0.1)]);
  capture.pause();
  env.set({ sampleRate: 44100 });
  await capture.resume();
  assert.equal(capture.stats.nativeSampleRate, 44100);
  env.feed([new Float32Array(44100).fill(0.1)]);
  capture.stop();
  assert.equal(capture.stats.samples, 32000);
  assert.deepEqual(
    chunks.map((c) => c.sampleCount),
    [8000, 8000, 8000, 8000],
  );
});

for (const code of ["PERMISSION_DENIED", "NO_MICROPHONE", "MICROPHONE_UNAVAILABLE"] as const) {
  test(`${code} on resume keeps the session paused with the error, and retrying continues it`, async () => {
    const { env, capture, chunks, states } = await recording({ sampleRate: 16000 });
    env.feed([new Float32Array(9000).fill(0.3)]);
    capture.pause();
    env.set({ requestError: new MicError(code) });
    await capture.resume();
    assert.equal(capture.state, "paused");
    assert.equal(capture.error?.code, code);
    assert.equal(env.openStreams, 0);
    assert.equal(env.openGraphs, 0);
    assert.deepEqual(states.slice(-2), ["resuming", "paused"]);

    env.set({ requestError: undefined });
    await capture.resume();
    assert.equal(capture.state, "recording");
    assert.equal(capture.error, null);
    env.feed([new Float32Array(8000).fill(0.3)]);
    capture.stop();
    assert.deepEqual(
      chunks.map((c) => [c.index, c.streamStartSample]),
      [
        [0, 0],
        [1, 8000],
        [2, 9000],
      ],
    );
  });
}

test("an audio graph failure on resume releases the new stream and stays paused", async () => {
  const { env, capture } = await recording();
  capture.pause();
  env.set({ graphError: new MicError("PROCESSING_FAILED") });
  await capture.resume();
  assert.equal(capture.state, "paused");
  assert.equal(capture.error?.code, "PROCESSING_FAILED");
  assert.equal(env.streams[1].stopped, 1);
  assert.equal(env.openStreams, 0);
});

test("stopping after a failed resume ends the session cleanly", async () => {
  const { env, capture, states } = await recording();
  capture.pause();
  env.set({ requestError: new MicError("PERMISSION_DENIED") });
  await capture.resume();
  capture.stop();
  assert.equal(capture.state, "idle");
  assert.equal(capture.error, null);
  assert.equal(states[states.length - 1], "idle");
  assert.equal(env.openStreams, 0);
});

test("stop while the resume permission prompt is open closes the stream when it arrives", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  env.feed([new Float32Array(100)]);
  capture.pause();
  env.set({ holdRequest: true });
  const resuming = capture.resume();
  await settle();
  capture.stop();
  assert.equal(capture.state, "idle");
  env.releaseRequest();
  await resuming;
  assert.equal(env.streams[1].stopped, 1);
  assert.equal(env.graphsOpened, 1, "no graph is built for the abandoned resume");
  assert.equal(chunks.length, 1);
});

test("the device ending while the graph is built on resume leaves the session paused", async () => {
  const { env, capture } = await recording();
  capture.pause();
  env.set({ holdGraph: true });
  const resuming = capture.resume();
  await settle();
  env.streams[1].end();
  assert.equal(capture.state, "paused");
  assert.equal(capture.error?.code, "DEVICE_DISCONNECTED");
  assert.equal(env.streams[1].stopped, 1);
  env.releaseGraph();
  await resuming;
  assert.equal(env.openGraphs, 0, "the late graph is closed at once");
  assert.equal(capture.state, "paused");
});

test("resume and start calls during a resume share one request", async () => {
  const { env, capture } = await recording();
  capture.pause();
  const a = capture.resume();
  const b = capture.resume();
  const c = capture.start();
  assert.equal(a, b);
  assert.equal(a, c);
  await a;
  assert.equal(env.requests, 2);
});

test("pause and resume in the wrong state do nothing", async () => {
  const { env, capture, states } = setup();
  capture.pause();
  await capture.resume();
  assert.deepEqual(states, []);
  await capture.start();
  await capture.resume();
  assert.equal(capture.state, "recording");
  assert.equal(env.requests, 1);
});

test("repeated pause, stop and dispose are safe and release each resource once", async () => {
  const { env, capture } = await recording();
  capture.pause();
  capture.pause();
  capture.stop();
  capture.stop();
  capture.dispose();
  capture.dispose();
  assert.equal(capture.state, "idle");
  assert.equal(env.streams[0].stopped, 1);
  assert.equal(env.graphs[0].closed, 1);
});

test("unmounting while paused leaves nothing open and delivers nothing more", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  env.feed([new Float32Array(500)]);
  capture.pause();
  const delivered = chunks.length;
  capture.dispose();
  assert.equal(capture.state, "idle");
  assert.equal(env.openStreams, 0);
  assert.equal(env.openGraphs, 0);
  assert.equal(chunks.length, delivered);
});

// ---- stop, restart and cleanup ----

test("stop releases the tracks and graph and is idempotent", async () => {
  const { env, capture, states } = await recording();
  capture.stop();
  capture.stop();
  assert.equal(env.streams[0].stopped, 1);
  assert.equal(env.graphs[0].closed, 1);
  assert.deepEqual(states, ["requesting", "recording", "idle"]);
});

test("frames from a stopped graph are ignored", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  const oldSink = env.sink;
  capture.stop();
  oldSink?.frames([new Float32Array(9000)]);
  assert.equal(chunks.length, 0);
  assert.equal(capture.stats.samples, 0);
});

test("repeated start/stop cycles open and release one stream each time", async () => {
  const { env, capture } = setup();
  for (let i = 0; i < 4; i++) {
    await capture.start();
    capture.stop();
  }
  assert.equal(env.requests, 4);
  assert.ok(env.streams.every((s) => s.stopped === 1));
  assert.ok(env.graphs.every((g) => g.closed === 1));
});

test("a restart after stop ignores frames from the earlier graph", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  const oldSink = env.sink;
  capture.stop();
  await capture.start();
  oldSink?.frames([new Float32Array(8000).fill(0.5)]);
  assert.equal(chunks.length, 0);
  env.feed([new Float32Array(8000).fill(0.5)]);
  assert.equal(chunks.length, 1);
  capture.stop();
});

test("stop while the permission prompt is open closes the stream as soon as it arrives", async () => {
  const { env, capture, states } = setup({ holdRequest: true });
  const started = capture.start();
  await settle();
  assert.equal(capture.state, "requesting");
  capture.stop();
  assert.equal(capture.state, "idle");
  env.releaseRequest();
  await started;
  assert.equal(env.streams[0].stopped, 1);
  assert.equal(env.graphsOpened, 0);
  assert.equal(capture.state, "idle");
  assert.deepEqual(states, ["requesting", "idle"]);
});

test("dispose (unmount) releases the microphone and detaches the handlers", async () => {
  const { env, capture, chunks } = await recording({ sampleRate: 16000 });
  env.feed([new Float32Array(100)]);
  capture.dispose();
  assert.equal(env.streams[0].stopped, 1);
  assert.equal(env.graphs[0].closed, 1);
  const delivered = chunks.length;
  await capture.start();
  env.feed([new Float32Array(9000)]);
  assert.equal(chunks.length, delivered, "no chunks reach a detached handler");
  capture.stop();
});
