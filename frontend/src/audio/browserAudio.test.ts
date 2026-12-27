import assert from "node:assert/strict";
import { test } from "node:test";

import { createBrowserAudioEnvironment, MIC_CONSTRAINTS, WORKLET_SOURCE, type BrowserGlobals } from "./browserAudio.ts";
import type { FrameSink } from "./micCapture.ts";
import { MicError } from "./micErrors.ts";

// ---- fake browser objects (only what browserAudio.ts uses) ----

class FakeTrack {
  stopped = 0;
  listeners: Array<() => void> = [];
  constructor(readonly kind: "audio" | "video" = "audio") {}
  stop() {
    this.stopped++;
  }
  addEventListener(type: string, listener: () => void) {
    if (type === "ended") {
      this.listeners.push(listener);
    }
  }
  end() {
    this.listeners.forEach((l) => l());
  }
}

class FakeMediaStream {
  constructor(readonly tracks: FakeTrack[]) {}
  getTracks() {
    return this.tracks;
  }
  getAudioTracks() {
    return this.tracks.filter((t) => t.kind === "audio");
  }
}

interface Connection {
  from: string;
  to: string;
}

class FakeNode {
  disconnected = 0;
  constructor(
    readonly name: string,
    private readonly log: Connection[],
  ) {}
  connect(target: FakeNode) {
    this.log.push({ from: this.name, to: target.name });
    return target;
  }
  disconnect() {
    this.disconnected++;
  }
}

class FakeContext {
  static last: FakeContext | null = null;
  static withWorklet = true;
  static withScriptProcessor = true;
  static failConstruct = false;
  connections: Connection[] = [];
  state: "suspended" | "running" | "closed" = "suspended";
  sampleRate = 44100;
  destination = new FakeNode("destination", this.connections);
  closed = 0;
  resumed = 0;
  suspendedCalls = 0;
  addedModules: string[] = [];
  gain: { value: number } | null = null;
  scriptProcessor: (FakeNode & { onaudioprocess: ((e: unknown) => void) | null }) | null = null;
  source = Object.assign(new FakeNode("source", this.connections), { channelCount: 2 });
  audioWorklet: { addModule(url: string): Promise<void> } | undefined;

  constructor() {
    if (FakeContext.failConstruct) {
      throw new Error("no audio hardware");
    }
    FakeContext.last = this;
    this.audioWorklet = FakeContext.withWorklet
      ? { addModule: async (url: string) => void this.addedModules.push(url) }
      : undefined;
    if (!FakeContext.withScriptProcessor) {
      (this as { createScriptProcessor?: unknown }).createScriptProcessor = undefined;
    }
  }
  createMediaStreamSource() {
    return this.source;
  }
  createGain() {
    const node = Object.assign(new FakeNode("gain", this.connections), { gain: { value: 1 } });
    this.gain = node.gain;
    return node;
  }
  createScriptProcessor(_frames: number, _inputs: number, _outputs: number) {
    this.scriptProcessor = Object.assign(new FakeNode("scriptProcessor", this.connections), {
      onaudioprocess: null as ((e: unknown) => void) | null,
    });
    return this.scriptProcessor;
  }
  async resume() {
    this.resumed++;
    this.state = "running";
  }
  async suspend() {
    this.suspendedCalls++;
    this.state = "suspended";
  }
  async close() {
    this.closed++;
    this.state = "closed";
  }
}

class FakeWorkletNode extends FakeNode {
  static last: FakeWorkletNode | null = null;
  port: { onmessage: ((e: { data: Float32Array[] }) => void) | null } = { onmessage: null };
  onprocessorerror: (() => void) | null = null;
  constructor(
    readonly context: FakeContext,
    readonly processor: string,
  ) {
    super("worklet", context.connections);
    FakeWorkletNode.last = this;
  }
}

function makeGlobals(
  overrides: {
    getUserMedia?: (constraints: MediaStreamConstraints) => Promise<FakeMediaStream>;
    worklet?: boolean;
    scriptProcessor?: boolean;
    secure?: boolean;
    noAudioContext?: boolean;
  } = {},
) {
  FakeContext.last = null;
  FakeContext.withWorklet = overrides.worklet ?? true;
  FakeContext.withScriptProcessor = overrides.scriptProcessor ?? true;
  FakeContext.failConstruct = false;
  const calls: MediaStreamConstraints[] = [];
  const urls = { created: [] as string[], revoked: [] as string[] };
  const track = new FakeTrack();
  const stream = new FakeMediaStream([track]);
  const getUserMedia =
    overrides.getUserMedia ??
    (async (constraints: MediaStreamConstraints) => {
      calls.push(constraints);
      return stream;
    });
  const globals = {
    navigator: { mediaDevices: { getUserMedia } },
    AudioContext: overrides.noAudioContext ? undefined : FakeContext,
    AudioWorkletNode: FakeWorkletNode,
    Blob: class {
      constructor(readonly parts: string[]) {}
    },
    URL: {
      createObjectURL: () => {
        const url = `blob:test/${urls.created.length}`;
        urls.created.push(url);
        return url;
      },
      revokeObjectURL: (url: string) => void urls.revoked.push(url),
    },
    isSecureContext: overrides.secure ?? true,
    performance: { now: () => 123.5 },
  } as unknown as BrowserGlobals;
  return { globals, calls, urls, track, stream };
}

function collectingSink() {
  const frames: Float32Array[][] = [];
  const failures: unknown[] = [];
  const sink: FrameSink = { frames: (f) => frames.push(f), failed: (e) => failures.push(e) };
  return { sink, frames, failures };
}

async function expectMicError(promise: Promise<unknown>, code: string) {
  await assert.rejects(promise, (error: unknown) => error instanceof MicError && error.code === code);
}

// ---- support detection and permission ----

test("creating the environment never asks for the microphone", () => {
  let asked = 0;
  createBrowserAudioEnvironment(
    makeGlobals({
      getUserMedia: async () => {
        asked++;
        return new FakeMediaStream([new FakeTrack()]);
      },
    }).globals,
  );
  assert.equal(asked, 0);
});

test("missing getUserMedia, Web Audio or a secure context is unsupported", () => {
  const noMedia = { ...makeGlobals().globals, navigator: {} } as BrowserGlobals;
  assert.throws(
    () => createBrowserAudioEnvironment(noMedia).assertSupported(),
    (e: unknown) => e instanceof MicError && e.code === "UNSUPPORTED",
  );
  assert.throws(
    () => createBrowserAudioEnvironment(makeGlobals({ noAudioContext: true }).globals).assertSupported(),
    (e: unknown) => e instanceof MicError && e.code === "UNSUPPORTED",
  );
  assert.throws(
    () => createBrowserAudioEnvironment(makeGlobals({ secure: false }).globals).assertSupported(),
    (e: unknown) => e instanceof MicError && e.code === "UNSUPPORTED",
  );
  createBrowserAudioEnvironment(makeGlobals().globals).assertSupported();
});

test("the microphone is requested with raw-voice constraints and no video", async () => {
  const { globals, calls } = makeGlobals();
  await createBrowserAudioEnvironment(globals).requestMicrophone();
  assert.deepEqual(calls, [MIC_CONSTRAINTS]);
  assert.equal(MIC_CONSTRAINTS.video, false);
});

for (const [name, code] of [
  ["NotAllowedError", "PERMISSION_DENIED"],
  ["SecurityError", "PERMISSION_DENIED"],
  ["NotFoundError", "NO_MICROPHONE"],
  ["OverconstrainedError", "NO_MICROPHONE"],
  ["NotReadableError", "MICROPHONE_UNAVAILABLE"],
  ["AbortError", "MICROPHONE_UNAVAILABLE"],
  ["NotSupportedError", "UNSUPPORTED"],
] as const) {
  test(`getUserMedia ${name} becomes ${code}`, async () => {
    const { globals } = makeGlobals({
      getUserMedia: async () => {
        throw Object.assign(new Error(name), { name });
      },
    });
    await expectMicError(createBrowserAudioEnvironment(globals).requestMicrophone(), code);
  });
}

test("a stream without audio tracks is treated as no microphone and released", async () => {
  const video = new FakeTrack("video");
  const { globals } = makeGlobals({ getUserMedia: async () => new FakeMediaStream([video]) });
  await expectMicError(createBrowserAudioEnvironment(globals).requestMicrophone(), "NO_MICROPHONE");
  assert.equal(video.stopped, 1);
});

test("stopping the stream stops its tracks; a track ending is reported once", async () => {
  const { globals, track } = makeGlobals();
  const stream = await createBrowserAudioEnvironment(globals).requestMicrophone();
  let ended = 0;
  stream.onEnded(() => ended++);
  track.end();
  track.end();
  assert.equal(ended, 1);
  stream.stop();
  assert.equal(track.stopped, 1);
});

// ---- audio graph ----

test("the worklet graph taps the microphone without playing it back", async () => {
  const { globals, urls } = makeGlobals();
  const env = createBrowserAudioEnvironment(globals);
  const stream = await env.requestMicrophone();
  const { sink, frames } = collectingSink();
  const graph = await env.openGraph(stream, sink);
  const ctx = FakeContext.last!;

  assert.equal(graph.sampleRate, 44100);
  assert.deepEqual(ctx.addedModules, ["blob:test/0"]);
  assert.deepEqual(urls.revoked, ["blob:test/0"], "the module URL is revoked");
  assert.equal(FakeWorkletNode.last?.processor, "noor-mic-tap");
  assert.deepEqual(ctx.connections, [
    { from: "gain", to: "destination" },
    { from: "source", to: "worklet" },
    { from: "worklet", to: "gain" },
  ]);
  assert.equal(ctx.gain?.value, 0, "output gain is zero: no echo");
  assert.ok(!ctx.connections.some((c) => c.from === "source" && c.to === "destination"));
  assert.equal(ctx.resumed, 1, "a suspended context is resumed");

  const batch = [new Float32Array(512).fill(0.1)];
  FakeWorkletNode.last!.port.onmessage!({ data: batch });
  assert.deepEqual(frames, [batch]);

  graph.close();
  graph.close(); // repeated close is safe
  assert.equal(ctx.closed, 1);
  assert.ok(ctx.connections.length > 0 && FakeWorkletNode.last!.disconnected >= 1);
  assert.equal(FakeWorkletNode.last!.port.onmessage, null);
  assert.ok(FakeWorkletNode.last!.disconnected >= 1);
  assert.ok(ctx.source.disconnected >= 1);
});

test("a worklet processor error is reported as a processing failure", async () => {
  const { globals } = makeGlobals();
  const env = createBrowserAudioEnvironment(globals);
  const { sink, failures } = collectingSink();
  await env.openGraph(await env.requestMicrophone(), sink);
  FakeWorkletNode.last!.onprocessorerror!();
  assert.equal(failures.length, 1);
  assert.equal((failures[0] as MicError).code, "PROCESSING_FAILED");
});

test("without AudioWorklet the ScriptProcessor fallback forwards copied frames", async () => {
  const { globals } = makeGlobals({ worklet: false });
  const env = createBrowserAudioEnvironment(globals);
  const { sink, frames } = collectingSink();
  const graph = await env.openGraph(await env.requestMicrophone(), sink);
  const ctx = FakeContext.last!;
  const left = new Float32Array(4096).fill(0.25);
  const right = new Float32Array(4096).fill(-0.25);
  ctx.scriptProcessor!.onaudioprocess!({
    inputBuffer: { numberOfChannels: 2, getChannelData: (c: number) => (c === 0 ? left : right) },
  });
  assert.equal(frames.length, 1);
  assert.deepEqual(frames[0], [left, right]);
  assert.notEqual(frames[0][0], left, "the browser's buffer is copied, not kept");
  assert.equal(ctx.gain?.value, 0);
  graph.close();
  assert.equal(ctx.scriptProcessor!.onaudioprocess, null);
});

test("no processing node at all is unsupported, and the context is closed", async () => {
  const { globals } = makeGlobals({ worklet: false, scriptProcessor: false });
  const env = createBrowserAudioEnvironment(globals);
  const stream = await env.requestMicrophone();
  await expectMicError(env.openGraph(stream, collectingSink().sink), "UNSUPPORTED");
  assert.equal(FakeContext.last!.closed, 1);
});

test("an AudioContext that cannot be created is a processing failure", async () => {
  const { globals } = makeGlobals();
  const env = createBrowserAudioEnvironment(globals);
  const stream = await env.requestMicrophone();
  FakeContext.failConstruct = true;
  await expectMicError(env.openGraph(stream, collectingSink().sink), "PROCESSING_FAILED");
  FakeContext.failConstruct = false;
});

test("the clock is performance.now", () => {
  assert.equal(createBrowserAudioEnvironment(makeGlobals().globals).now(), 123.5);
});

// ---- the worklet processor itself ----

test("the worklet batches render quanta into 512-frame messages without losing samples", () => {
  const posted: Float32Array[][] = [];
  let Registered: (new () => { process(inputs: Float32Array[][]): boolean }) | null = null;
  class FakeProcessor {
    port = { postMessage: (data: Float32Array[]) => posted.push(data) };
  }
  new Function("AudioWorkletProcessor", "registerProcessor", WORKLET_SOURCE)(
    FakeProcessor,
    (name: string, ctor: typeof Registered) => {
      assert.equal(name, "noor-mic-tap");
      Registered = ctor;
    },
  );
  assert.ok(Registered);
  const processor = new (Registered as unknown as new () => { process(inputs: Float32Array[][]): boolean })();
  let value = 0;
  for (let q = 0; q < 10; q++) {
    const left = new Float32Array(128);
    const right = new Float32Array(128);
    for (let i = 0; i < 128; i++) {
      left[i] = value;
      right[i] = -value;
      value++;
    }
    assert.equal(processor.process([[left, right]]), true);
  }
  assert.equal(processor.process([]), true, "no input keeps the processor alive");
  assert.equal(posted.length, 2); // 1280 frames → two full batches, 256 pending
  const leftOut = posted.flatMap((batch) => Array.from(batch[0]));
  assert.deepEqual(
    leftOut,
    Array.from({ length: 1024 }, (_, i) => i),
  );
  assert.deepEqual(
    Array.from(posted[1][1].slice(0, 3)),
    [-512, -513, -514],
  );
});
