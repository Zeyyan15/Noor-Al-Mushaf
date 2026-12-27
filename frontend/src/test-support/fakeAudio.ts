// Test doubles for microphone capture (A5). No real microphone or Web Audio is
// used; the fake environment records every call so tests can check that the
// microphone is requested only on start() and that everything is released.

import type { AudioEnvironment, AudioGraph, FrameSink, MicStream } from "../audio/micCapture.ts";
import { MicError } from "../audio/micErrors.ts";

export interface FakeEnvironmentOptions {
  sampleRate?: number;
  /** Error thrown by assertSupported(). */
  unsupported?: MicError;
  /** Error rejected by requestMicrophone(). */
  requestError?: MicError;
  /** Error rejected by openGraph(). */
  graphError?: MicError;
  /** Hold requestMicrophone() until releaseRequest() is called (permission prompt open). */
  holdRequest?: boolean;
  /** Hold openGraph() until releaseGraph() is called. */
  holdGraph?: boolean;
}

export class FakeStream implements MicStream {
  stopped = 0;
  private endedCallbacks: Array<() => void> = [];
  stop(): void {
    this.stopped++;
  }
  onEnded(callback: () => void): void {
    this.endedCallbacks.push(callback);
  }
  /** Simulate the device being unplugged. */
  end(): void {
    for (const callback of this.endedCallbacks) {
      callback();
    }
  }
}

export class FakeGraph implements AudioGraph {
  closed = 0;
  constructor(readonly sampleRate: number) {}
  close(): void {
    this.closed++;
  }
}

export class FakeEnvironment implements AudioEnvironment {
  supportChecks = 0;
  requests = 0;
  graphsOpened = 0;
  clock = 1000;
  streams: FakeStream[] = [];
  graphs: FakeGraph[] = [];
  sink: FrameSink | null = null;
  private pendingRelease: (() => void) | null = null;
  private pendingGraph: (() => void) | null = null;

  constructor(readonly options: FakeEnvironmentOptions = {}) {}

  /** Change the behaviour of later calls (e.g. deny permission on resume). */
  set(options: Partial<FakeEnvironmentOptions>): void {
    Object.assign(this.options, options);
  }

  /** Number of microphone streams currently open (requested and not stopped). */
  get openStreams(): number {
    return this.streams.filter((s) => s.stopped === 0).length;
  }

  /** Number of graphs currently open. */
  get openGraphs(): number {
    return this.graphs.filter((g) => g.closed === 0).length;
  }

  assertSupported(): void {
    this.supportChecks++;
    if (this.options.unsupported) {
      throw this.options.unsupported;
    }
  }

  async requestMicrophone(): Promise<MicStream> {
    this.requests++;
    if (this.options.holdRequest) {
      await new Promise<void>((resolve) => {
        this.pendingRelease = resolve;
      });
    }
    if (this.options.requestError) {
      throw this.options.requestError;
    }
    const stream = new FakeStream();
    this.streams.push(stream);
    return stream;
  }

  /** Answer a held permission prompt. */
  releaseRequest(): void {
    this.pendingRelease?.();
    this.pendingRelease = null;
  }

  async openGraph(_stream: MicStream, sink: FrameSink): Promise<AudioGraph> {
    this.graphsOpened++;
    if (this.options.holdGraph) {
      await new Promise<void>((resolve) => {
        this.pendingGraph = resolve;
      });
    }
    if (this.options.graphError) {
      throw this.options.graphError;
    }
    this.sink = sink;
    const graph = new FakeGraph(this.options.sampleRate ?? 48000);
    this.graphs.push(graph);
    return graph;
  }

  /** Finish a held openGraph(). */
  releaseGraph(): void {
    this.pendingGraph?.();
    this.pendingGraph = null;
  }

  now(): number {
    return this.clock;
  }

  /** Deliver frames as the audio graph would, in blocks of `block` samples. */
  feed(channels: Float32Array[], block = 128): void {
    const length = channels[0]?.length ?? 0;
    for (let offset = 0; offset < length; offset += block) {
      this.sink?.frames(channels.map((c) => c.slice(offset, offset + block)));
    }
  }
}

/** Let pending promise callbacks run. */
export async function settle(): Promise<void> {
  for (let i = 0; i < 5; i++) {
    await Promise.resolve();
  }
}

export function sine(frequency: number, sampleRate: number, samples: number, amplitude = 0.5, phase = 0): Float32Array {
  const out = new Float32Array(samples);
  for (let i = 0; i < samples; i++) {
    out[i] = amplitude * Math.sin((2 * Math.PI * frequency * i) / sampleRate + phase);
  }
  return out;
}

/** Deterministic pseudo-random numbers (no Math.random in tests). */
export function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export function rms(values: ArrayLike<number>, from = 0, to = values.length): number {
  let sum = 0;
  for (let i = from; i < to; i++) {
    sum += values[i] * values[i];
  }
  return Math.sqrt(sum / Math.max(1, to - from));
}
