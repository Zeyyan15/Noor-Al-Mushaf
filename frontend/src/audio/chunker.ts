// Chunk assembly for microphone capture (Implementation Phase 1, A5).
//
// Collects 16 kHz signed 16-bit mono samples and cuts them into chunks of
// CHUNK_SAMPLES (about 0.5 s), encoded as big-endian L16 for API-03.
// Samples are never dropped or repeated: concatenating every chunk's samples
// gives back exactly the samples pushed. A shorter chunk is emitted only when
// a segment ends (pause, stop, disconnection); an empty chunk is never emitted.

import { CHUNK_SAMPLES, encodeL16BigEndian, TARGET_SAMPLE_RATE } from "./pcm.ts";

export type ChunkEnd = "full" | "pause" | "stop" | "disconnect" | "error";

/** One captured chunk, ready for API-03 (A6). Its audio exists only in memory. */
export interface CapturedChunk {
  /** 0, 1, 2, … in capture order for this recording. A6 maps it to sequence_number. */
  readonly index: number;
  /** Offset of the first sample in the recording's captured audio (paused time excluded). */
  readonly streamStartSample: number;
  /** The same offset in milliseconds: `stream_start_ms` (AudioChunk, A1). */
  readonly streamStartMs: number;
  readonly sampleCount: number;
  readonly durationMs: number;
  /** Client monotonic time (performance.now) of the first sample: `t_c0` (D-026). */
  readonly captureStartTs: number;
  /** L16 big-endian bytes, sampleCount * 2 long. */
  readonly body: ArrayBuffer;
  readonly end: ChunkEnd;
}

export class ChunkAssembler {
  private pending = new Int16Array(CHUNK_SAMPLES);
  private pendingLength = 0;
  private nextIndex = 0;
  private emittedSamples = 0; // across the whole recording
  private segmentAnchorTs: number | null = null;
  private segmentSamples = 0; // samples pushed in the current segment

  constructor(private readonly chunkSamples: number = CHUNK_SAMPLES) {
    if (!Number.isInteger(chunkSamples) || chunkSamples < 1) {
      throw new RangeError("chunkSamples must be a positive integer");
    }
    this.pending = new Int16Array(chunkSamples);
  }

  get chunkCount(): number {
    return this.nextIndex;
  }

  get totalSamples(): number {
    return this.emittedSamples + this.pendingLength;
  }

  /** Start a segment; its first sample was captured at `anchorTs` (client clock). */
  beginSegment(anchorTs: number): void {
    if (this.pendingLength !== 0) {
      throw new Error("flush the previous segment before beginning a new one");
    }
    this.segmentAnchorTs = anchorTs;
    this.segmentSamples = 0;
  }

  get inSegment(): boolean {
    return this.segmentAnchorTs !== null;
  }

  push(samples: Int16Array): CapturedChunk[] {
    if (this.segmentAnchorTs === null) {
      throw new Error("beginSegment() must be called before push()");
    }
    const out: CapturedChunk[] = [];
    let offset = 0;
    while (offset < samples.length) {
      const take = Math.min(this.chunkSamples - this.pendingLength, samples.length - offset);
      this.pending.set(samples.subarray(offset, offset + take), this.pendingLength);
      this.pendingLength += take;
      offset += take;
      if (this.pendingLength === this.chunkSamples) {
        out.push(this.emit("full"));
      }
    }
    return out;
  }

  /** End the segment, emitting any partial chunk (never an empty one). */
  flush(end: Exclude<ChunkEnd, "full">): CapturedChunk | null {
    const chunk = this.pendingLength > 0 ? this.emit(end) : null;
    this.segmentAnchorTs = null;
    this.segmentSamples = 0;
    return chunk;
  }

  private emit(end: ChunkEnd): CapturedChunk {
    const count = this.pendingLength;
    const samples = this.pending.slice(0, count);
    const startInSegment = this.segmentSamples;
    const chunk: CapturedChunk = {
      index: this.nextIndex,
      streamStartSample: this.emittedSamples,
      streamStartMs: (this.emittedSamples * 1000) / TARGET_SAMPLE_RATE,
      sampleCount: count,
      durationMs: (count * 1000) / TARGET_SAMPLE_RATE,
      captureStartTs: (this.segmentAnchorTs ?? 0) + (startInSegment * 1000) / TARGET_SAMPLE_RATE,
      body: encodeL16BigEndian(samples),
      end,
    };
    this.nextIndex += 1;
    this.emittedSamples += count;
    this.segmentSamples += count;
    this.pending.fill(0, 0, count); // do not keep audio around
    this.pendingLength = 0;
    return chunk;
  }
}
