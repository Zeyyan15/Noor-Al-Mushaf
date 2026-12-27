// Test double for the A6 session API. Follows the backend's rules (sequence
// numbers, pause, end) closely enough to test the client, and lets tests inject
// network failures, lost responses, hangs and error bodies. No network is used.

import type { ErrorBody, ErrorCode, SessionResponse, TrackingUpdate } from "../api/contracts.ts";
import type { HttpFetch } from "../api/recitationClient.ts";

export interface RecordedRequest {
  method: string;
  url: string;
  kind: "create" | "audio" | "pause" | "resume" | "end" | "get" | "tajweed";
  headers: Record<string, string>;
  body: ArrayBuffer | string | undefined;
}

/** What a scripted override returns: a response, a network failure, or "default". */
export type Scripted =
  | { status: number; body: unknown }
  | "network"
  /** Process the request normally, then lose the response (network failure). */
  | "lose-response"
  /** Never answer. */
  | "hang"
  | undefined;

export const SESSION_ID = "11111111-2222-4333-8444-555555555555";

export function errorBody(code: ErrorCode, message: string = code, recitation: ErrorBody["recitation"] = null): ErrorBody {
  const body: ErrorBody = { error_code: code, message };
  if (recitation) body.recitation = recitation;
  return body;
}

export class FakeRecitationServer {
  requests: RecordedRequest[] = [];
  expected = 0;
  paused = false;
  ended = false;
  /** Override per request; return undefined for the default behaviour. */
  script: (request: RecordedRequest, index: number) => Scripted = () => undefined;
  /** A7: fields to put in the 200 answer for a chunk (e.g. a status and position). */
  tracking: (sequence: number) => Partial<TrackingUpdate> = () => ({});

  session(): SessionResponse {
    return {
      session_id: SESSION_ID,
      passage_id: "1:1-1:7",
      state: this.ended ? "ENDED" : this.expected > 0 ? "ACTIVE" : "CREATED",
      provider: {
        provider_id: "fake",
        kind: "SCRIPTED",
        version: "0",
        disclosure_label: "TEST MODE: scripted input, not speech recognition",
      },
      audio_format: {
        content_type: "audio/L16;rate=16000;channels=1",
        sample_rate_hz: 16000,
        channels: 1,
        bits_per_sample: 16,
        byte_order: "big-endian",
      },
      latest_status: this.paused ? "PAUSED" : "WAITING",
      last_valid_position: null,
      last_valid_word_id: null,
      last_sequence_number: this.expected > 0 ? this.expected - 1 : null,
    };
  }

  update(sequence: number, streamStartMs: number): TrackingUpdate {
    return {
      session_id: SESSION_ID,
      sequence_number: sequence,
      status: "WAITING",
      position: null,
      word_id: null,
      last_valid_position: null,
      last_valid_word_id: null,
      score: null,
      score_calibrated: false,
      uncertainty_reason: null,
      error_code: null,
      events: [],
      provider_id: "fake",
      provider_kind: "SCRIPTED",
      stream_start_ms: streamStartMs,
      capture_start_ts: null,
      timings: { inference_ms: 1, alignment_ms: 1, server_total_ms: 2 },
    };
  }

  of(kind: RecordedRequest["kind"]): RecordedRequest[] {
    return this.requests.filter((r) => r.kind === kind);
  }

  kinds(): string[] {
    return this.requests.map((r) => (r.kind === "audio" ? `audio#${r.headers["X-Sequence-Number"]}` : r.kind));
  }

  private handle(request: RecordedRequest): { status: number; body: unknown } {
    if (request.kind === "create") return { status: 201, body: this.session() };
    if (request.kind === "tajweed") {
      // API-19 answers for ended sessions too; the scripted provider gives no analysis.
      return {
        status: 200,
        body: {
          session_id: SESSION_ID,
          available: false,
          reason: "Tajweed analysis needs real speech recognition (TEST MODE).",
          results: [],
          rules_assessed: [],
          rules_not_assessed: { QALQALAH: "measured only; no validated decision rule" },
        },
      };
    }
    if (request.kind === "end") {
      this.ended = true;
      return {
        status: 200,
        body: {
          session_id: SESSION_ID,
          state: "ENDED",
          last_valid_position: null,
          last_valid_word_id: null,
          audio_state_discarded: true,
        },
      };
    }
    if (this.ended) return { status: 409, body: errorBody("SESSION_NOT_ACTIVE") };
    if (request.kind === "pause") {
      this.paused = true;
      return { status: 200, body: this.session() };
    }
    if (request.kind === "resume") {
      this.paused = false;
      return { status: 200, body: this.session() };
    }
    if (request.kind === "get") return { status: 200, body: this.session() };
    if (this.paused) return { status: 409, body: errorBody("SESSION_PAUSED") };
    const sequence = Number(request.headers["X-Sequence-Number"]);
    if (sequence < this.expected) {
      return { status: 409, body: { ...errorBody("DUPLICATE_SEQUENCE"), details: { expected_sequence_number: this.expected } } };
    }
    if (sequence > this.expected) {
      return { status: 409, body: { ...errorBody("SEQUENCE_GAP"), details: { expected_sequence_number: this.expected } } };
    }
    this.expected++;
    const body = { ...this.update(sequence, Number(request.headers["X-Stream-Start-Ms"])), ...this.tracking(sequence) };
    return { status: 200, body };
  }

  /** Consume the next sequence number as the backend does for a failed chunk. */
  consume(): number {
    return this.expected++;
  }

  readonly fetch: HttpFetch = async (url, init) => {
    const method = init?.method ?? "GET";
    const action = url.match(/\/(audio|pause|resume|end|tajweed)$/)?.[1] as RecordedRequest["kind"] | undefined;
    const kind: RecordedRequest["kind"] = action ?? (method === "POST" ? "create" : "get");
    const request: RecordedRequest = { method, url, kind, headers: { ...(init?.headers ?? {}) }, body: init?.body };
    const index = this.requests.length;
    this.requests.push(request);
    const scripted = this.script(request, index);
    if (scripted === "network") throw new TypeError("Failed to fetch");
    if (scripted === "hang") return new Promise<Response>(() => {});
    if (scripted === "lose-response") {
      this.handle(request);
      throw new TypeError("Failed to fetch");
    }
    const answer = scripted ?? this.handle(request);
    return new Response(JSON.stringify(answer.body), {
      status: answer.status,
      headers: { "Content-Type": "application/json" },
    });
  };
}
