// Recitation session API client (Implementation Phase 1, A6): API-02/03/04/05/11/12.
//
// Every call resolves to an explicit outcome instead of throwing, so the caller
// can tell "the server answered" apart from "no answer arrived". Only an HTTP 200
// whose body matches the chunk just sent counts as a confirmed chunk. Audio goes
// only to this app's own backend (relative /api/v1 paths); it is never logged
// or stored here.

import type {
  EndSessionResponse,
  ErrorBody,
  PassageId,
  SessionResponse,
  TajweedReport,
  TrackingUpdate,
} from "./contracts.ts";
import {
  AUDIO_CONTENT_TYPE,
  ERROR_CODES,
  PROCESSED_CHUNK_STATUSES,
  SESSION_STATES,
  TAJWEED_OUTCOMES,
} from "./contracts.ts";
import { API_V1 } from "./client.ts";

/** `fetch` with method, headers and body; injectable so tests need no network. */
export type HttpFetch = (
  input: string,
  init?: { method?: string; headers?: Record<string, string>; body?: ArrayBuffer | string; signal?: AbortSignal },
) => Promise<Response>;

export type ApiOutcome<T> =
  /** The server answered with the expected success body. */
  | { kind: "ok"; status: number; body: T }
  /** The server answered with a contract ErrorBody. */
  | { kind: "error"; status: number; error: ErrorBody }
  /** The server answered, but not in a shape this client can trust. */
  | { kind: "bad-response"; status: number }
  /**
   * No answer from the backend arrived (network failure, server down, or a
   * gateway/proxy error page instead of a backend answer). Nothing is known.
   */
  | { kind: "network" };

/** The chunk fields API-03 needs (A5 `CapturedChunk` satisfies this). */
export interface OutgoingChunk {
  readonly index: number;
  readonly streamStartMs: number;
  readonly captureStartTs: number;
  readonly body: ArrayBuffer;
}

export const SEQUENCE_HEADER = "X-Sequence-Number";
export const STREAM_START_HEADER = "X-Stream-Start-Ms";
export const CAPTURE_START_HEADER = "X-Capture-Start-Ts";

export function sessionsUrl(): string {
  return `${API_V1}/recitation/sessions`;
}

export function sessionUrl(sessionId: string, action?: "audio" | "end" | "pause" | "resume" | "tajweed"): string {
  const base = `${sessionsUrl()}/${encodeURIComponent(sessionId)}`;
  return action ? `${base}/${action}` : base;
}

/**
 * A10: HTTP statuses that, *without* a contract ErrorBody, can only come from
 * something in front of the backend (the dev proxy, a gateway) when the backend
 * is down or unreachable. The backend itself always answers these with an
 * ErrorBody (A1 catch-all handler), so treating the bare status as "no answer"
 * is safe: a retried chunk that did arrive is answered DUPLICATE_SEQUENCE (A6).
 */
export const GATEWAY_FAILURE_STATUSES: ReadonlySet<number> = new Set([500, 502, 503, 504]);

export function isErrorBody(value: unknown): value is ErrorBody {
  if (typeof value !== "object" || value === null) return false;
  const body = value as Record<string, unknown>;
  return (
    typeof body.message === "string" &&
    typeof body.error_code === "string" &&
    (ERROR_CODES as readonly string[]).includes(body.error_code)
  );
}

function isSessionResponse(value: unknown): value is SessionResponse {
  const v = value as SessionResponse | null;
  return (
    !!v &&
    typeof v.session_id === "string" &&
    typeof v.passage_id === "string" &&
    (SESSION_STATES as readonly string[]).includes(v.state) &&
    typeof v.provider === "object" &&
    v.provider !== null
  );
}

function isEndSessionResponse(value: unknown): value is EndSessionResponse {
  const v = value as EndSessionResponse | null;
  return !!v && typeof v.session_id === "string" && v.state === "ENDED" && v.audio_state_discarded === true;
}

function isTrackingUpdateFor(value: unknown, sessionId: string, sequence: number): value is TrackingUpdate {
  const v = value as TrackingUpdate | null;
  return (
    !!v &&
    v.session_id === sessionId &&
    v.sequence_number === sequence &&
    (PROCESSED_CHUNK_STATUSES as readonly string[]).includes(v.status) &&
    v.error_code === null
  );
}

async function call<T>(
  fetchImpl: HttpFetch,
  url: string,
  init: Parameters<HttpFetch>[1],
  successStatus: number,
  accept: (value: unknown) => value is T,
): Promise<ApiOutcome<T>> {
  let response: Response;
  try {
    response = await fetchImpl(url, init);
  } catch {
    return { kind: "network" };
  }
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (response.status === successStatus && accept(payload)) {
    return { kind: "ok", status: response.status, body: payload };
  }
  if (response.status >= 400 && isErrorBody(payload)) {
    return { kind: "error", status: response.status, error: payload };
  }
  if (GATEWAY_FAILURE_STATUSES.has(response.status)) {
    return { kind: "network" };
  }
  return { kind: "bad-response", status: response.status };
}

const JSON_HEADERS = { "Content-Type": "application/json" };

export function createSession(fetchImpl: HttpFetch, passageId: PassageId, resumePosition?: number): Promise<ApiOutcome<SessionResponse>> {
  return call(
    fetchImpl,
    sessionsUrl(),
    { method: "POST", headers: JSON_HEADERS, body: JSON.stringify({ passage_id: passageId, resume_from_position: resumePosition }) },
    201,
    isSessionResponse,
  );
}

export function getSession(fetchImpl: HttpFetch, sessionId: string): Promise<ApiOutcome<SessionResponse>> {
  return call(fetchImpl, sessionUrl(sessionId), { method: "GET" }, 200, isSessionResponse);
}

export function pauseSession(fetchImpl: HttpFetch, sessionId: string): Promise<ApiOutcome<SessionResponse>> {
  return call(fetchImpl, sessionUrl(sessionId, "pause"), { method: "POST" }, 200, isSessionResponse);
}

export function resumeSession(fetchImpl: HttpFetch, sessionId: string): Promise<ApiOutcome<SessionResponse>> {
  return call(fetchImpl, sessionUrl(sessionId, "resume"), { method: "POST" }, 200, isSessionResponse);
}

export function endSession(fetchImpl: HttpFetch, sessionId: string): Promise<ApiOutcome<EndSessionResponse>> {
  return call(fetchImpl, sessionUrl(sessionId, "end"), { method: "POST" }, 200, isEndSessionResponse);
}

/** Headers for one chunk: sequence = chunk index, integer stream ms, client timestamp. */
export function chunkHeaders(chunk: OutgoingChunk): Record<string, string> {
  return {
    "Content-Type": AUDIO_CONTENT_TYPE,
    [SEQUENCE_HEADER]: String(chunk.index),
    [STREAM_START_HEADER]: String(Math.floor(chunk.streamStartMs)),
    [CAPTURE_START_HEADER]: Math.max(0, chunk.captureStartTs).toFixed(3),
  };
}

/** API-03. "ok" only when the 200 body is the tracking update for exactly this chunk. */
export function submitChunk(
  fetchImpl: HttpFetch,
  sessionId: string,
  chunk: OutgoingChunk,
): Promise<ApiOutcome<TrackingUpdate>> {
  return call(
    fetchImpl,
    sessionUrl(sessionId, "audio"),
    { method: "POST", headers: chunkHeaders(chunk), body: chunk.body },
    200,
    (value): value is TrackingUpdate => isTrackingUpdateFor(value, sessionId, chunk.index),
  );
}

function isTajweedReport(value: unknown): value is TajweedReport {
  const v = value as TajweedReport | null;
  return (
    !!v &&
    typeof v.session_id === "string" &&
    typeof v.available === "boolean" &&
    Array.isArray(v.results) &&
    v.results.every(
      (r) =>
        typeof r.word_id === "string" &&
        (TAJWEED_OUTCOMES as readonly string[]).includes(r.outcome) &&
        r.validated === false,
    ) &&
    Array.isArray(v.rules_assessed) &&
    typeof v.rules_not_assessed === "object" &&
    v.rules_not_assessed !== null
  );
}

/** API-19: the session's Tajweed prototype report (results are never "validated"). */
export function getTajweed(fetchImpl: HttpFetch, sessionId: string): Promise<ApiOutcome<TajweedReport>> {
  return call(fetchImpl, sessionUrl(sessionId, "tajweed"), { method: "GET" }, 200, isTajweedReport);
}
