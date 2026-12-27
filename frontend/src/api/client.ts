// Quran content API client (Implementation Phase 1, A3). Uses only A2 endpoints.
//
// Paths are relative ("/api/v1/..."); in development Vite proxies them to the
// backend (vite.config.ts). `fetch` is injectable so tests need no network.

import type { ErrorBody, ErrorCode, PassageId, PassageResponse, SurahListResponse } from "./contracts.ts";
import { ERROR_CODES } from "./contracts.ts";

export const API_V1 = "/api/v1";

export type FetchLike = (input: string, init?: { signal?: AbortSignal }) => Promise<Response>;

/** A failed API call. `errorCode` is set when the server sent a contract ErrorBody. */
export class ApiError extends Error {
  readonly status: number | null;
  readonly errorCode: ErrorCode | null;

  constructor(message: string, status: number | null, errorCode: ErrorCode | null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = errorCode;
  }
}

export function surahsUrl(): string {
  return `${API_V1}/surahs`;
}

/** The passage ID is used verbatim in the path (`S:A-S:A`); ":" and "-" are valid path characters. */
export function passageUrl(passageId: PassageId): string {
  return `${API_V1}/passages/${passageId}`;
}

function isErrorBody(value: unknown): value is ErrorBody {
  if (typeof value !== "object" || value === null) return false;
  const body = value as Record<string, unknown>;
  return (
    typeof body.message === "string" &&
    typeof body.error_code === "string" &&
    (ERROR_CODES as readonly string[]).includes(body.error_code)
  );
}

async function getJson(fetchImpl: FetchLike, url: string, signal?: AbortSignal): Promise<unknown> {
  let response: Response;
  try {
    response = await fetchImpl(url, { signal });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    throw new ApiError("The server could not be reached.", null, null);
  }
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    if (isErrorBody(payload)) {
      throw new ApiError(payload.message, response.status, payload.error_code);
    }
    throw new ApiError(`Request failed (HTTP ${response.status}).`, response.status, null);
  }
  if (payload === null) {
    throw new ApiError("The server returned an unreadable response.", response.status, null);
  }
  return payload;
}

function isSurahList(value: unknown): value is SurahListResponse {
  const v = value as SurahListResponse | null;
  return !!v && Array.isArray(v.surahs) && typeof v.source === "object" && v.source !== null;
}

function isPassage(value: unknown): value is PassageResponse {
  const v = value as PassageResponse | null;
  return (
    !!v &&
    typeof v.passage_id === "string" &&
    Array.isArray(v.ayahs) &&
    Array.isArray(v.words) &&
    typeof v.total_words === "number"
  );
}

export async function fetchSurahs(
  fetchImpl: FetchLike,
  signal?: AbortSignal,
): Promise<SurahListResponse> {
  const payload = await getJson(fetchImpl, surahsUrl(), signal);
  if (!isSurahList(payload)) {
    throw new ApiError("The Surah list response has an unexpected shape.", 200, null);
  }
  return payload;
}

export async function fetchPassage(
  fetchImpl: FetchLike,
  passageId: PassageId,
  signal?: AbortSignal,
): Promise<PassageResponse> {
  const payload = await getJson(fetchImpl, passageUrl(passageId), signal);
  if (!isPassage(payload)) {
    throw new ApiError("The passage response has an unexpected shape.", 200, null);
  }
  return payload;
}
