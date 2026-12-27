// A11 storage API client (D-038, D-039): opt-in, preferences, saved progress.
//
// The opt-in token is a bearer credential: it is sent only in the
// Authorization header, never in a URL, and is never logged here. Every call
// resolves to an explicit outcome instead of throwing.

import type { ErrorBody } from "./contracts.ts";
import { API_V1 } from "./client.ts";
import { isErrorBody, type ApiOutcome, type HttpFetch } from "./recitationClient.ts";

export type ServerTextSize = "small" | "medium" | "large" | "x-large";
export type ServerContrast = "standard" | "high";

export interface OptInResponse {
  token: string;
  progress_enabled: boolean;
  retention_days: number;
}
export interface ClientStateResponse {
  progress_enabled: boolean;
  retention_days: number;
  last_activity_at: string;
}
export interface PreferencesResponse {
  text_size: ServerTextSize;
  contrast: ServerContrast;
  stored: boolean;
}
/** One saved "where you stopped" position. Not a score or achievement. */
export interface ReadingProgressItem {
  passage_id: string;
  last_valid_position: number;
  last_valid_word_id: string;
  saved_at: string;
}
export interface ReadingProgressResponse {
  progress_enabled: boolean;
  items: ReadingProgressItem[];
}

const TOKEN_RE = /^[A-Za-z0-9_-]{43}$/;

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null;

function isOptIn(v: unknown): v is OptInResponse {
  return isObject(v) && typeof v.token === "string" && TOKEN_RE.test(v.token) && typeof v.progress_enabled === "boolean";
}
function isClientState(v: unknown): v is ClientStateResponse {
  return isObject(v) && typeof v.progress_enabled === "boolean" && typeof v.retention_days === "number";
}
function isPreferences(v: unknown): v is PreferencesResponse {
  return (
    isObject(v) &&
    ["small", "medium", "large", "x-large"].includes(v.text_size as string) &&
    ["standard", "high"].includes(v.contrast as string) &&
    typeof v.stored === "boolean"
  );
}
export function isProgressItem(v: unknown): v is ReadingProgressItem {
  return (
    isObject(v) &&
    typeof v.passage_id === "string" &&
    typeof v.last_valid_position === "number" &&
    v.last_valid_position >= 0 &&
    typeof v.last_valid_word_id === "string" &&
    typeof v.saved_at === "string"
  );
}
function isProgressList(v: unknown): v is ReadingProgressResponse {
  return isObject(v) && typeof v.progress_enabled === "boolean" && Array.isArray(v.items) && v.items.every(isProgressItem);
}
const isDeletedCount = (v: unknown): v is { deleted_count: number } => isObject(v) && typeof v.deleted_count === "number";
const isDeleted = (v: unknown): v is { deleted: true } => isObject(v) && v.deleted === true;

async function call<T>(
  fetchImpl: HttpFetch,
  path: string,
  method: string,
  token: string | null,
  body: unknown,
  successStatus: number,
  accept: (value: unknown) => value is T,
): Promise<ApiOutcome<T>> {
  const headers: Record<string, string> = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response: Response;
  try {
    response = await fetchImpl(`${API_V1}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    return { kind: "network" };
  }
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (response.status === successStatus && accept(payload)) return { kind: "ok", status: response.status, body: payload };
  if (response.status >= 400 && isErrorBody(payload)) return { kind: "error", status: response.status, error: payload as ErrorBody };
  if ([500, 502, 503, 504].includes(response.status)) return { kind: "network" }; // A10: no backend answer
  return { kind: "bad-response", status: response.status };
}

export const optIn = (f: HttpFetch) => call(f, "/anonymous-clients", "POST", null, undefined, 201, isOptIn);
export const getClientState = (f: HttpFetch, token: string) =>
  call(f, "/anonymous-clients/me", "GET", token, undefined, 200, isClientState);
export const setProgressEnabled = (f: HttpFetch, token: string, enabled: boolean) =>
  call(f, "/anonymous-clients/me", "PATCH", token, { progress_enabled: enabled }, 200, isClientState);
export const deleteClient = (f: HttpFetch, token: string) =>
  call(f, "/anonymous-clients/me", "DELETE", token, undefined, 200, isDeleted);
export const getPreferences = (f: HttpFetch, token: string) =>
  call(f, "/preferences", "GET", token, undefined, 200, isPreferences);
export const putPreferences = (f: HttpFetch, token: string, textSize: ServerTextSize, contrast: ServerContrast) =>
  call(f, "/preferences", "PUT", token, { text_size: textSize, contrast }, 200, isPreferences);
export const listProgress = (f: HttpFetch, token: string) =>
  call(f, "/reading-progress", "GET", token, undefined, 200, isProgressList);
export const deleteProgress = (f: HttpFetch, token: string) =>
  call(f, "/reading-progress", "DELETE", token, undefined, 200, isDeletedCount);
/** API-06: the server saves its own confirmed position for the session; the client only names it. */
export const saveProgress = (f: HttpFetch, token: string, sessionId: string, passageId: string, position: number) =>
  call(
    f,
    `/recitation/sessions/${encodeURIComponent(sessionId)}/progress`,
    "POST",
    token,
    { passage_id: passageId, last_valid_position: position },
    200,
    isProgressItem,
  );
