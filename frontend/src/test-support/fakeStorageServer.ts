// In-memory fake of the A11 storage endpoints (API-06/07/09/13–18) for frontend tests.
// It follows the server rules that matter to the browser: bearer token in the
// Authorization header, uniform 401 for unknown or deleted tokens, 409 when saving
// is paused, and saves only positions the "server" confirmed.

import type { HttpFetch } from "../api/recitationClient.ts";

export interface RecordedRequest {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: string | null;
}

interface Client {
  progressEnabled: boolean;
  prefs: { text_size: string; contrast: string } | null;
  progress: Map<string, { passage_id: string; last_valid_position: number; last_valid_word_id: string; saved_at: string }>;
}

export const FAKE_TOKEN = "A".repeat(42) + "B";

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });
const error = (status: number, code: string, message = code) => json(status, { error_code: code, message });

export class FakeStorageServer {
  readonly requests: RecordedRequest[] = [];
  readonly clients = new Map<string, Client>();
  /** "Confirmed" positions per session: sessionId → [passageId, position, wordId]. */
  readonly confirmed = new Map<string, [string, number, string]>();
  /** When set, every request answers this (e.g. 503 STORAGE_UNAVAILABLE). */
  failWith: Response | null = null;
  /** When true, requests throw like a dropped connection. */
  offline = false;
  private issued = 0;

  readonly fetch: HttpFetch = async (input, init) => {
    const headers = (init?.headers ?? {}) as Record<string, string>;
    const body = typeof init?.body === "string" ? init.body : null;
    const method = init?.method ?? "GET";
    this.requests.push({ url: input, method, headers, body });
    if (this.offline) throw new TypeError("Failed to fetch");
    if (this.failWith) return this.failWith.clone();
    const path = input.replace(/^\/api\/v1/, "");
    if (path === "/anonymous-clients" && method === "POST") {
      this.issued += 1;
      const token = (String(this.issued).padStart(2, "0") + "x".repeat(43)).slice(0, 43);
      this.clients.set(token, { progressEnabled: true, prefs: null, progress: new Map() });
      return json(201, { token, progress_enabled: true, retention_days: 90 });
    }
    const auth = headers.Authorization ?? "";
    const token = auth.startsWith("Bearer ") ? auth.slice(7) : "";
    const client = this.clients.get(token);
    if (!client) return error(401, "ANONYMOUS_TOKEN_INVALID");
    if (path === "/anonymous-clients/me") {
      if (method === "DELETE") {
        this.clients.delete(token);
        return json(200, { deleted: true });
      }
      if (method === "PATCH") client.progressEnabled = (JSON.parse(body ?? "{}") as { progress_enabled: boolean }).progress_enabled;
      return json(200, {
        progress_enabled: client.progressEnabled,
        retention_days: 90,
        last_activity_at: "2026-12-25T10:00:00Z",
      });
    }
    if (path === "/preferences") {
      if (method === "PUT") {
        const value = JSON.parse(body ?? "{}") as { text_size: string; contrast: string };
        client.prefs = { text_size: value.text_size, contrast: value.contrast };
      }
      const prefs = client.prefs ?? { text_size: "medium", contrast: "standard" };
      return json(200, { ...prefs, stored: client.prefs !== null });
    }
    if (path === "/reading-progress") {
      if (method === "DELETE") {
        const count = client.progress.size;
        client.progress.clear();
        return json(200, { deleted_count: count });
      }
      return json(200, { progress_enabled: client.progressEnabled, items: [...client.progress.values()] });
    }
    const save = /^\/recitation\/sessions\/([^/]+)\/progress$/.exec(path);
    if (save && method === "POST") {
      if (!client.progressEnabled) return error(409, "PROGRESS_DISABLED");
      const request = JSON.parse(body ?? "{}") as { passage_id: string; last_valid_position: number };
      const known = this.confirmed.get(decodeURIComponent(save[1]));
      if (!known) return error(404, "SESSION_NOT_FOUND");
      if (known[0] !== request.passage_id || known[1] !== request.last_valid_position) return error(422, "POSITION_NOT_VALIDATED");
      const item = {
        passage_id: known[0],
        last_valid_position: known[1],
        last_valid_word_id: known[2],
        saved_at: "2026-12-25T10:05:00Z",
      };
      client.progress.set(known[0], item);
      return json(200, item);
    }
    return error(404, "ROUTE_NOT_FOUND");
  };
}

/** A Map-backed stand-in for window.localStorage. */
export class MemoryStore {
  readonly data = new Map<string, string>();
  getItem(key: string): string | null {
    return this.data.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.data.set(key, value);
  }
  removeItem(key: string): void {
    this.data.delete(key);
  }
}
