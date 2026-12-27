import assert from "node:assert/strict";
import { test } from "node:test";

import { errorBody, FakeRecitationServer, SESSION_ID } from "../test-support/fakeRecitationServer.ts";
import { AUDIO_CONTENT_TYPE } from "./contracts.ts";
import {
  chunkHeaders,
  createSession,
  endSession,
  pauseSession,
  resumeSession,
  sessionUrl,
  submitChunk,
  type HttpFetch,
  type OutgoingChunk,
} from "./recitationClient.ts";

function chunk(index: number, samples = 4): OutgoingChunk {
  const body = new ArrayBuffer(samples * 2);
  new DataView(body).setInt16(0, 0x0102, false);
  return { index, streamStartMs: index * 500, captureStartTs: 1234.56789, body };
}

function answer(status: number, body: unknown): HttpFetch {
  return async () => new Response(JSON.stringify(body), { status });
}

test("URLs are relative to this app's own /api/v1", () => {
  assert.equal(sessionUrl(SESSION_ID, "audio"), `/api/v1/recitation/sessions/${SESSION_ID}/audio`);
  assert.equal(sessionUrl("a/b"), "/api/v1/recitation/sessions/a%2Fb");
});

test("chunk headers: L16 content type, sequence = chunk index, integer stream ms", () => {
  const headers = chunkHeaders({ index: 7, streamStartMs: 3500.1875, captureStartTs: 99.5, body: new ArrayBuffer(2) });
  assert.deepEqual(headers, {
    "Content-Type": AUDIO_CONTENT_TYPE,
    "X-Sequence-Number": "7",
    "X-Stream-Start-Ms": "3500",
    "X-Capture-Start-Ts": "99.500",
  });
});

test("createSession posts the passage and accepts only a 201 session", async () => {
  const server = new FakeRecitationServer();
  const outcome = await createSession(server.fetch, "1:1-1:7");
  assert.equal(outcome.kind, "ok");
  assert.equal(server.requests[0].method, "POST");
  assert.equal(server.requests[0].url, "/api/v1/recitation/sessions");
  assert.deepEqual(JSON.parse(server.requests[0].body as string), { passage_id: "1:1-1:7" });
});

test("createSession reports a 503 as a contract error", async () => {
  const outcome = await createSession(answer(503, errorBody("PROVIDER_UNAVAILABLE")), "1:1-1:7");
  assert.equal(outcome.kind, "error");
  if (outcome.kind === "error") assert.equal(outcome.error.error_code, "PROVIDER_UNAVAILABLE");
});

test("submitChunk sends the raw L16 body with the chunk headers", async () => {
  const server = new FakeRecitationServer();
  const sent = chunk(0);
  const outcome = await submitChunk(server.fetch, SESSION_ID, sent);
  assert.equal(outcome.kind, "ok");
  const request = server.requests[0];
  assert.equal(request.url, `/api/v1/recitation/sessions/${SESSION_ID}/audio`);
  assert.equal(request.body, sent.body);
  assert.equal(request.headers["Content-Type"], AUDIO_CONTENT_TYPE);
  assert.equal(new DataView(request.body as ArrayBuffer).getInt16(0, false), 0x0102);
});

test("a 200 counts only when it is the update for exactly this chunk", async () => {
  const server = new FakeRecitationServer();
  const good = server.update(3, 1500);
  assert.equal((await submitChunk(answer(200, good), SESSION_ID, chunk(3))).kind, "ok");
  assert.equal((await submitChunk(answer(200, good), SESSION_ID, chunk(4))).kind, "bad-response");
  assert.equal(
    (await submitChunk(answer(200, { ...good, session_id: "other" }), SESSION_ID, chunk(3))).kind,
    "bad-response",
  );
  assert.equal(
    (await submitChunk(answer(200, { ...good, status: "PROCESSING_ERROR" }), SESSION_ID, chunk(3))).kind,
    "bad-response",
  );
  assert.equal(
    (await submitChunk(answer(200, { ...good, error_code: "RECOGNITION_FAILED" }), SESSION_ID, chunk(3))).kind,
    "bad-response",
  );
});

test("error bodies, unreadable answers and network failures are told apart", async () => {
  const rejected = await submitChunk(
    answer(422, errorBody("EMPTY_AUDIO", "empty", {
      sequence_number: 0,
      status: "INVALID_AUDIO",
      last_valid_position: null,
      last_valid_word_id: null,
    })),
    SESSION_ID,
    chunk(0),
  );
  assert.equal(rejected.kind, "error");
  if (rejected.kind === "error") assert.equal(rejected.error.recitation?.sequence_number, 0);

  // A10: a gateway/proxy error page (no contract ErrorBody) means the backend gave
  // no answer, so it is a connection problem and is retried like one.
  for (const status of [500, 502, 503, 504]) {
    const proxy: HttpFetch = async () => new Response("<html>Bad Gateway</html>", { status });
    assert.deepEqual(await submitChunk(proxy, SESSION_ID, chunk(0)), { kind: "network" }, String(status));
  }
  // Any other answer the client cannot trust is still "bad-response", never success.
  const odd: HttpFetch = async () => new Response("<html>teapot</html>", { status: 418 });
  assert.deepEqual(await submitChunk(odd, SESSION_ID, chunk(0)), { kind: "bad-response", status: 418 });

  const down: HttpFetch = async () => {
    throw new TypeError("Failed to fetch");
  };
  assert.deepEqual(await submitChunk(down, SESSION_ID, chunk(0)), { kind: "network" });
  assert.deepEqual(await createSession(down, "1:1-1:7"), { kind: "network" });
});

test("pause, resume and end use their own endpoints", async () => {
  const server = new FakeRecitationServer();
  assert.equal((await pauseSession(server.fetch, SESSION_ID)).kind, "ok");
  assert.equal((await resumeSession(server.fetch, SESSION_ID)).kind, "ok");
  assert.equal((await endSession(server.fetch, SESSION_ID)).kind, "ok");
  assert.deepEqual(server.kinds(), ["pause", "resume", "end"]);
  assert.ok(server.requests.every((r) => r.method === "POST"));
});

test("endSession accepts only an ENDED body with audio discarded", async () => {
  const bad = { session_id: SESSION_ID, state: "ENDED", audio_state_discarded: false };
  assert.equal((await endSession(answer(200, bad), SESSION_ID)).kind, "bad-response");
});

test("D-037: route and method errors are trusted server errors, not connection problems", async () => {
  const notFound = await submitChunk(answer(404, errorBody("ROUTE_NOT_FOUND")), SESSION_ID, chunk(0));
  assert.equal(notFound.kind, "error");
  if (notFound.kind === "error") assert.equal(notFound.error.error_code, "ROUTE_NOT_FOUND");
  const notAllowed = await createSession(answer(405, errorBody("METHOD_NOT_ALLOWED")), "1:1-1:7");
  assert.equal(notAllowed.kind, "error");
  if (notAllowed.kind === "error") assert.equal(notAllowed.error.error_code, "METHOD_NOT_ALLOWED");
});
