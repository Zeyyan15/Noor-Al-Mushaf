// A10: frontend error handling and recovery. Each test names its failure ID
// from docs/A10_FAILURE_TESTS.md. The server and microphone are test doubles;
// no network, microphone or recogniser is used. Nothing here shows recognition:
// the fake server only answers what each test scripts.

import assert from "node:assert/strict";
import { test } from "node:test";

import type { HttpFetch } from "../api/recitationClient.ts";
import { MicError } from "../audio/micErrors.ts";
import { FakeEnvironment, settle, sine } from "../test-support/fakeAudio.ts";
import { errorBody, FakeRecitationServer, SESSION_ID } from "../test-support/fakeRecitationServer.ts";
import { trackingSummary } from "./liveHighlight.ts";
import {
  CONNECTION_LOST_MESSAGE,
  describeFailure,
  describeRejection,
  PROVIDER_GAVE_UP_MESSAGE,
  RecitationController,
  SESSION_NOT_ACTIVE_MESSAGE,
  SESSION_NOT_FOUND_MESSAGE,
  TOO_MANY_REJECTIONS_MESSAGE,
  type RecitationOptions,
  type RecitationSnapshot,
} from "./recitationController.ts";

const RATE = 48000;
const FATIHA = "1:1-1:7";

function setup(options: RecitationOptions = {}, fetchWrap?: (inner: HttpFetch) => HttpFetch) {
  const env = new FakeEnvironment({ sampleRate: RATE });
  const server = new FakeRecitationServer();
  const snapshots: RecitationSnapshot[] = [];
  const fetchImpl = fetchWrap ? fetchWrap(server.fetch) : server.fetch;
  const controller = new RecitationController(() => env, fetchImpl, (s) => snapshots.push(s), {
    retryDelaysMs: [0, 0],
    sleep: async () => {},
    ...options,
  });
  return { env, server, controller, snapshots };
}

/** `seconds` of tone at the device rate; 0.5 s per chunk. */
function speak(env: FakeEnvironment, seconds: number): void {
  env.feed([sine(220, RATE, Math.round(seconds * RATE), 0.3)], 480);
}

async function drained(controller: RecitationController): Promise<void> {
  await settle();
  await controller.idle();
  await settle();
}

function balanced(s: RecitationSnapshot): void {
  const c = s.counts;
  assert.equal(c.captured, c.confirmed + c.rejected + c.pending + c.unconfirmed, JSON.stringify(c));
}

/** The server confirms word `n` of Al-Fatiha for chunk `seq`. */
function confirmWord(seq: number, n: number) {
  return { status: "POSITION_AVAILABLE" as const, position: n, word_id: `1:1:${n + 1}`, last_valid_position: n, last_valid_word_id: `1:1:${n + 1}` };
}

function rejection(code: Parameters<typeof errorBody>[0], seq: number, status: 503 | 500 | 422 | 400) {
  return {
    status,
    body: errorBody(code, "raw server text that must not be shown", {
      sequence_number: seq,
      status: status === 422 || status === 400 ? "INVALID_AUDIO" : "PROCESSING_ERROR",
      last_valid_position: 0,
      last_valid_word_id: "1:1:1",
    }),
  };
}

// --- connection problems --------------------------------------------------------------

test("F-01 temporary interruption: 'reconnecting' is shown while retrying, then recovery", async () => {
  const seen: boolean[] = [];
  let ctl: RecitationController | null = null;
  const { env, server, controller } = setup({
    sleep: async () => {
      seen.push(ctl!.snapshot.reconnecting);
    },
  });
  ctl = controller;
  let failures = 0;
  server.script = (r) => (r.kind === "audio" && failures++ < 1 ? "network" : undefined);
  await controller.start(FATIHA);
  speak(env, 0.6);
  await drained(controller);
  assert.deepEqual(seen, [true]); // reconnecting while waiting to retry
  const s = controller.snapshot;
  assert.equal(s.reconnecting, false); // cleared once the server answered
  assert.equal(s.phase, "recording");
  assert.equal(s.failure, null);
  assert.equal(s.counts.confirmed, 1);
  balanced(s);
});

test("F-02 proxy/gateway error page (backend restarting) is retried as a connection problem", async () => {
  const { env, server, controller } = setup();
  let blips = 0;
  server.script = (r) => (r.kind === "audio" && blips++ < 2 ? { status: 502, body: "<html>Bad Gateway</html>" } : undefined);
  await controller.start(FATIHA);
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.phase, "recording");
  assert.equal(controller.snapshot.counts.confirmed, 1);
  assert.equal(server.of("audio").length, 3); // two gateway errors, then answered
});

test("F-03 lasting connection loss: retries are bounded, the session stops, the mic is released", async () => {
  const { env, server, controller } = setup();
  await controller.start(FATIHA);
  server.script = (r) => (r.kind === "audio" || r.kind === "end" ? "network" : undefined);
  speak(env, 0.6);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.equal(s.failure?.message, CONNECTION_LOST_MESSAGE);
  assert.equal(s.reconnecting, false);
  assert.equal(server.of("audio").length, 3); // 1 attempt + 2 retries, never more
  assert.equal(env.openStreams, 0);
  assert.equal(s.counts.confirmed, 0);
  balanced(s);
});

test("F-04 backend down at start (dev proxy answers 500 HTML): no session, mic never opened", async () => {
  const { env, server, controller } = setup();
  server.script = (r) => (r.kind === "create" ? { status: 500, body: "proxy error" } : undefined);
  await controller.start(FATIHA);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.match(s.failure?.message ?? "", /could not be reached/);
  assert.match(s.failure?.message ?? "", /Check that the server is running/);
  assert.equal(env.requests, 0);
  assert.equal(server.of("create").length, 1); // session creation is never retried blindly
});

// --- session gone ---------------------------------------------------------------------

test("F-05 server restarted (404 SESSION_NOT_FOUND): own message, highlight kept, no end call", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? confirmWord(0, 2) : {});
  await controller.start(FATIHA);
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.confirmed?.wordId, "1:1:3");
  server.script = (r) => (r.kind === "audio" ? { status: 404, body: errorBody("SESSION_NOT_FOUND") } : undefined);
  speak(env, 0.6);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.failure?.message, SESSION_NOT_FOUND_MESSAGE);
  assert.equal(s.confirmed?.wordId, "1:1:3"); // the last confirmed word stays known
  assert.equal(server.of("end").length, 0);
  assert.equal(env.openStreams, 0);
  // The reader shows it as ended, never as live.
  assert.equal(trackingSummary(s, FATIHA, null)?.highlight?.mode, "ended");
});

test("F-06 session expired (409 SESSION_NOT_ACTIVE): a different message from a restart", async () => {
  const { env, server, controller } = setup();
  await controller.start(FATIHA);
  server.ended = true;
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.failure?.message, SESSION_NOT_ACTIVE_MESSAGE);
  assert.notEqual(SESSION_NOT_ACTIVE_MESSAGE, SESSION_NOT_FOUND_MESSAGE);
  assert.equal(env.openStreams, 0);
});

// --- provider problems ----------------------------------------------------------------

test("F-07 one provider timeout: friendly message, highlight kept, still listening", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? confirmWord(0, 0) : {});
  server.script = (r) => {
    if (r.kind === "audio" && r.headers["X-Sequence-Number"] === "1") {
      server.consume();
      return rejection("PROVIDER_TIMEOUT", 1, 503);
    }
    return undefined;
  };
  await controller.start(FATIHA);
  speak(env, 1.6);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "recording");
  assert.equal(s.lastRejection?.message, describeRejection("PROVIDER_TIMEOUT"));
  assert.doesNotMatch(s.lastRejection?.message ?? "", /raw server text/);
  assert.equal(s.confirmed?.wordId, "1:1:1");
  assert.equal(s.latestStatus, "WAITING"); // a later chunk was processed normally
  balanced(s);
});

test("F-08 provider keeps failing: after 3 in a row the session ends and the mic is released", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? confirmWord(0, 1) : {});
  server.script = (r) => {
    if (r.kind === "audio" && Number(r.headers["X-Sequence-Number"]) >= 1) {
      const seq = server.consume();
      return rejection(seq % 2 ? "PROVIDER_UNAVAILABLE" : "PROVIDER_TIMEOUT", seq, 503);
    }
    return undefined;
  };
  await controller.start(FATIHA);
  speak(env, 3.1);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.equal(s.failure?.message, PROVIDER_GAVE_UP_MESSAGE);
  assert.doesNotMatch(s.failure?.message ?? "", /connection/i); // not a connection problem
  assert.equal(s.counts.rejected, 3);
  assert.equal(s.confirmed?.wordId, "1:1:2"); // never advanced by a failure
  assert.equal(env.openStreams, 0);
  assert.equal(server.of("end").length, 1); // the live server session is ended
  // Not retried forever: no audio sent after the third failure was answered.
  assert.equal(server.of("audio").length, 4);
  balanced(s);
});

test("F-09 the provider-failure count resets after a successful chunk", async () => {
  const { env, server, controller } = setup();
  const failing = new Set([1, 2, 4, 5]);
  server.script = (r) => {
    if (r.kind === "audio" && failing.has(Number(r.headers["X-Sequence-Number"]))) {
      const seq = server.consume();
      return rejection("PROVIDER_TIMEOUT", seq, 503);
    }
    return undefined;
  };
  await controller.start(FATIHA);
  speak(env, 3.1);
  await drained(controller);
  assert.equal(controller.snapshot.phase, "recording");
  assert.equal(controller.snapshot.counts.rejected, 4);
});

test("F-10 many unusable chunks in a row end the session (no endless sending)", async () => {
  const { env, server, controller } = setup({ maxConsecutiveRejections: 4 });
  server.script = (r) => {
    if (r.kind === "audio") {
      const seq = server.consume();
      return rejection("UNUSABLE_AUDIO", seq, 422);
    }
    return undefined;
  };
  await controller.start(FATIHA);
  speak(env, 3.1);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.equal(s.failure?.message, TOO_MANY_REJECTIONS_MESSAGE);
  assert.equal(s.counts.rejected, 4);
  assert.equal(s.confirmed, null);
  assert.equal(env.openStreams, 0);
  balanced(s);
});

test("F-11 unexpected server errors never show server text", () => {
  for (const during of ["start", "chunk", "control"] as const) {
    const failure = describeFailure({ kind: "error", status: 500, error: errorBody("INTERNAL_ERROR", "KeyError at line 42") }, during);
    assert.equal(failure.errorCode, "INTERNAL_ERROR");
    assert.doesNotMatch(failure.message, /KeyError|line 42/);
  }
  for (const code of ["EMPTY_AUDIO", "MALFORMED_AUDIO", "UNUSABLE_AUDIO", "PROVIDER_TIMEOUT", "PROVIDER_UNAVAILABLE", "RECOGNITION_FAILED", "ALIGNMENT_FAILED"] as const) {
    assert.match(describeRejection(code), /highlight was kept/);
  }
});

// --- pause / resume / stop failures ---------------------------------------------------

test("F-12 pause cannot reach the server: session stops and the microphone is released", async () => {
  const { env, server, controller } = setup();
  await controller.start(FATIHA);
  server.script = (r) => (r.kind === "pause" || r.kind === "audio" || r.kind === "end" ? "network" : undefined);
  controller.pause();
  await drained(controller);
  assert.equal(controller.snapshot.phase, "failed");
  assert.equal(env.openStreams, 0);
  assert.ok(server.of("pause").length <= 3); // 1 attempt + at most 2 retries
});

test("F-13 resume refused because the session expired while paused: no mic left open", async () => {
  const { env, server, controller } = setup();
  await controller.start(FATIHA);
  controller.pause();
  await drained(controller);
  assert.equal(env.openStreams, 0);
  server.ended = true; // expired during the pause
  controller.resume(); // explicit user action reopens the mic once
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.equal(s.failure?.message, SESSION_NOT_ACTIVE_MESSAGE);
  assert.equal(env.openStreams, 0);
  assert.equal(env.requests, 2); // start + this one resume; never reopened on its own
});

test("F-14 stop cannot reach the server: a notice explains the server will expire it", async () => {
  const { env, server, controller } = setup();
  await controller.start(FATIHA);
  server.script = (r) => (r.kind === "end" ? "network" : undefined);
  await controller.stop();
  const s = controller.snapshot;
  assert.equal(s.phase, "idle");
  assert.match(s.notice ?? "", /expire it automatically/);
  assert.equal(env.openStreams, 0);
  assert.ok(server.of("end").length <= 3);
});

// --- microphone ---------------------------------------------------------------------

test("F-15 microphone permission denied: session ended, mic not reopened automatically", async () => {
  const { env, server, controller } = setup();
  env.set({ requestError: new MicError("PERMISSION_DENIED") });
  await controller.start(FATIHA);
  await drained(controller);
  assert.equal(controller.snapshot.phase, "failed");
  assert.equal(controller.snapshot.micError?.code, "PERMISSION_DENIED");
  assert.deepEqual(server.kinds(), ["create", "end"]);
  await settle();
  assert.equal(env.requests, 1); // no automatic second permission request
});

test("F-16 microphone disconnected: captured audio is sent, mic released, session ended", async () => {
  const { env, server, controller } = setup();
  await controller.start(FATIHA);
  speak(env, 0.6);
  env.streams[0].end();
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.equal(env.openStreams, 0);
  assert.equal(server.of("end").length, 1);
  balanced(s);
});

// --- recovery with a new session ------------------------------------------------------

test("F-17 double Start creates only one session", async () => {
  const { server, controller } = setup();
  await Promise.all([controller.start(FATIHA), controller.start(FATIHA)]);
  assert.equal(server.of("create").length, 1);
});

test("F-18 restart after failure: a fresh session with no stale highlight or status", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? confirmWord(0, 3) : {});
  await controller.start(FATIHA);
  speak(env, 0.6);
  await drained(controller);
  server.ended = true;
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.phase, "failed");
  assert.equal(controller.snapshot.confirmed?.wordId, "1:1:4");
  // The user explicitly starts again.
  server.ended = false;
  server.expected = 0;
  server.tracking = () => ({});
  await controller.start(FATIHA);
  const s = controller.snapshot;
  assert.equal(s.phase, "recording");
  assert.equal(s.confirmed, null);
  assert.equal(s.failure, null);
  assert.equal(s.lastRejection, null);
  assert.equal(s.lastUpdate, null);
  assert.equal(s.counts.captured, 0);
  assert.equal(server.of("create").length, 2);
});

test("F-19 an old session's late answer cannot affect the new session", async () => {
  let release: (() => void) | null = null;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let delayFirst = true;
  const { env, server, controller } = setup({}, (inner) => async (url, init) => {
    if (delayFirst && url.endsWith("/audio")) {
      delayFirst = false;
      await gate; // the answer for the old session's chunk arrives late
    }
    return inner(url, init);
  });
  server.tracking = (seq) => (seq === 0 ? confirmWord(0, 5) : {});
  await controller.start(FATIHA);
  speak(env, 0.6);
  await settle();
  env.streams[0].end(); // the old session fails while its chunk is in flight
  await settle();
  assert.equal(controller.snapshot.phase, "failed");
  const restarted = controller.start(FATIHA); // waits for the old queue to finish
  release!();
  await restarted;
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "recording");
  assert.equal(s.confirmed, null); // the old POSITION_AVAILABLE did not leak in
  assert.equal(s.lastUpdate, null);
  assert.equal(s.session?.session_id, SESSION_ID);
});

test("F-20 a rejection never advances the highlight, even right after a confirmation", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? confirmWord(0, 1) : {});
  server.script = (r) => {
    if (r.kind === "audio" && r.headers["X-Sequence-Number"] === "1") {
      server.consume();
      return rejection("RECOGNITION_FAILED", 1, 500);
    }
    return undefined;
  };
  await controller.start(FATIHA);
  speak(env, 1.1);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.confirmed?.wordId, "1:1:2");
  assert.equal(s.latestStatus, "PROCESSING_ERROR");
  assert.equal(trackingSummary(s, FATIHA, null)?.highlight?.mode, "held");
});
