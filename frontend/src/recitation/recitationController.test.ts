import assert from "node:assert/strict";
import { test } from "node:test";

import { MicError } from "../audio/micErrors.ts";
import { FakeEnvironment, settle, sine } from "../test-support/fakeAudio.ts";
import { errorBody, FakeRecitationServer, type Scripted } from "../test-support/fakeRecitationServer.ts";
import {
  describeRejection,
  INTERNAL_ERROR_MESSAGE,
  RecitationController,
  SERVER_BUSY_MESSAGE,
  type RecitationOptions,
  type RecitationSnapshot,
} from "./recitationController.ts";

const RATE = 48000;

function setup(options: RecitationOptions = {}) {
  const env = new FakeEnvironment({ sampleRate: RATE });
  const server = new FakeRecitationServer();
  const snapshots: RecitationSnapshot[] = [];
  const controller = new RecitationController(() => env, server.fetch, (s) => snapshots.push(s), {
    retryDelaysMs: [0, 0],
    sleep: async () => {},
    ...options,
  });
  return { env, server, controller, snapshots };
}

/** Feed `seconds` of a tone at the device rate (produces 0.5 s chunks). */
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

test("the session is created before the microphone is requested", async () => {
  const { env, server, controller } = setup();
  let requestsAtCreate = -1;
  const original = server.script;
  server.script = (r, i) => {
    if (r.kind === "create") requestsAtCreate = env.requests;
    return original(r, i);
  };
  await controller.start("1:1-1:7");
  assert.equal(requestsAtCreate, 0);
  assert.equal(env.requests, 1);
  assert.equal(controller.snapshot.phase, "recording");
  assert.equal(controller.snapshot.session?.provider.disclosure_label, "TEST MODE: scripted input, not speech recognition");
});

test("no provider on the server: clear failure and the microphone is never opened", async () => {
  const { env, server, controller } = setup();
  server.script = (r) => (r.kind === "create" ? { status: 503, body: errorBody("PROVIDER_UNAVAILABLE") } : undefined);
  await controller.start("1:1-1:7");
  assert.equal(controller.snapshot.phase, "failed");
  assert.match(controller.snapshot.failure?.message ?? "", /No speech recognition is available/);
  assert.equal(env.requests, 0);
  assert.equal(env.supportChecks, 0);
});

test("server unreachable at start: failure and no microphone", async () => {
  const { env, server, controller } = setup();
  server.script = () => "network";
  await controller.start("1:1-1:7");
  assert.equal(controller.snapshot.phase, "failed");
  assert.match(controller.snapshot.failure?.message ?? "", /could not be reached/);
  assert.equal(env.requests, 0);
});

test("chunks are sent in order with their own bytes and confirmed only by the server", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  speak(env, 2.2);
  await drained(controller);
  const audio = server.of("audio");
  const s = controller.snapshot;
  assert.ok(audio.length >= 4);
  assert.deepEqual(
    audio.map((r) => r.headers["X-Sequence-Number"]),
    audio.map((_, i) => String(i)),
  );
  assert.deepEqual(
    audio.map((r) => r.headers["X-Stream-Start-Ms"]),
    audio.map((_, i) => String(i * 500)),
  );
  for (const request of audio) {
    assert.equal((request.body as ArrayBuffer).byteLength, 16000); // 8,000 samples, 2 bytes each
  }
  assert.equal(s.counts.captured, audio.length);
  assert.equal(s.counts.confirmed, audio.length);
  assert.equal(s.counts.pending, 0);
  assert.equal(s.lastUpdate?.sequence_number, audio.length - 1);
  balanced(s);
});

test("pause: the partial chunk is sent before the pause call, and the microphone is released", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  speak(env, 0.8);
  controller.pause();
  await drained(controller);
  assert.equal(env.openStreams, 0);
  assert.equal(controller.snapshot.phase, "paused");
  const kinds = server.kinds();
  // After the pause call, the Tajweed report (API-19) for the words so far.
  assert.equal(kinds[kinds.length - 1], "tajweed");
  assert.equal(kinds[kinds.length - 2], "pause");
  assert.match(kinds[kinds.length - 3], /^audio#/);
  const partial = server.of("audio").at(-1)!;
  assert.ok((partial.body as ArrayBuffer).byteLength < 16000);
  assert.equal(server.paused, true);
  balanced(controller.snapshot);
});

test("resume: the resume call precedes new audio and numbering continues", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  speak(env, 0.8);
  controller.pause();
  await drained(controller);
  const before = server.of("audio").length;
  controller.resume();
  await settle();
  assert.equal(controller.snapshot.phase, "recording");
  speak(env, 0.6);
  await drained(controller);
  const kinds = server.kinds();
  const resumeAt = kinds.indexOf("resume");
  assert.ok(resumeAt > kinds.indexOf("pause"));
  assert.equal(kinds[resumeAt + 1], `audio#${before}`);
  assert.equal(controller.snapshot.counts.confirmed, server.of("audio").length);
  balanced(controller.snapshot);
});

test("resume refused by the microphone: no resume call, the session stays paused", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  controller.pause();
  await drained(controller);
  env.set({ requestError: new MicError("PERMISSION_DENIED") });
  controller.resume();
  await drained(controller);
  assert.equal(controller.snapshot.phase, "paused");
  assert.equal(controller.snapshot.micError?.code, "PERMISSION_DENIED");
  assert.equal(server.of("resume").length, 0);
  env.set({ requestError: undefined });
  controller.resume();
  await drained(controller);
  assert.equal(controller.snapshot.phase, "recording");
  assert.equal(server.of("resume").length, 1);
});

test("stop: the final chunk, then the end call; everything released", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  speak(env, 0.7);
  await controller.stop();
  await drained(controller);
  const kinds = server.kinds();
  assert.equal(kinds.at(-1), "tajweed"); // API-19 report after the session ended
  assert.equal(kinds.at(-2), "end");
  assert.match(kinds.at(-3) ?? "", /^audio#/);
  assert.equal(server.of("end").length, 1);
  assert.equal(env.openStreams, 0);
  assert.equal(env.openGraphs, 0);
  assert.equal(controller.snapshot.phase, "idle");
  balanced(controller.snapshot);
});

test("stop while paused ends the session", async () => {
  const { server, controller } = setup();
  await controller.start("1:1-1:7");
  controller.pause();
  await drained(controller);
  await controller.stop();
  assert.equal(server.kinds().at(-1), "end");
  assert.equal(controller.snapshot.phase, "idle");
});

test("a chunk the server consumed but rejected is counted as rejected, and sending continues", async () => {
  const { env, server, controller } = setup();
  server.script = (r) => {
    if (r.kind === "audio" && r.headers["X-Sequence-Number"] === "1") {
      const seq = server.consume();
      return {
        status: 422,
        body: errorBody("UNUSABLE_AUDIO", "unusable", {
          sequence_number: seq,
          status: "INVALID_AUDIO",
          last_valid_position: null,
          last_valid_word_id: null,
        }),
      };
    }
    return undefined;
  };
  await controller.start("1:1-1:7");
  speak(env, 2.2);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "recording");
  assert.equal(s.counts.rejected, 1);
  assert.equal(s.counts.confirmed, server.of("audio").length - 1);
  // A10: the panel gets a fixed, friendly explanation, not the server's text.
  assert.deepEqual(s.lastRejection, { sequence: 1, errorCode: "UNUSABLE_AUDIO", message: describeRejection("UNUSABLE_AUDIO") });
  balanced(s);
});

test("a network failure is retried and only the server's answer confirms the chunk", async () => {
  const { env, server, controller } = setup();
  let failed = false;
  server.script = (r) => {
    if (r.kind === "audio" && !failed) {
      failed = true;
      return "network";
    }
    return undefined;
  };
  await controller.start("1:1-1:7");
  speak(env, 0.6);
  await drained(controller);
  assert.equal(server.of("audio").length, 2); // one failed attempt, one answered
  assert.equal(controller.snapshot.counts.confirmed, 1);
  assert.equal(controller.snapshot.phase, "recording");
});

test("a lost response is confirmed by the server's duplicate answer, not assumed", async () => {
  const { env, server, controller } = setup();
  let lost = false;
  server.script = (r) => {
    if (r.kind === "audio" && !lost) {
      lost = true;
      return "lose-response";
    }
    return undefined;
  };
  await controller.start("1:1-1:7");
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.counts.confirmed, 1);
  assert.equal(controller.snapshot.phase, "recording");
  assert.equal(server.expected, 1);
});

test("a lasting connection loss stops sending; nothing is falsely confirmed", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  speak(env, 0.6);
  await drained(controller);
  server.script = (r) => (r.kind === "audio" ? "network" : undefined);
  speak(env, 1.1);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.match(s.failure?.message ?? "", /connection to the server was lost/);
  assert.equal(s.counts.confirmed, 1);
  assert.ok(s.counts.unconfirmed >= 1);
  assert.equal(env.openStreams, 0);
  balanced(s);
});

test("an expired session (409 SESSION_NOT_ACTIVE) stops sending without another end call", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  server.ended = true; // e.g. the server expired the session or restarted
  speak(env, 0.6);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.equal(s.failure?.errorCode, "SESSION_NOT_ACTIVE");
  assert.match(s.failure?.message ?? "", /ended on the server/);
  assert.equal(server.of("end").length, 0);
  assert.equal(s.counts.confirmed, 0);
  balanced(s);
});

test("server restart (404 SESSION_NOT_FOUND) is reported the same way", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  server.script = (r) => (r.kind === "audio" ? { status: 404, body: errorBody("SESSION_NOT_FOUND") } : undefined);
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.failure?.errorCode, "SESSION_NOT_FOUND");
  assert.equal(server.of("end").length, 0);
});

test("an out-of-order answer stops sending and ends the session", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  speak(env, 0.6);
  await drained(controller);
  server.expected = 0; // the server lost track: the next chunk (1) is ahead of it
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.failure?.errorCode, "SEQUENCE_GAP");
  assert.equal(server.of("end").length, 1);
  assert.equal(controller.snapshot.counts.confirmed, 1);
  balanced(controller.snapshot);
});

test("an unexpected duplicate answer (no retry) also stops sending", async () => {
  const { env, server, controller } = setup();
  server.expected = 5; // the server already has later chunks than the client is sending
  await controller.start("1:1-1:7");
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.failure?.errorCode, "DUPLICATE_SEQUENCE");
  assert.equal(controller.snapshot.counts.confirmed, 0);
  balanced(controller.snapshot);
});

test("a 200 for the wrong chunk is not a confirmation", async () => {
  const { env, server, controller } = setup();
  server.script = (r) => (r.kind === "audio" ? { status: 200, body: server.update(9, 0) } : undefined);
  await controller.start("1:1-1:7");
  speak(env, 0.6);
  await drained(controller);
  assert.equal(controller.snapshot.counts.confirmed, 0);
  assert.equal(controller.snapshot.phase, "failed");
  balanced(controller.snapshot);
});

test("a server that stops answering cannot build an unbounded backlog", async () => {
  const { env, server, controller } = setup({ maxBacklog: 3 });
  server.script = (r) => (r.kind === "audio" ? "hang" : undefined);
  await controller.start("1:1-1:7");
  speak(env, 3.1);
  await settle();
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.match(s.failure?.message ?? "", /not keeping up/);
  assert.ok(s.counts.pending <= 3);
  assert.equal(s.counts.confirmed, 0);
  assert.equal(env.openStreams, 0);
  balanced(s);
});

test("microphone refused at start: the server session is ended", async () => {
  const { env, server, controller } = setup();
  env.set({ requestError: new MicError("PERMISSION_DENIED") });
  await controller.start("1:1-1:7");
  await drained(controller);
  assert.equal(controller.snapshot.phase, "failed");
  assert.equal(controller.snapshot.micError?.code, "PERMISSION_DENIED");
  assert.deepEqual(server.kinds(), ["create", "end"]);
});

test("microphone unplugged: captured audio is sent, then the session ends", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  speak(env, 0.7);
  env.streams[0].end();
  await drained(controller);
  assert.equal(controller.snapshot.phase, "failed");
  assert.equal(controller.snapshot.micError?.code, "DEVICE_DISCONNECTED");
  assert.deepEqual(server.kinds().slice(-2), ["end", "tajweed"]);
  assert.equal(controller.snapshot.counts.confirmed, server.of("audio").length);
  balanced(controller.snapshot);
});

test("stop while the session is being created: the session is ended, no microphone", async () => {
  const { env, server, controller } = setup();
  let release: () => void = () => {};
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const realFetch = server.fetch;
  const controller2 = new RecitationController(
    () => env,
    async (url, init) => {
      if (url.endsWith("/sessions")) await gate;
      return realFetch(url, init);
    },
    () => {},
    { retryDelaysMs: [], sleep: async () => {} },
  );
  void controller; // the default controller is unused here
  const starting = controller2.start("1:1-1:7");
  await settle();
  await controller2.stop();
  release();
  await starting;
  await settle();
  assert.equal(env.requests, 0);
  assert.deepEqual(server.kinds(), ["create", "end"]);
  assert.equal(controller2.snapshot.phase, "idle");
});

test("a failed pause call (session expired) stops the session", async () => {
  const { server, controller } = setup();
  await controller.start("1:1-1:7");
  server.ended = true;
  controller.pause();
  await drained(controller);
  assert.equal(controller.snapshot.phase, "failed");
  assert.equal(controller.snapshot.failure?.errorCode, "SESSION_NOT_ACTIVE");
});

test("end call that gets no answer leaves a notice, not an error", async () => {
  const { server, controller } = setup();
  await controller.start("1:1-1:7");
  server.script = (r): Scripted => (r.kind === "end" ? "network" : undefined);
  await controller.stop();
  assert.equal(controller.snapshot.phase, "idle");
  assert.match(controller.snapshot.notice ?? "", /expire it automatically/);
});

test("dispose releases the microphone and ends the session", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  controller.dispose();
  await settle();
  assert.equal(env.openStreams, 0);
  assert.equal(server.of("end").length, 1);
});

test("a new session can start after a failure", async () => {
  const { env, server, controller } = setup();
  server.script = (r) => (r.kind === "create" ? { status: 503, body: errorBody("PROVIDER_UNAVAILABLE") } : undefined);
  await controller.start("1:1-1:7");
  server.script = () => undefined;
  await controller.start("1:1-1:7");
  assert.equal(controller.snapshot.phase, "recording");
  assert.equal(controller.snapshot.failure, null);
  assert.equal(env.requests, 1);
});

test("D-035: a full server is reported as busy, not as missing speech recognition", async () => {
  const { env, server, controller } = setup();
  server.script = (r) =>
    r.kind === "create"
      ? {
          status: 503,
          body: {
            ...errorBody("PROVIDER_UNAVAILABLE", "The server is busy: all recitation sessions are in use."),
            details: { reason: "SESSION_CAPACITY" },
          },
        }
      : undefined;
  await controller.start("1:1-1:7");
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.equal(s.failure?.message, SERVER_BUSY_MESSAGE);
  assert.match(s.failure?.message ?? "", /busy/);
  assert.match(s.failure?.message ?? "", /try again/i);
  assert.doesNotMatch(s.failure?.message ?? "", /speech recognition|provider/i);
  assert.equal(env.requests, 0); // the microphone is never opened
  server.script = () => undefined; // a slot frees up: trying again works
  await controller.start("1:1-1:7");
  assert.equal(controller.snapshot.phase, "recording");
});

test("D-035: a 503 without the capacity reason still reports missing recognition", async () => {
  const { server, controller } = setup();
  server.script = (r) =>
    r.kind === "create"
      ? { status: 503, body: { ...errorBody("PROVIDER_UNAVAILABLE"), details: { reason: "PROVIDER_NOT_CONFIGURED" } } }
      : undefined;
  await controller.start("1:1-1:7");
  assert.match(controller.snapshot.failure?.message ?? "", /No speech recognition is available/);
});

test("D-034: an unexpected server error stops the session and never confirms the chunk", async () => {
  const { env, server, controller } = setup();
  await controller.start("1:1-1:7");
  speak(env, 0.6);
  await drained(controller);
  server.script = (r) =>
    r.kind === "audio" ? { status: 500, body: errorBody("INTERNAL_ERROR", "An unexpected error occurred; the session was closed") } : undefined;
  speak(env, 0.6);
  await drained(controller);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.equal(s.failure?.errorCode, "INTERNAL_ERROR");
  assert.equal(s.failure?.message, INTERNAL_ERROR_MESSAGE);
  assert.equal(s.counts.confirmed, 1); // only the chunk answered with 200
  assert.equal(s.counts.rejected, 0); // no `recitation`: not treated as consumed-and-reported
  assert.ok(s.counts.unconfirmed >= 1);
  assert.equal(s.lastUpdate?.sequence_number, 0);
  assert.equal(env.openStreams, 0);
  assert.equal(server.of("audio").filter((r) => r.headers["X-Sequence-Number"] === "1").length, 1); // not retried
  balanced(s);
});

test("learner mode rejects a scripted session before requesting microphone access", async () => {
  const { env, controller, snapshots } = setup({ requireReal:true });
  await controller.start("1:1-1:7");
  await drained(controller);
  assert.equal(env.requests,0);
  assert.equal(snapshots.at(-1)?.phase,"failed");
  assert.equal(snapshots.at(-1)?.session,null);
});


test("a final word confirmed while draining the last frames updates the saved position", async () => {
  const { env, server, controller } = setup({requireReal:true});
  const session = server.session();
  session.provider = {...session.provider, provider_id:"ctc-baseline", kind:"TEMPORARY_BASELINE"};
  server.script = r => {
    if (r.kind === "create") return {status:201, body: session};
    if (r.kind === "end") return {status:200, body:{
      session_id:session.session_id, state:"ENDED", last_valid_position:3,
      last_valid_word_id:"1:1:4", audio_state_discarded:true
    }};
    return undefined;
  };
  await controller.start("1:1-1:7");
  speak(env, 0.8);
  await drained(controller);
  await controller.stop();
  await drained(controller);
  assert.equal(controller.snapshot.confirmed?.wordId, "1:1:4");
  assert.ok(controller.snapshot.stats.trackedPositions.includes(3));
});
