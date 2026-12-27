// A7: the frontend keeps the server-confirmed word position. It moves only on
// POSITION_AVAILABLE and is kept for every other status, rejection and failure
// (D-006). The browser never computes a position. Fake server, fake microphone.

import assert from "node:assert/strict";
import { test } from "node:test";

import type { TrackingUpdate } from "../api/contracts.ts";
import { FakeEnvironment, settle, sine } from "../test-support/fakeAudio.ts";
import { errorBody, FakeRecitationServer } from "../test-support/fakeRecitationServer.ts";
import {
  confirmedFromSession,
  nextConfirmed,
  RecitationController,
  type RecitationSnapshot,
} from "./recitationController.ts";

const RATE = 48000;

function setup() {
  const env = new FakeEnvironment({ sampleRate: RATE });
  const server = new FakeRecitationServer();
  const snapshots: RecitationSnapshot[] = [];
  const controller = new RecitationController(() => env, server.fetch, (s) => snapshots.push(s), {
    retryDelaysMs: [0, 0],
    sleep: async () => {},
  });
  return { env, server, controller, snapshots };
}

async function recite(env: FakeEnvironment, controller: RecitationController, seconds: number): Promise<void> {
  env.feed([sine(220, RATE, Math.round(seconds * RATE), 0.3)], 480);
  await settle();
  await controller.idle();
  await settle();
}

function at(position: number, wordId: string): Partial<TrackingUpdate> {
  return { status: "POSITION_AVAILABLE", position, word_id: wordId, last_valid_position: position, last_valid_word_id: wordId };
}

function kept(status: TrackingUpdate["status"], position: number | null, wordId: string | null): Partial<TrackingUpdate> {
  return { status, position: null, word_id: null, last_valid_position: position, last_valid_word_id: wordId };
}

const server = new FakeRecitationServer();

test("nextConfirmed moves only on POSITION_AVAILABLE", () => {
  const base = server.update(3, 1500);
  const moved = nextConfirmed(null, { ...base, ...at(5, "1:2:2") });
  assert.deepEqual(moved, { position: 5, wordId: "1:2:2", sequence: 3 });
  for (const status of ["WAITING", "UNCERTAIN", "OFF_PASSAGE"] as const) {
    assert.equal(nextConfirmed(moved, { ...base, ...kept(status, 5, "1:2:2") }), moved);
  }
  // A malformed POSITION_AVAILABLE without a position never creates one.
  assert.equal(nextConfirmed(moved, { ...base, status: "POSITION_AVAILABLE", position: null, word_id: null }), moved);
  assert.equal(nextConfirmed(null, { ...base, status: "UNCERTAIN" }), null);
});

test("the position the server sends with a new session is the starting highlight", () => {
  const session = server.session();
  assert.equal(confirmedFromSession(session), null);
  const resumed = { ...session, last_valid_position: 7, last_valid_word_id: "1:2:4" };
  assert.deepEqual(confirmedFromSession(resumed), { position: 7, wordId: "1:2:4", sequence: null });
});

test("confirmed position follows POSITION_AVAILABLE and is kept for every other status", async () => {
  const { env, server, controller, snapshots } = setup();
  const plan: Record<number, Partial<TrackingUpdate>> = {
    0: kept("WAITING", null, null),
    1: at(0, "1:1:1"),
    2: at(1, "1:1:2"),
    3: kept("UNCERTAIN", 1, "1:1:2"),
    4: kept("OFF_PASSAGE", 1, "1:1:2"),
    5: at(2, "1:1:3"),
    6: kept("WAITING", 2, "1:1:3"),
  };
  server.tracking = (seq) => plan[seq] ?? kept("UNCERTAIN", 2, "1:1:3");
  await controller.start("1:1-1:7");
  assert.equal(controller.snapshot.confirmed, null);
  await recite(env, controller, 3.6); // 7 chunks
  const s = controller.snapshot;
  assert.deepEqual(s.confirmed, { position: 2, wordId: "1:1:3", sequence: 5 });
  // Over the whole run, the confirmed position changed only on POSITION_AVAILABLE answers.
  let previous: RecitationSnapshot["confirmed"] = null;
  for (const snap of snapshots) {
    if (snap.confirmed !== previous) {
      assert.equal(snap.lastUpdate?.status, "POSITION_AVAILABLE");
      assert.equal(snap.confirmed?.position, snap.lastUpdate?.position);
      previous = snap.confirmed;
    }
  }
  assert.ok(s.latestStatus === "WAITING" || s.latestStatus === "UNCERTAIN");
});

test("INVALID_AUDIO and PROCESSING_ERROR rejections keep the confirmed position", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? at(4, "1:2:1") : {});
  server.script = (r) => {
    const seq = r.kind === "audio" ? Number(r.headers["X-Sequence-Number"]) : -1;
    if (seq === 1 || seq === 2) {
      const consumed = server.consume();
      const status = seq === 1 ? "INVALID_AUDIO" : "PROCESSING_ERROR";
      return {
        status: seq === 1 ? 422 : 500,
        body: errorBody(seq === 1 ? "UNUSABLE_AUDIO" : "RECOGNITION_FAILED", "failed", {
          sequence_number: consumed,
          status,
          last_valid_position: 4,
          last_valid_word_id: "1:2:1",
        }),
      };
    }
    return undefined;
  };
  await controller.start("1:1-1:7");
  env.feed([sine(220, RATE, Math.round(1.6 * RATE), 0.3)], 480); // chunks 0, 1, 2
  await settle();
  await controller.idle();
  await settle();
  const s = controller.snapshot;
  assert.equal(s.counts.rejected, 2);
  assert.deepEqual(s.confirmed, { position: 4, wordId: "1:2:1", sequence: 0 });
  assert.equal(s.latestStatus, "PROCESSING_ERROR");
});

test("a lost connection keeps the last confirmed position and invents none", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? at(0, "1:1:1") : {});
  server.script = (r) => (r.kind === "audio" && r.headers["X-Sequence-Number"] === "1" ? "network" : undefined);
  await controller.start("1:1-1:7");
  await recite(env, controller, 1.1);
  const s = controller.snapshot;
  assert.equal(s.phase, "failed");
  assert.deepEqual(s.confirmed, { position: 0, wordId: "1:1:1", sequence: 0 });
});

test("pause reports PAUSED and keeps the confirmed position; a new session starts empty", async () => {
  const { env, server, controller } = setup();
  server.tracking = () => at(3, "1:1:4");
  await controller.start("1:1-1:7");
  await recite(env, controller, 1.1);
  controller.pause();
  await settle();
  await controller.idle();
  await settle();
  assert.equal(controller.snapshot.latestStatus, "PAUSED");
  assert.deepEqual(controller.snapshot.confirmed?.wordId, "1:1:4");
  await controller.stop();
  await controller.start("1:1-1:7");
  assert.equal(controller.snapshot.confirmed, null);
});
