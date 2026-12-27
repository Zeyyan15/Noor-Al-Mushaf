// A8: live highlight rules, from server answers to what the reader may highlight.
// Fake server and fake microphone; synthetic word IDs only, no Quran text.

import assert from "node:assert/strict";
import { test } from "node:test";

import type { TrackingUpdate } from "../api/contracts.ts";
import { FakeEnvironment, settle, sine } from "../test-support/fakeAudio.ts";
import { errorBody, FakeRecitationServer } from "../test-support/fakeRecitationServer.ts";
import { highlightMode, isHighlightedWord, trackingSummary, type ReaderHighlight } from "./liveHighlight.ts";
import { initialSnapshot, nextConfirmed, RecitationController, type RecitationSnapshot } from "./recitationController.ts";

const RATE = 48000;
const FATIHA = "1:1-1:7";

function setup() {
  const env = new FakeEnvironment({ sampleRate: RATE });
  const server = new FakeRecitationServer();
  const controller = new RecitationController(() => env, server.fetch, () => {}, {
    retryDelaysMs: [0, 0],
    sleep: async () => {},
  });
  return { env, server, controller };
}

async function chunks(env: FakeEnvironment, controller: RecitationController, count: number): Promise<void> {
  env.feed([sine(220, RATE, Math.round((count * 0.5 + 0.05) * RATE), 0.3)], 480);
  await settle();
  await controller.idle();
  await settle();
}

const at = (position: number, wordId: string): Partial<TrackingUpdate> => ({
  status: "POSITION_AVAILABLE",
  position,
  word_id: wordId,
  last_valid_position: position,
  last_valid_word_id: wordId,
});

const keep = (status: TrackingUpdate["status"], position: number | null, wordId: string | null): Partial<TrackingUpdate> => ({
  status,
  position: null,
  word_id: null,
  last_valid_position: position,
  last_valid_word_id: wordId,
});

function shown(snapshot: RecitationSnapshot, passage: string | null = FATIHA): ReaderHighlight | null {
  return trackingSummary(snapshot, passage)?.highlight ?? null;
}

// ---------------------------------------------------------------------------
// Pure rules
// ---------------------------------------------------------------------------

test("highlight mode: live only right after a confirmation while recording", () => {
  assert.equal(highlightMode("recording", "POSITION_AVAILABLE"), "live");
  for (const status of ["WAITING", "UNCERTAIN", "OFF_PASSAGE", "INVALID_AUDIO", "PROCESSING_ERROR", "PAUSED"] as const) {
    assert.equal(highlightMode("recording", status), "held");
  }
  assert.equal(highlightMode("paused", "POSITION_AVAILABLE"), "held");
  assert.equal(highlightMode("resuming", "PAUSED"), "held");
  for (const phase of ["idle", "stopping", "failed"] as const) {
    assert.equal(highlightMode(phase, "POSITION_AVAILABLE"), "ended");
  }
});

test("no session, no passage, another passage or a starting session: nothing to highlight", () => {
  const server = new FakeRecitationServer();
  const confirmed = { position: 2, wordId: "1:1:3", sequence: 4 };
  const base: RecitationSnapshot = { ...initialSnapshot, phase: "recording", session: server.session(), confirmed };
  assert.equal(trackingSummary(initialSnapshot, FATIHA), null);
  assert.equal(trackingSummary(base, null), null);
  assert.equal(trackingSummary(base, "78:1-114:6"), null);
  assert.equal(trackingSummary({ ...base, phase: "starting" }, FATIHA), null);
  assert.deepEqual(shown({ ...base, latestStatus: "POSITION_AVAILABLE" }), {
    passageId: FATIHA,
    position: 2,
    wordId: "1:1:3",
    mode: "live",
  });
});

test("the summary reports TEST MODE for scripted sessions", () => {
  const server = new FakeRecitationServer();
  const summary = trackingSummary({ ...initialSnapshot, phase: "recording", session: server.session() }, FATIHA);
  assert.equal(summary?.testMode, true);
  assert.equal(summary?.highlight, null); // WAITING with nothing confirmed creates no highlight
});

test("a word is highlighted only if passage, position and word ID all match", () => {
  const h: ReaderHighlight = { passageId: FATIHA, position: 5, wordId: "1:2:2", mode: "live" };
  assert.equal(isHighlightedWord(h, FATIHA, 5, "1:2:2"), true);
  assert.equal(isHighlightedWord(h, FATIHA, 5, "1:2:3"), false);
  assert.equal(isHighlightedWord(h, FATIHA, 6, "1:2:2"), false);
  assert.equal(isHighlightedWord(h, "78:1-114:6", 5, "1:2:2"), false);
  assert.equal(isHighlightedWord(null, FATIHA, 5, "1:2:2"), false);
});

test("late, duplicate and out-of-order answers never replace a newer confirmed position", () => {
  const server = new FakeRecitationServer();
  const newer = { position: 8, wordId: "1:3:1", sequence: 10 };
  const late = { ...server.update(7, 3500), ...at(4, "1:2:1") };
  const duplicate = { ...server.update(10, 5000), ...at(8, "1:3:1") };
  const repeatedDifferent = { ...server.update(10, 5000), ...at(9, "1:3:2") };
  assert.equal(nextConfirmed(newer, late), newer);
  assert.equal(nextConfirmed(newer, duplicate), newer);
  assert.equal(nextConfirmed(newer, repeatedDifferent), newer);
  const next = nextConfirmed(newer, { ...server.update(11, 5500), ...at(9, "1:3:2") });
  assert.deepEqual(next, { position: 9, wordId: "1:3:2", sequence: 11 });
  // A restart confirmed by a LATER chunk may move back: that is the server's decision.
  const restart = nextConfirmed(next, { ...server.update(12, 6000), ...at(3, "1:1:4") });
  assert.deepEqual(restart, { position: 3, wordId: "1:1:4", sequence: 12 });
});

// ---------------------------------------------------------------------------
// Through the controller (fake server answers)
// ---------------------------------------------------------------------------

test("status by status: only POSITION_AVAILABLE creates or moves the highlight", async () => {
  const { env, server, controller } = setup();
  const plan: Record<number, Partial<TrackingUpdate>> = {
    0: keep("WAITING", null, null),
    1: at(0, "1:1:1"),
    2: at(1, "1:1:2"),
    3: keep("UNCERTAIN", 1, "1:1:2"),
    4: keep("OFF_PASSAGE", 1, "1:1:2"),
    5: at(2, "1:1:3"),
  };
  server.tracking = (seq) => plan[seq] ?? keep("UNCERTAIN", 2, "1:1:3");
  await controller.start(FATIHA);

  await chunks(env, controller, 1);
  assert.equal(controller.snapshot.latestStatus, "WAITING");
  assert.equal(shown(controller.snapshot), null, "WAITING creates no highlight");

  await chunks(env, controller, 1);
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 0, wordId: "1:1:1", mode: "live" });

  await chunks(env, controller, 1);
  assert.equal(shown(controller.snapshot)?.wordId, "1:1:2", "a later confirmation moves it");

  await chunks(env, controller, 1);
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 1, wordId: "1:1:2", mode: "held" });

  await chunks(env, controller, 1);
  assert.equal(controller.snapshot.latestStatus, "OFF_PASSAGE");
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 1, wordId: "1:1:2", mode: "held" });

  await chunks(env, controller, 1);
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 2, wordId: "1:1:3", mode: "live" });
  await controller.stop();
});

test("INVALID_AUDIO and PROCESSING_ERROR answers do not advance the highlight", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? at(4, "1:2:1") : at(9, "1:3:2"));
  server.script = (r) => {
    const seq = r.kind === "audio" ? Number(r.headers["X-Sequence-Number"]) : -1;
    if (seq !== 1 && seq !== 2) return undefined;
    const consumed = server.consume();
    return {
      status: seq === 1 ? 422 : 500,
      body: errorBody(seq === 1 ? "UNUSABLE_AUDIO" : "ALIGNMENT_FAILED", "failed", {
        sequence_number: consumed,
        status: seq === 1 ? "INVALID_AUDIO" : "PROCESSING_ERROR",
        last_valid_position: 4,
        last_valid_word_id: "1:2:1",
      }),
    };
  };
  await controller.start(FATIHA);
  await chunks(env, controller, 2);
  assert.equal(controller.snapshot.latestStatus, "INVALID_AUDIO");
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 4, wordId: "1:2:1", mode: "held" });
  await chunks(env, controller, 1);
  assert.equal(controller.snapshot.latestStatus, "PROCESSING_ERROR");
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 4, wordId: "1:2:1", mode: "held" });
  await controller.stop();
});

test("PAUSED keeps the last confirmed word, shown as held, and resume keeps it", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? at(3, "1:1:4") : keep("WAITING", 3, "1:1:4"));
  await controller.start(FATIHA);
  await chunks(env, controller, 1);
  controller.pause();
  await settle();
  await controller.idle();
  await settle();
  assert.equal(controller.snapshot.phase, "paused");
  assert.equal(controller.snapshot.latestStatus, "PAUSED");
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 3, wordId: "1:1:4", mode: "held" });
  controller.resume();
  await settle();
  await controller.idle();
  await settle();
  assert.equal(shown(controller.snapshot)?.wordId, "1:1:4");
  await controller.stop();
});

test("ending the session deactivates the highlight (ended), never leaving it live", async () => {
  const { env, server, controller } = setup();
  server.tracking = () => at(5, "1:2:2");
  await controller.start(FATIHA);
  await chunks(env, controller, 1);
  assert.equal(shown(controller.snapshot)?.mode, "live");
  await controller.stop();
  assert.equal(controller.snapshot.phase, "idle");
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 5, wordId: "1:2:2", mode: "ended" });
});

test("a lost connection deactivates the highlight", async () => {
  const { env, server, controller } = setup();
  server.tracking = () => at(5, "1:2:2");
  server.script = (r) => (r.kind === "audio" && r.headers["X-Sequence-Number"] === "1" ? "network" : undefined);
  await controller.start(FATIHA);
  await chunks(env, controller, 2);
  assert.equal(controller.snapshot.phase, "failed");
  assert.equal(shown(controller.snapshot)?.mode, "ended");
  assert.equal(shown(controller.snapshot)?.wordId, "1:2:2");
});

test("switching passages clears the old highlight; a new session starts with none", async () => {
  const { env, server, controller } = setup();
  server.tracking = () => at(5, "1:2:2");
  await controller.start(FATIHA);
  await chunks(env, controller, 1);
  assert.notEqual(shown(controller.snapshot), null);
  // The reader now shows another passage: the old session's word is not shown there.
  assert.equal(shown(controller.snapshot, "78:1-114:6"), null);
  await controller.stop();
  assert.equal(shown(controller.snapshot, "78:1-114:6"), null);
  await controller.start(FATIHA);
  assert.equal(controller.snapshot.confirmed, null);
  assert.equal(shown(controller.snapshot), null);
  await controller.stop();
});

test("a duplicate answer recovered after a lost response does not change the highlight", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? at(2, "1:1:3") : at(3, "1:1:4"));
  let lost = false;
  server.script = (r) => {
    if (r.kind === "audio" && r.headers["X-Sequence-Number"] === "1" && !lost) {
      lost = true;
      return "lose-response"; // processed by the server, answer lost; the retry gets DUPLICATE_SEQUENCE
    }
    return undefined;
  };
  await controller.start(FATIHA);
  await chunks(env, controller, 2);
  // The lost answer's position is never assumed; the highlight stays at the last answer received.
  assert.deepEqual(shown(controller.snapshot), { passageId: FATIHA, position: 2, wordId: "1:1:3", mode: "live" });
  assert.equal(controller.snapshot.counts.confirmed, 2);
  await controller.stop();
});
