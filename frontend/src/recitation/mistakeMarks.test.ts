// F-05: mistake marks from server event details. Fake server and fake microphone;
// synthetic word IDs only, no Quran text. These test the frontend rules, not
// recognition: in TEST MODE the details come from a prepared script.

import assert from "node:assert/strict";
import { test } from "node:test";

import type { TrackingEventDetail, TrackingUpdate } from "../api/contracts.ts";
import { FakeEnvironment, settle, sine } from "../test-support/fakeAudio.ts";
import { errorBody, FakeRecitationServer } from "../test-support/fakeRecitationServer.ts";
import { trackingSummary } from "./liveHighlight.ts";
import {
  MAX_MARKS,
  marksByPosition,
  marksFromUpdate,
  nextMarks,
  validDetail,
  type MistakeMark,
} from "./mistakeMarks.ts";
import { RecitationController } from "./recitationController.ts";

const RATE = 48000;
const FATIHA = "1:1-1:7";
const server0 = new FakeRecitationServer();

const skip = (positions: number[], ids: string[]): TrackingEventDetail => ({
  event: "SKIP_DETECTED",
  positions,
  word_ids: ids,
  from_position: null,
  from_word_id: null,
});
const unclear = (position: number, id: string): TrackingEventDetail => ({
  event: "LOW_MATCH_WORD",
  positions: [position],
  word_ids: [id],
  from_position: null,
  from_word_id: null,
});
const restart = (to: number, toId: string, from: number, fromId: string): TrackingEventDetail => ({
  event: "RESTART",
  positions: [to],
  word_ids: [toId],
  from_position: from,
  from_word_id: fromId,
});

function confirmedAt(sequence: number, position: number, wordId: string, details: TrackingEventDetail[] = []): TrackingUpdate {
  return {
    ...server0.update(sequence, sequence * 500),
    status: "POSITION_AVAILABLE",
    position,
    word_id: wordId,
    last_valid_position: position,
    last_valid_word_id: wordId,
    events: details.map((d) => d.event),
    event_details: details,
  };
}

const kinds = (marks: readonly MistakeMark[]) => marks.map((m) => `${m.kind}@${m.wordId}`);

// ---------------------------------------------------------------------------
// Pure rules
// ---------------------------------------------------------------------------

test("each detailed event becomes a mark on the expected word", () => {
  const marks = marksFromUpdate(confirmedAt(4, 16, "1:5:4", [skip([14], ["1:5:2"])]));
  assert.deepEqual(marks, [
    { kind: "skipped", position: 14, wordId: "1:5:2", sequence: 4, fromPosition: null, fromWordId: null },
  ]);
  assert.deepEqual(kinds(marksFromUpdate(confirmedAt(5, 12, "1:4:3", [unclear(10, "1:4:1")]))), ["unclear@1:4:1"]);
  const back = marksFromUpdate(confirmedAt(6, 17, "1:6:1", [restart(17, "1:6:1", 19, "1:6:3")]));
  assert.deepEqual(back, [
    { kind: "restart", position: 17, wordId: "1:6:1", sequence: 6, fromPosition: 19, fromWordId: "1:6:3" },
  ]);
});

test("a skip of several words marks each word", () => {
  const marks = marksFromUpdate(confirmedAt(3, 9, "1:3:2", [skip([5, 6, 7], ["1:2:2", "1:2:3", "1:2:4"])]));
  assert.deepEqual(kinds(marks), ["skipped@1:2:2", "skipped@1:2:3", "skipped@1:2:4"]);
});

test("answers that are not POSITION_AVAILABLE never add marks", () => {
  for (const status of ["WAITING", "UNCERTAIN", "OFF_PASSAGE"] as const) {
    const update: TrackingUpdate = {
      ...confirmedAt(3, 9, "1:3:2", [skip([5], ["1:2:2"])]),
      status,
      position: null,
      word_id: null,
    };
    assert.deepEqual(marksFromUpdate(update), []);
  }
});

test("answers without details (older servers) add nothing", () => {
  const update = confirmedAt(3, 9, "1:3:2");
  delete update.event_details;
  assert.deepEqual(marksFromUpdate(update), []);
});

test("malformed details are ignored, never guessed at", () => {
  const events = ["SKIP_DETECTED", "LOW_MATCH_WORD", "RESTART", "AMBIGUITY_RESOLVED"];
  const bad: unknown[] = [
    null,
    "SKIP_DETECTED",
    { ...skip([5], ["1:2:2"]), event: "AMBIGUITY_RESOLVED" },
    skip([], []),
    skip([5, 6], ["1:2:2"]),
    skip([6, 5], ["1:2:3", "1:2:2"]),
    skip([5, 5], ["1:2:2", "1:2:2"]),
    skip([-1], ["1:2:2"]),
    skip([1.5], ["1:2:2"]),
    skip([5], ["not-an-id"]),
    { ...skip([5], ["1:2:2"]), from_position: 3, from_word_id: "1:1:4" },
    { ...restart(4, "1:1:5", 9, "1:3:2"), from_position: null },
    restart(9, "1:3:2", 4, "1:1:5"), // a restart that goes forward
    { ...restart(4, "1:1:5", 9, "1:3:2"), positions: [3, 4], word_ids: ["1:1:4", "1:1:5"] },
  ];
  for (const detail of bad) assert.equal(validDetail(detail, events), null, JSON.stringify(detail));
  // A detail whose event is not listed in `events` is ignored too.
  assert.equal(validDetail(skip([5], ["1:2:2"]), ["LOW_MATCH_WORD"]), null);
  assert.ok(validDetail(skip([5], ["1:2:2"]), events));
});

test("a late, repeated or out-of-order answer adds no mark", () => {
  const first = nextMarks([], null, confirmedAt(5, 16, "1:5:4", [skip([14], ["1:5:2"])]));
  assert.deepEqual(kinds(first), ["skipped@1:5:2"]);
  // Current confirmed position came from chunk 5: answers for chunks <= 5 are stale.
  const late = confirmedAt(4, 12, "1:4:3", [unclear(10, "1:4:1")]);
  assert.equal(nextMarks(first, 5, late), first);
  const repeated = confirmedAt(5, 16, "1:5:4", [skip([14], ["1:5:2"])]);
  assert.equal(nextMarks(first, 5, repeated), first);
});

test("the same word is never marked twice for the same reason", () => {
  const a = nextMarks([], null, confirmedAt(2, 16, "1:5:4", [skip([14], ["1:5:2"])]));
  const b = nextMarks(a, 2, confirmedAt(3, 17, "1:6:1", [skip([14], ["1:5:2"])]));
  assert.deepEqual(kinds(b), ["skipped@1:5:2"]);
});

test("a restart clears marks from the restart word onwards and keeps earlier ones", () => {
  let marks = nextMarks([], null, confirmedAt(2, 12, "1:4:3", [unclear(10, "1:4:1")]));
  marks = nextMarks(marks, 2, confirmedAt(3, 16, "1:5:4", [skip([14], ["1:5:2"])]));
  marks = nextMarks(marks, 3, confirmedAt(4, 13, "1:5:1", [restart(13, "1:5:1", 16, "1:5:4")]));
  assert.deepEqual(kinds(marks), ["unclear@1:4:1", "restart@1:5:1"]);
});

test("marks are capped, oldest first", () => {
  let marks: readonly MistakeMark[] = [];
  for (let i = 0; i < MAX_MARKS + 10; i += 1) {
    marks = nextMarks(marks, i === 0 ? null : i - 1, confirmedAt(i, i + 1, `2:${i + 1}:2`, [skip([i], [`2:${i + 1}:1`])]));
  }
  assert.equal(marks.length, MAX_MARKS);
  assert.equal(marks[0].position, 10);
});

test("marksByPosition groups kinds per word", () => {
  const marks: MistakeMark[] = [
    { kind: "skipped", position: 3, wordId: "1:1:4", sequence: 1, fromPosition: null, fromWordId: null },
    { kind: "unclear", position: 3, wordId: "1:1:4", sequence: 2, fromPosition: null, fromWordId: null },
  ];
  assert.deepEqual(marksByPosition(marks).get(3)?.map((m) => m.kind), ["skipped", "unclear"]);
});

// ---------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------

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

function plan(server: FakeRecitationServer, steps: Record<number, Partial<TrackingUpdate>>): void {
  server.tracking = (seq) =>
    steps[seq] ?? { status: "WAITING", position: null, word_id: null, events: [], event_details: [] };
}

function at(position: number, wordId: string, details: TrackingEventDetail[] = []): Partial<TrackingUpdate> {
  return {
    status: "POSITION_AVAILABLE",
    position,
    word_id: wordId,
    last_valid_position: position,
    last_valid_word_id: wordId,
    events: details.map((d) => d.event),
    event_details: details,
  };
}

test("the controller collects marks only from accepted confirmations", async () => {
  const { env, server, controller } = setup();
  plan(server, {
    0: at(12, "1:4:3", [unclear(10, "1:4:1")]),
    1: { status: "UNCERTAIN", position: null, word_id: null, last_valid_position: 12, last_valid_word_id: "1:4:3", uncertainty_reason: "LOW_CONFIDENCE", events: [], event_details: [] },
    2: at(16, "1:5:4", [skip([14], ["1:5:2"])]),
  });
  await controller.start(FATIHA);
  assert.deepEqual(controller.snapshot.mistakes, []);
  await chunks(env, controller, 3);
  assert.deepEqual(kinds(controller.snapshot.mistakes), ["unclear@1:4:1", "skipped@1:5:2"]);
  assert.equal(controller.snapshot.confirmed?.wordId, "1:5:4");
  await controller.stop();
});

test("rejected chunks and failures add no marks and keep existing ones", async () => {
  const { env, server, controller } = setup();
  plan(server, { 0: at(16, "1:5:4", [skip([14], ["1:5:2"])]) });
  server.script = (r) => {
    if (r.kind === "audio" && r.headers["X-Sequence-Number"] === "1") {
      const consumed = server.consume();
      return {
        status: 503,
        body: errorBody("PROVIDER_UNAVAILABLE", "down", {
          sequence_number: consumed,
          status: "PROCESSING_ERROR",
          last_valid_position: 16,
          last_valid_word_id: "1:5:4",
        }),
      };
    }
    return undefined;
  };
  await controller.start(FATIHA);
  await chunks(env, controller, 2);
  assert.deepEqual(kinds(controller.snapshot.mistakes), ["skipped@1:5:2"]);
  assert.equal(controller.snapshot.counts.rejected, 1);
  await controller.stop();
});

test("a duplicate answer after a lost response adds no mark", async () => {
  const { env, server, controller } = setup();
  plan(server, {
    0: at(12, "1:4:3", [unclear(10, "1:4:1")]),
    1: at(16, "1:5:4", [skip([14], ["1:5:2"])]),
  });
  let lost = false;
  server.script = (r) => {
    if (r.kind === "audio" && r.headers["X-Sequence-Number"] === "1" && !lost) {
      lost = true;
      return "lose-response"; // processed, answer lost; the retry gets DUPLICATE_SEQUENCE
    }
    return undefined;
  };
  await controller.start(FATIHA);
  await chunks(env, controller, 2);
  // The lost answer's skip is never assumed.
  assert.deepEqual(kinds(controller.snapshot.mistakes), ["unclear@1:4:1"]);
  await controller.stop();
});

test("a new session starts with no marks, and marks never show on another passage", async () => {
  const { env, server, controller } = setup();
  plan(server, { 0: at(16, "1:5:4", [skip([14], ["1:5:2"])]) });
  await controller.start(FATIHA);
  await chunks(env, controller, 1);
  assert.equal(trackingSummary(controller.snapshot, FATIHA)?.mistakes?.length, 1);
  // The reader switched passage: nothing from this session is shown there.
  assert.equal(trackingSummary(controller.snapshot, "78:1-114:6"), null);
  // A retired session (same passage chosen again) shows nothing either.
  const sid = controller.snapshot.session?.session_id ?? null;
  assert.equal(trackingSummary(controller.snapshot, FATIHA, sid), null);
  await controller.stop();
  plan(server, {});
  await controller.start(FATIHA);
  assert.deepEqual(controller.snapshot.mistakes, []);
  assert.deepEqual(trackingSummary(controller.snapshot, FATIHA)?.mistakes ?? [], []);
  await controller.stop();
});

test("pause keeps marks; stop keeps them visible only as the ended session's record", async () => {
  const { env, server, controller } = setup();
  plan(server, { 0: at(16, "1:5:4", [skip([14], ["1:5:2"])]) });
  await controller.start(FATIHA);
  await chunks(env, controller, 1);
  controller.pause();
  await settle();
  await controller.idle();
  assert.deepEqual(kinds(controller.snapshot.mistakes), ["skipped@1:5:2"]);
  await controller.stop();
  const summary = trackingSummary(controller.snapshot, FATIHA);
  assert.equal(summary?.highlight?.mode, "ended");
  assert.deepEqual(kinds(summary?.mistakes ?? []), ["skipped@1:5:2"]);
});

// -- D-060: raw letters heard, attached to marks as context ---------------------------------

import { HEARD_CONTEXT, nextHeard } from "./mistakeMarks.ts";

test("nextHeard keeps a rolling window of raw letters and ignores empty answers", () => {
  const base = { heard_letters: null } as unknown as Parameters<typeof nextHeard>[1];
  assert.equal(nextHeard("", { ...base, heard_letters: "qul huwa" }), "qul huwa");
  assert.equal(nextHeard("qul huwa", { ...base, heard_letters: "" }), "qul huwa");
  assert.equal(nextHeard("qul huwa", base), "qul huwa");
  let h = "";
  for (let i = 0; i < 40; i += 1) h = nextHeard(h, { ...base, heard_letters: "allah ahad" });
  assert.ok(h.length <= HEARD_CONTEXT);
  assert.ok(!h.startsWith(" "));
});
