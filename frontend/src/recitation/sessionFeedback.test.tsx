import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import type { TajweedReport, TajweedResult, TrackingUpdate } from "../api/contracts.ts";
import { getTajweed } from "../api/recitationClient.ts";
import { FakeEnvironment, settle, sine } from "../test-support/fakeAudio.ts";
import { FakeRecitationServer } from "../test-support/fakeRecitationServer.ts";
import {
  emptyStats,
  initialSnapshot,
  RecitationController,
  TAJWEED_FETCH_FAILED,
  type RecitationSnapshot,
  type TajweedState,
} from "./recitationController.ts";
import { RecitationView } from "./RecitationPanel.tsx";
import { formatDuration, SessionSummary } from "./SessionSummary.tsx";
import { OUTCOME_LABELS, TajweedPanel, wordLabel } from "./TajweedPanel.tsx";

const RATE = 48000;

function result(outcome: TajweedResult["outcome"], extra: Partial<TajweedResult> = {}): TajweedResult {
  return {
    word_id: "78:1:6",
    rule: "MADD_MUTTASIL",
    rule_name: "Madd muttasil (connected madd)",
    outcome,
    measured_counts: outcome === "POSSIBLE_ISSUE" ? 2.1 : 4.3,
    required_counts: 4,
    evidence: "Measured about 2.1 counts; this rule needs 4.",
    guidance: "Hold the long vowel before the hamza for 4 to 5 counts.",
    validated: false,
    ...extra,
  };
}

function report(patch: Partial<TajweedReport> = {}): TajweedReport {
  return {
    session_id: "s",
    available: true,
    reason: null,
    results: [],
    rules_assessed: ["MADD_MUTTASIL", "MADD_LAZIM"],
    rules_not_assessed: { QALQALAH: "measured only; no validated decision rule" },
    ...patch,
  };
}

const panel = (state: TajweedState, testMode = false) =>
  renderToStaticMarkup(<TajweedPanel state={state} testMode={testMode} />);

// -- Tajweed panel ----------------------------------------------------------------------

test("TEST MODE: the Tajweed check says not assessed and shows no result", () => {
  const html = panel({ kind: "none" }, true);
  assert.match(html, /Not assessed: TEST MODE does not listen/);
  assert.doesNotMatch(html, /Possible issue|No issue detected/);
});

test("an unavailable report shows its reason and the rules not assessed", () => {
  const html = panel({ kind: "ok", report: report({ available: false, reason: "needs real recognition" }) });
  assert.match(html, /Not assessed\.<\/strong> needs real recognition/);
  assert.match(html, /qalqalah: measured only/);
  assert.doesNotMatch(html, /tajweed-result /);
});

test("a load failure is never shown as an assessment", () => {
  const html = panel({ kind: "error", message: TAJWEED_FETCH_FAILED });
  assert.match(html, /could not be loaded/);
  assert.match(html, /No assessment is shown/);
  assert.doesNotMatch(html, /No issue detected/);
});

test("results show rule, word, outcome, counts and guidance only for a possible issue", () => {
  const html = panel({
    kind: "ok",
    report: report({ results: [result("POSSIBLE_ISSUE"), result("NO_ISSUE_DETECTED", { word_id: "78:14:4" })] }),
  });
  assert.match(html, /Madd muttasil/);
  assert.match(html, /Surah 78, Ayah 1, word 6/);
  assert.match(html, new RegExp(OUTCOME_LABELS.POSSIBLE_ISSUE));
  assert.match(html, /No issue detected within this check/);
  assert.equal((html.match(/counts measured/g) ?? []).length, 1); // only the possible issue shows counts
  assert.equal((html.match(/Guidance:/g) ?? []).length, 1);
  assert.match(html, /Not validated by qualified Tajweed teachers/);
  assert.doesNotMatch(html, /correct recitation|Tajweed-correct|\d+%/);
});

test("uncertain results are labelled as not enough evidence", () => {
  const html = panel({ kind: "ok", report: report({ results: [result("UNCERTAIN", { measured_counts: null })] }) });
  assert.match(html, /Uncertain: not enough audio evidence/);
  assert.doesNotMatch(html, /counts measured/);
});

test("word labels", () => {
  assert.equal(wordLabel("114:6:3"), "Surah 114, Ayah 6, word 3");
  assert.equal(wordLabel("odd"), "odd");
});

// -- session summary --------------------------------------------------------------------

test("the summary counts answers and never shows percentages or scores", () => {
  const html = renderToStaticMarkup(
    <SessionSummary
      stats={{
        ...emptyStats("1:1-1:7"),
        statusCounts: { POSITION_AVAILABLE: 5, UNCERTAIN: 3, OFF_PASSAGE: 1 },
        trackedPositions: [0, 1, 2, 3, 4],
        audioSeconds: 65.2,
        ended: true,
      }}
      mistakes={[
        { kind: "skipped", position: 6, wordId: "1:5:2", sequence: 4 } as never,
        { kind: "restart", position: 7, wordId: "1:6:1", sequence: 5 } as never,
      ]}
      tajweed={{ kind: "ok", report: report({ results: [result("POSSIBLE_ISSUE"), result("UNCERTAIN")] }) }}
      testMode={false}
    />,
  );
  assert.match(html, /1:1-1:7/);
  assert.match(html, /1 min 5 s/);
  assert.match(html, /<dd>5<\/dd>/); // words tracked
  assert.match(html, /<dd>3<\/dd>/); // uncertain
  assert.match(html, /2 \(not heard 1, unclear match 0, went back 1\)/);
  assert.match(html, /possible issues 1, no issue detected 0, uncertain 1/);
  assert.doesNotMatch(html, /%|score|accuracy/i);
});

test("TEST MODE summary says the figures come from a script", () => {
  const html = renderToStaticMarkup(
    <SessionSummary stats={emptyStats("1:1-1:7")} mistakes={[]} tajweed={{ kind: "none" }} testMode />,
  );
  assert.match(html, /TEST MODE: these figures come from a prepared script/);
  assert.match(html, /not assessed/);
});

test("durations", () => {
  assert.equal(formatDuration(0), "0 s");
  assert.equal(formatDuration(59.6), "1 min 0 s");
});

// -- live details in the panel ------------------------------------------------------------

test("live details: mode, microphone, recorded time and current word", () => {
  const session = {
    session_id: "s",
    passage_id: "1:1-1:7",
    state: "ACTIVE",
    latest_status: "WAITING",
    last_valid_position: null,
    last_valid_word_id: null,
    provider: { provider_id: "scripted", kind: "SCRIPTED", version: "1", disclosure_label: "TEST MODE" },
  } as unknown as RecitationSnapshot["session"];
  const html = renderToStaticMarkup(
    <RecitationView
      snapshot={{
        ...initialSnapshot,
        phase: "recording",
        session,
        confirmed: { position: 3, wordId: "1:2:1", sequence: 2 },
        stats: { ...emptyStats("1:1-1:7"), audioSeconds: 12 },
      }}
      passageId="1:1-1:7"
      onStart={() => {}}
      onPause={() => {}}
      onResume={() => {}}
      onStop={() => {}}
    />,
  );
  assert.match(html, /TEST MODE \(scripted, not speech recognition\)/);
  assert.match(html, /<dt>Microphone<\/dt><dd>On<\/dd>/);
  assert.match(html, /12 s/);
  assert.match(html, /Surah 1, Ayah 2, word 1/);
  assert.match(html, /Tajweed check/);
  assert.doesNotMatch(html, /Session summary/); // only after Stop
});

// -- controller -------------------------------------------------------------------------

function setup() {
  const env = new FakeEnvironment({ sampleRate: RATE });
  const server = new FakeRecitationServer();
  const controller = new RecitationController(() => env, server.fetch, () => {}, {
    retryDelaysMs: [0, 0],
    sleep: async () => {},
  });
  return { env, server, controller };
}

const at = (position: number, wordId: string): Partial<TrackingUpdate> => ({
  status: "POSITION_AVAILABLE",
  position,
  word_id: wordId,
  last_valid_position: position,
  last_valid_word_id: wordId,
});

test("the controller counts statuses, tracked words and audio, then loads the report after Stop", async () => {
  const { env, server, controller } = setup();
  server.tracking = (seq) => (seq === 0 ? at(0, "1:1:1") : seq === 1 ? at(1, "1:1:2") : { status: "UNCERTAIN" });
  await controller.start("1:1-1:7");
  env.feed([sine(220, RATE, Math.round(2 * RATE), 0.3)], 480);
  await controller.stop();
  await settle();
  const snap = controller.snapshot;
  assert.deepEqual(snap.stats.trackedPositions, [0, 1]);
  assert.equal(snap.stats.statusCounts.POSITION_AVAILABLE, 2);
  assert.ok((snap.stats.statusCounts.UNCERTAIN ?? 0) >= 1);
  assert.ok(Math.abs(snap.stats.audioSeconds - 2) < 0.6);
  assert.equal(snap.stats.ended, true);
  assert.equal(snap.tajweed.kind, "ok");
  assert.equal(snap.tajweed.kind === "ok" && snap.tajweed.report.available, false);
});

test("a new session starts with clean stats and no old Tajweed report", async () => {
  const { env, controller } = setup();
  await controller.start("1:1-1:7");
  env.feed([sine(220, RATE, RATE, 0.3)], 480);
  await controller.stop();
  await settle();
  await controller.start("1:1-1:7");
  assert.equal(controller.snapshot.stats.audioSeconds, 0);
  assert.deepEqual(controller.snapshot.stats.trackedPositions, []);
  assert.equal(controller.snapshot.tajweed.kind, "none");
  await controller.stop();
});

test("a report that claims validation is rejected by the client", async () => {
  const fetchImpl = async () =>
    new Response(JSON.stringify(report({ results: [{ ...result("NO_ISSUE_DETECTED"), validated: true as never }] })), {
      status: 200,
    });
  const outcome = await getTajweed(fetchImpl, "s");
  assert.equal(outcome.kind, "bad-response");
});
