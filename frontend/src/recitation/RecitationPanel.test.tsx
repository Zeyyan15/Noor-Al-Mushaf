import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { MicError } from "../audio/micErrors.ts";
import { FakeEnvironment } from "../test-support/fakeAudio.ts";
import { FakeRecitationServer } from "../test-support/fakeRecitationServer.ts";
import { initialSnapshot, SERVER_BUSY_MESSAGE, type RecitationSnapshot } from "./recitationController.ts";
import { UNCERTAINTY_REASONS } from "../api/contracts.ts";
import RecitationPanel, {
  recitationButtons,
  RecitationView,
  STATUS_EXPLANATIONS,
  UNCERTAINTY_EXPLANATIONS,
  uncertaintyExplanation,
} from "./RecitationPanel.tsx";

const noop = () => {};

function render(patch: Partial<RecitationSnapshot>, passageId: string | null = "1:1-1:7"): string {
  return renderToStaticMarkup(
    <RecitationView
      snapshot={{ ...initialSnapshot, ...patch }}
      passageId={passageId}
      onStart={noop}
      onPause={noop}
      onResume={noop}
      onStop={noop}
    />,
  );
}

test("buttons offered in each phase", () => {
  assert.deepEqual(recitationButtons("idle", true), { start: true, pause: false, resume: false, stop: false });
  assert.deepEqual(recitationButtons("idle", false), { start: false, pause: false, resume: false, stop: false });
  assert.deepEqual(recitationButtons("starting", true), { start: false, pause: false, resume: false, stop: true });
  assert.deepEqual(recitationButtons("recording", true), { start: false, pause: true, resume: false, stop: true });
  assert.deepEqual(recitationButtons("paused", true), { start: false, pause: false, resume: true, stop: true });
  assert.deepEqual(recitationButtons("resuming", true), { start: false, pause: false, resume: false, stop: true });
  assert.deepEqual(recitationButtons("stopping", true), { start: false, pause: false, resume: false, stop: false });
  assert.deepEqual(recitationButtons("failed", true), { start: true, pause: false, resume: false, stop: false });
});

test("without a passage the user is told to select one and cannot start", () => {
  const html = render({}, null);
  assert.match(html, /Select a passage below first/);
  assert.doesNotMatch(html, /Start recitation/);
});

test("idle view: privacy note, start button, zero counts", () => {
  const html = render({});
  assert.match(html, /never saved/);
  assert.match(html, /Start recitation/);
  assert.match(html, /Confirmed by server<\/dt><dd>0</);
  assert.doesNotMatch(html, /Latest server status/);
});

test("counts are shown exactly as the controller reports them", () => {
  const html = render({
    phase: "recording",
    counts: { captured: 9, confirmed: 6, rejected: 1, pending: 1, unconfirmed: 1 },
  });
  assert.match(html, /Captured<\/dt><dd>9</);
  assert.match(html, /Confirmed by server<\/dt><dd>6</);
  assert.match(html, /Rejected by server<\/dt><dd>1</);
  assert.match(html, /Waiting for server<\/dt><dd>1</);
  assert.match(html, /Not confirmed<\/dt><dd>1</);
});

test("the provider disclosure label is displayed when a session has one", () => {
  const server = new FakeRecitationServer();
  const html = render({ phase: "recording", session: server.session() });
  assert.match(html, /TEST MODE: scripted input, not speech recognition/);
});

test("the latest server status and last rejection are shown, never a highlight", () => {
  const server = new FakeRecitationServer();
  const html = render({
    phase: "recording",
    lastUpdate: server.update(4, 2000),
    lastRejection: { sequence: 2, errorCode: "EMPTY_AUDIO", message: "A piece of audio could not be used." },
  });
  assert.match(html, /Latest server status: WAITING \(chunk 4\)/);
  // A10: the short explanation is shown, with the code kept for diagnosis.
  assert.match(html, /Last rejected chunk 2: A piece of audio could not be used\. \(EMPTY_AUDIO\)/);
});

test("A10: a connection retry is shown as a connection problem, not a recognition problem", () => {
  const html = render({ phase: "recording", reconnecting: true });
  assert.match(html, /class="recitation-reconnecting" role="status"/);
  assert.match(html, /Connection problem/);
  assert.match(html, /not speech recognition/);
  assert.doesNotMatch(render({ phase: "recording" }), /recitation-reconnecting/);
  // A failure replaces the retry line: never both at once.
  assert.doesNotMatch(render({ phase: "failed", reconnecting: true, failure: { message: "x", errorCode: null } }), /recitation-reconnecting/);
});

test("failures are shown as alerts with a way to start again", () => {
  const html = render({ phase: "failed", failure: { message: "The connection to the server was lost.", errorCode: null } });
  assert.match(html, /role="alert"[^>]*>The connection to the server was lost\./);
  assert.match(html, /Start a new session/);
});

test("a failed resume keeps the session paused with the microphone message", () => {
  const html = render({ phase: "paused", micError: new MicError("PERMISSION_DENIED") });
  assert.match(html, /Microphone access was blocked/);
  assert.match(html, /Try resuming again/);
});

test("rendering the panel touches neither the server nor the microphone", () => {
  const env = new FakeEnvironment();
  const server = new FakeRecitationServer();
  renderToStaticMarkup(
    <RecitationPanel passageId="1:1-1:7" fetchImpl={server.fetch} createEnvironment={() => env} />,
  );
  assert.equal(server.requests.length, 0);
  assert.equal(env.requests, 0);
});

test("D-035: the busy message is shown as an alert with a way to try again", () => {
  const html = render({ phase: "failed", failure: { message: SERVER_BUSY_MESSAGE, errorCode: "PROVIDER_UNAVAILABLE" } });
  assert.match(html, /role="alert"[^>]*>The server is busy: all recitation sessions are in use\. Please try again in a few minutes\./);
  assert.match(html, /Start a new session/);
  assert.doesNotMatch(html, /No speech recognition/);
});

test("A7: scripted sessions show a prominent TEST MODE banner that disclaims recognition", () => {
  const server = new FakeRecitationServer();
  const html = render({ phase: "recording", session: server.session() });
  assert.match(html, /class="recitation-test-mode" role="note"/);
  assert.match(html, /TEST MODE: scripted input, not speech recognition/);
  assert.match(html, /does not listen to or recognise your recitation/);
  assert.doesNotMatch(html, /\bAI\b|recognised correctly|accuracy/i);
});

test("A7: a non-scripted provider shows its own disclosure and no TEST MODE banner", () => {
  const server = new FakeRecitationServer();
  const base = server.session();
  const session = {
    ...base,
    provider: {
      ...base.provider,
      kind: "TEMPORARY_BASELINE" as const,
      disclosure_label: "Temporary recognition baseline: not validated; positions may be wrong",
    },
  };
  const html = render({ phase: "recording", session });
  assert.doesNotMatch(html, /recitation-test-mode/);
  assert.match(html, /Temporary recognition baseline: not validated/);
});

test("A7: the confirmed word and an explanation of the latest status are shown", () => {
  const server = new FakeRecitationServer();
  const html = render({
    phase: "recording",
    session: server.session(),
    confirmed: { position: 9, wordId: "1:3:2", sequence: 12 },
    latestStatus: "UNCERTAIN",
  });
  assert.match(html, /Last confirmed word: 1:3:2 \(passage position 9\)/);
  assert.match(html, /Not sure of the position yet: the last confirmed word is kept\./);
});

test("A7: before any confirmation the panel says so and shows no position", () => {
  const server = new FakeRecitationServer();
  const html = render({ phase: "recording", session: server.session(), latestStatus: "WAITING" });
  assert.match(html, /No word position confirmed yet\./);
  assert.doesNotMatch(html, /Last confirmed word/);
});

test("A7: every status has an explanation and only POSITION_AVAILABLE claims a new position", () => {
  for (const [status, text] of Object.entries(STATUS_EXPLANATIONS)) {
    if (status === "POSITION_AVAILABLE") assert.match(text, /confirmed/);
    else assert.match(text, /kept|Waiting/);
  }
  assert.equal(Object.keys(STATUS_EXPLANATIONS).length, 7);
});


test("every uncertainty reason has a learner explanation, shown only for UNCERTAIN", () => {
  for (const reason of UNCERTAINTY_REASONS) {
    assert.ok(UNCERTAINTY_EXPLANATIONS[reason].startsWith("Reason:"));
    assert.equal(uncertaintyExplanation("UNCERTAIN", reason), UNCERTAINTY_EXPLANATIONS[reason]);
    assert.equal(uncertaintyExplanation("WAITING", reason), null);
    assert.equal(uncertaintyExplanation("POSITION_AVAILABLE", reason), null);
  }
  assert.equal(uncertaintyExplanation("UNCERTAIN", null), null);
  assert.match(UNCERTAINTY_EXPLANATIONS.IDENTICAL_AYAH_UNRESOLVED, /appears more than once/);
});
