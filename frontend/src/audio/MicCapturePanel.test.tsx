import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { FakeEnvironment } from "../test-support/fakeAudio.ts";
import type { MicState } from "./micCapture.ts";
import MicCapturePanel, { emptySummary, micControls, MicCaptureView, type MicSummary } from "./MicCapturePanel.tsx";
import { MicError } from "./micErrors.ts";

const noop = () => {};

function render(state: MicState, error: MicError | null = null, summary: MicSummary = emptySummary): string {
  return renderToStaticMarkup(
    <MicCaptureView
      state={state}
      error={error}
      summary={summary}
      onStart={noop}
      onPause={noop}
      onResume={noop}
      onStop={noop}
    />,
  );
}

test("buttons offered in each state", () => {
  assert.deepEqual(micControls("idle"), { start: true, pause: false, resume: false, stop: false });
  assert.deepEqual(micControls("requesting"), { start: false, pause: false, resume: false, stop: true });
  assert.deepEqual(micControls("recording"), { start: false, pause: true, resume: false, stop: true });
  assert.deepEqual(micControls("paused"), { start: false, pause: false, resume: true, stop: true });
  assert.deepEqual(micControls("resuming"), { start: false, pause: false, resume: false, stop: true });
  assert.deepEqual(micControls("error"), { start: true, pause: false, resume: false, stop: false });
});

test("idle shows only Start and says nothing is saved or sent", () => {
  const html = render("idle");
  assert.match(html, /Start microphone/);
  assert.doesNotMatch(html, />Pause</);
  assert.doesNotMatch(html, />Stop</);
  assert.match(html, /Microphone off/);
  assert.match(html, /Nothing is saved or sent/);
});

test("requesting, recording and paused states", () => {
  assert.match(render("requesting"), /Waiting for microphone permission/);
  const recording = render("recording", null, { chunks: 3, capturedSeconds: 1.5, nativeSampleRate: 48000 });
  assert.match(recording, />Pause</);
  assert.match(recording, />Stop</);
  assert.match(recording, /3 chunks · 1\.5 s captured · device rate 48000 Hz → 16000 Hz/);
  const paused = render("paused");
  assert.match(paused, />Resume</);
  assert.match(paused, /the microphone is off/);
  assert.doesNotMatch(paused, /role="alert"/);
  const resuming = render("resuming");
  assert.match(resuming, /Reopening the microphone/);
  assert.match(resuming, />Stop</);
  assert.doesNotMatch(resuming, />Resume</);
});

test("a failed resume shows its error while paused, with a retry and Stop", () => {
  const error = new MicError("PERMISSION_DENIED");
  const html = render("paused", error);
  assert.match(html, /role="alert"/);
  assert.match(html, /Microphone access was blocked/);
  assert.match(html, />Try resuming again</);
  assert.match(html, />Stop</);
  assert.doesNotMatch(html, /Start microphone/);
});

test("errors show a clear message and a retry button", () => {
  for (const code of ["PERMISSION_DENIED", "NO_MICROPHONE", "UNSUPPORTED", "DEVICE_DISCONNECTED"] as const) {
    const error = new MicError(code, "technical detail");
    const html = render("error", error);
    assert.match(html, /role="alert"/);
    assert.ok(html.includes(error.userMessage.replace(/'/g, "&#x27;")), code);
    assert.doesNotMatch(html, /technical detail/);
    assert.match(html, /Try again/);
  }
});

test("rendering the panel does not create an audio environment or ask for the microphone", () => {
  let created = 0;
  const env = new FakeEnvironment();
  const html = renderToStaticMarkup(
    <MicCapturePanel
      createEnvironment={() => {
        created++;
        return env;
      }}
    />,
  );
  assert.match(html, /Start microphone/);
  assert.equal(created, 0);
  assert.equal(env.requests, 0);
});
