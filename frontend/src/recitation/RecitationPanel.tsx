// Recitation session panel (Implementation Phase 1, A6).
//
// Starts a server session for the selected passage, streams microphone chunks to
// it and shows what the server confirmed. Counts come from server answers, never
// from what was merely sent.
//
// A7: also shows the last word position the server confirmed and what the
// latest status means. The position moves only on POSITION_AVAILABLE. With the
// scripted provider a TEST MODE banner says plainly that nothing is being
// recognised. A8: snapshots are passed up (onSnapshot) for the reader's highlight.

import { useCallback, useEffect, useRef, useState } from "react";

import type { PassageId, TrackingStatus, UncertaintyReason } from "../api/contracts.ts";
import type { HttpFetch } from "../api/recitationClient.ts";
import { createBrowserAudioEnvironment } from "../audio/browserAudio.ts";
import type { AudioEnvironment } from "../audio/micCapture.ts";
import {
  initialSnapshot,
  RecitationController,
  type RecitationOptions,
  type RecitationPhase,
  type RecitationSnapshot,
} from "./recitationController.ts";
import { SessionSummary, formatDuration } from "./SessionSummary.tsx";
import { TajweedPanel, wordLabel } from "./TajweedPanel.tsx";

const browserFetch: HttpFetch = (input, init) => fetch(input, init);

const PHASE_LABELS: Record<RecitationPhase, string> = {
  idle: "Not recording",
  starting: "Starting a session…",
  recording: "Listening",
  paused: "Paused: the microphone is off",
  resuming: "Reopening the microphone…",
  stopping: "Sending the last audio and ending the session…",
  failed: "Stopped",
};

/** What each status means for the user. Only POSITION_AVAILABLE moves the confirmed word. */
export const STATUS_EXPLANATIONS: Record<TrackingStatus, string> = {
  WAITING: "Waiting for enough recitation to place a word.",
  POSITION_AVAILABLE: "A new word position was confirmed.",
  UNCERTAIN: "Not sure of the position yet: the last confirmed word is kept.",
  PAUSED: "Paused: the last confirmed word is kept.",
  OFF_PASSAGE: "What was heard does not match this passage: the last confirmed word is kept.",
  INVALID_AUDIO: "The last audio chunk could not be used: the last confirmed word is kept.",
  PROCESSING_ERROR: "The server could not process the last chunk: the last confirmed word is kept.",
};

/** Why a chunk was UNCERTAIN, in the learner's terms (the reason the server reported). */
export const UNCERTAINTY_EXPLANATIONS: Record<UncertaintyReason, string> = {
  NO_CANDIDATE: "Reason: what was heard did not match a place in this passage.",
  LOW_CONFIDENCE: "Reason: not enough clear words heard yet to be sure.",
  LOW_MARGIN: "Reason: two places in the passage fit about equally well.",
  IDENTICAL_AYAH_UNRESOLVED:
    "Reason: this Ayah appears more than once in the passage; waiting for the next words to tell which one.",
};

export function uncertaintyExplanation(
  status: TrackingStatus | null,
  reason: UncertaintyReason | null | undefined,
): string | null {
  if (status !== "UNCERTAIN" || !reason) return null;
  return UNCERTAINTY_EXPLANATIONS[reason] ?? null;
}

export interface RecitationButtons {
  start: boolean;
  pause: boolean;
  resume: boolean;
  stop: boolean;
}

export function recitationButtons(phase: RecitationPhase, hasPassage: boolean): RecitationButtons {
  return {
    start: hasPassage && (phase === "idle" || phase === "failed"),
    pause: phase === "recording",
    resume: phase === "paused",
    stop: phase === "starting" || phase === "recording" || phase === "paused" || phase === "resuming",
  };
}

export interface RecitationViewProps {
  snapshot: RecitationSnapshot;
  passageId: PassageId | null;
  onStart(): void;
  onPause(): void;
  onResume(): void;
  onStop(): void;
}

export function RecitationView({ snapshot, passageId, onStart, onPause, onResume, onStop }: RecitationViewProps) {
  const {
    phase,
    session,
    lastUpdate,
    lastRejection,
    counts,
    failure,
    micError,
    notice,
    confirmed,
    latestStatus,
    reconnecting,
    stats,
    tajweed,
    mistakes,
  } = snapshot;
  const buttons = recitationButtons(phase, passageId !== null);
  const disclosure = session?.provider.disclosure_label ?? null;
  const testMode = session?.provider.kind === "SCRIPTED";
  return (
    <section className="recitation-panel" aria-labelledby="recitation-panel-title">
      <h2 id="recitation-panel-title">Recitation session</h2>
      <p className="recitation-note">
        Your microphone audio is processed locally in memory and is
        never saved. The last confirmed word is highlighted in the Quran text below.
      </p>
      {passageId === null ? (
        <p className="recitation-hint">Select a passage below first.</p>
      ) : (
        <p className="recitation-hint">Passage {passageId}</p>
      )}
      {testMode ? (
        <div className="recitation-test-mode" role="note" aria-label="Test mode">
          <strong>{disclosure}</strong>
          <p>
            The server is replaying a prepared test script for development. It does not listen to or recognise your
            recitation, so the positions below say nothing about how you recited.
          </p>
        </div>
      ) : null}
      <p className={`recitation-state recitation-state-${phase}`} role="status" aria-live="polite">
        {PHASE_LABELS[phase]}
      </p>
      {failure ? (
        <p className="recitation-error" role="alert">
          {failure.message}
        </p>
      ) : null}
      {micError && !failure ? (
        <p className="recitation-error" role="alert">
          {micError.userMessage}
        </p>
      ) : null}
      {reconnecting && !failure ? (
        <p className="recitation-reconnecting" role="status" aria-live="polite">
          {RECONNECTING_MESSAGE}
        </p>
      ) : null}
      {notice ? <p className="recitation-notice">{notice}</p> : null}
      <div className="recitation-buttons">
        {buttons.start ? (
          <button type="button" onClick={onStart}>
            {phase === "failed" ? "Start a new session" : "Start recitation"}
          </button>
        ) : null}
        {buttons.pause ? (
          <button type="button" onClick={onPause}>
            Pause
          </button>
        ) : null}
        {buttons.resume ? (
          <button type="button" onClick={onResume}>
            {micError ? "Try resuming again" : "Resume"}
          </button>
        ) : null}
        {buttons.stop ? (
          <button type="button" onClick={onStop}>
            Stop
          </button>
        ) : null}
      </div>
      {latestStatus ? <p className="recitation-status-explanation">{STATUS_EXPLANATIONS[latestStatus]}</p> : null}
      <details className="signal-details"><summary>Connection details</summary>
      <dl className="recitation-counts">
        <div>
          <dt>Captured</dt>
          <dd>{counts.captured}</dd>
        </div>
        <div>
          <dt>Confirmed by server</dt>
          <dd>{counts.confirmed}</dd>
        </div>
        <div>
          <dt>Rejected by server</dt>
          <dd>{counts.rejected}</dd>
        </div>
        <div>
          <dt>Waiting for server</dt>
          <dd>{counts.pending}</dd>
        </div>
        <div>
          <dt>Not confirmed</dt>
          <dd>{counts.unconfirmed}</dd>
        </div>
      </dl>
      {session ? (
        <dl className="recitation-live" aria-label="Live recitation details">
          <div>
            <dt>Recognition mode</dt>
            <dd>{testMode ? "TEST MODE (scripted, not speech recognition)" : (session.provider.provider_id==="ctc-baseline" ? "Arabic speech recognition. Word positions can be inaccurate." : disclosure ?? session.provider.kind)}</dd>
          </div>
          <div>
            <dt>Microphone</dt>
            <dd>{phase === "recording" ? "On" : phase === "starting" || phase === "resuming" ? "Opening…" : "Off"}</dd>
          </div>
          <div>
            <dt>Audio recorded</dt>
            <dd>{formatDuration(stats.audioSeconds)}</dd>
          </div>
          <div>
            <dt>Current word</dt>
            <dd>{confirmed ? wordLabel(confirmed.wordId) : "none confirmed yet"}</dd>
          </div>
          <div>
            <dt>Server</dt>
            <dd>{reconnecting ? "no answer, retrying" : counts.pending > 0 ? `processing ${counts.pending}` : "up to date"}</dd>
          </div>
        </dl>
      ) : null}
      {session ? (
        <div className="recitation-position">
          <p className="recitation-confirmed">
            {confirmed
              ? `Last confirmed word: ${confirmed.wordId} (passage position ${confirmed.position})`
              : "No word position confirmed yet."}
          </p>
          {latestStatus ? <p className="recitation-status-explanation">{STATUS_EXPLANATIONS[latestStatus]}</p> : null}
          {uncertaintyExplanation(latestStatus, lastUpdate?.uncertainty_reason) ? (
            <p className="recitation-status-explanation">
              {uncertaintyExplanation(latestStatus, lastUpdate?.uncertainty_reason)}
            </p>
          ) : null}
        </div>
      ) : null}
      {lastUpdate ? (
        <p className="recitation-latest">
          Latest server status: {lastUpdate.status} (chunk {lastUpdate.sequence_number})
        </p>
      ) : null}
      {lastRejection ? (
        <p className="recitation-latest">
          Last rejected chunk {lastRejection.sequence}: {lastRejection.message} ({lastRejection.errorCode})
        </p>
      ) : null}
      </details>
      {testMode || (tajweed.kind==="ok" && tajweed.report.available) ? <TajweedPanel state={tajweed} testMode={testMode}/> : null}
      {session && stats.ended && (phase === "idle" || phase === "failed") ? (
        <SessionSummary stats={stats} mistakes={mistakes} tajweed={tajweed} testMode={testMode} />
      ) : null}
    </section>
  );
}

/** A10: a connection problem is not a recognition problem; say which it is. */
export const RECONNECTING_MESSAGE =
  "Connection problem: no answer from the server, retrying… (a network issue, not speech recognition)";

export interface RecitationPanelProps {
  /** The passage currently displayed by the reader, or null. */
  passageId: PassageId | null;
  resumePosition?: number;
  fetchImpl?: HttpFetch;
  createEnvironment?: () => AudioEnvironment;
  options?: RecitationOptions;
  /** A8: every snapshot is passed up so the reader can show the confirmed word. */
  onSnapshot?: (snapshot: RecitationSnapshot) => void;
}

export default function RecitationPanel({
  passageId,
  resumePosition,
  fetchImpl = browserFetch,
  createEnvironment = createBrowserAudioEnvironment,
  options,
  onSnapshot,
}: RecitationPanelProps) {
  const [snapshot, setSnapshot] = useState<RecitationSnapshot>(initialSnapshot);
  useEffect(() => {
    onSnapshot?.(snapshot);
  }, [snapshot, onSnapshot]);
  const controllerRef = useRef<RecitationController | null>(null);

  const controller = useCallback((): RecitationController => {
    if (!controllerRef.current) {
      controllerRef.current = new RecitationController(createEnvironment, fetchImpl, setSnapshot, { ...options, requireReal: true });
    }
    return controllerRef.current;
  }, [createEnvironment, fetchImpl, options]);

  // A session belongs to one passage: changing the passage ends it.
  useEffect(() => {
    void controllerRef.current?.stop();
  }, [passageId]);

  useEffect(
    () => () => {
      controllerRef.current?.dispose();
      controllerRef.current = null;
    },
    [],
  );

  return (
    <RecitationView
      snapshot={snapshot}
      passageId={passageId}
      onStart={() => {
        if (passageId !== null) void controller().start(passageId, resumePosition);
      }}
      onPause={() => controllerRef.current?.pause()}
      onResume={() => controllerRef.current?.resume()}
      onStop={() => void controllerRef.current?.stop()}
    />
  );
}
