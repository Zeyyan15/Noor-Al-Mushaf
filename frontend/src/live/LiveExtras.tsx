// Live Recitation extras: input level, pipeline stages and the recognition activity log.
// Everything here is read from the recitation snapshot: microphone samples (level)
// and server answers (stages, log). Nothing is estimated or animated for effect.

import type { RecitationSnapshot, ActivityEvent } from "../recitation/recitationController.ts";
import { formatDuration } from "../recitation/SessionSummary.tsx";
import { wordLabel } from "../recitation/TajweedPanel.tsx";

/** Below this the microphone is probably too quiet for recognition. */
export const QUIET_DB = -45;

export function levelPercent(db: number | null): number {
  if (db === null || !Number.isFinite(db)) return 0;
  return Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
}

export function InputLevel({ snapshot }: { snapshot: RecitationSnapshot }) {
  const live = snapshot.phase === "recording";
  const db = live ? snapshot.inputLevelDb : null;
  const quiet = live && db !== null && db < QUIET_DB;
  return (
    <div className="input-level">
      <div className="input-level-head">
        <span>Microphone level</span>
        <span className="input-level-value">
          {live ? (db === null ? "waiting for audio" : Number.isFinite(db) ? `${db.toFixed(0)} dB` : "silent") : "microphone off"}
        </span>
      </div>
      <div
        className={quiet ? "input-level-bar is-quiet" : "input-level-bar"}
        role="meter"
        aria-valuemin={-60}
        aria-valuemax={0}
        aria-valuenow={db !== null && Number.isFinite(db) ? Math.round(db) : -60}
        aria-label="Microphone input level"
      >
        <span style={{ width: `${levelPercent(db)}%` }} />
      </div>
      {quiet ? <p className="input-level-hint">Very quiet. Move closer to the microphone or speak a little louder.</p> : null}
      {snapshot.heard ? (
        <p className="input-level-heard" title="Model heard (raw letters, not checked)">
          <span className="muted small">Live transcript · may change</span>
          <span lang="ar" dir="rtl" className="activity-ar">
            {snapshot.heard}
          </span>
        </p>
      ) : null}
      <p className="input-level-time">Recorded: {formatDuration(snapshot.stats.audioSeconds)} (updated every 0.5 s)</p>
    </div>
  );
}

type StageState = "done" | "active" | "idle";

export function PipelineStages({ snapshot }: { snapshot: RecitationSnapshot }) {
  const { counts, latestStatus, confirmed, phase } = snapshot;
  const recording = phase === "recording";
  const heard = latestStatus === "UNCERTAIN" || latestStatus === "OFF_PASSAGE" || latestStatus === "POSITION_AVAILABLE";
  const stages: { label: string; detail: string; state: StageState }[] = [
    {
      label: "Audio captured",
      detail: `${counts.captured} chunk${counts.captured === 1 ? "" : "s"} of 0.5 s`,
      state: recording ? "active" : counts.captured > 0 ? "done" : "idle",
    },
    {
      label: "Being processed",
      detail: counts.pending > 0 ? `${counts.pending} waiting for the server` : `${counts.confirmed} answered`,
      state: counts.pending > 0 ? "active" : counts.confirmed > 0 ? "done" : "idle",
    },
    {
      label: "Recitation heard",
      detail:
        latestStatus === "WAITING"
          ? "No recitation recognised yet"
          : latestStatus === "UNCERTAIN"
            ? "Heard, but not sure where yet"
            : latestStatus === "OFF_PASSAGE"
              ? "Heard, but it does not match this passage"
              : heard
                ? "Recognised in this passage"
                : "—",
      state: latestStatus === "UNCERTAIN" || latestStatus === "OFF_PASSAGE" ? "active" : heard ? "done" : "idle",
    },
    {
      label: "Word confirmed",
      detail: confirmed ? wordLabel(confirmed.wordId) : "None yet",
      state: latestStatus === "POSITION_AVAILABLE" ? "active" : confirmed ? "done" : "idle",
    },
  ];
  return (
    <ol className="pipeline" aria-label="What is happening to your recitation">
      {stages.map((s) => (
        <li key={s.label} className={`pipeline-stage is-${s.state}`}>
          <span className="pipeline-label">{s.label}</span>
          <span className="pipeline-detail">{s.detail}</span>
        </li>
      ))}
    </ol>
  );
}

const KIND_LABEL: Record<ActivityEvent["kind"], string> = {
  POSITION_AVAILABLE: "Confirmed",
  UNCERTAIN: "Uncertain",
  WAITING: "Waiting",
  OFF_PASSAGE: "Not this passage",
  PAUSED: "Paused",
  INVALID_AUDIO: "Audio problem",
  PROCESSING_ERROR: "Processing problem",
  REJECTED: "Chunk not processed",
};

const REASON_TEXT: Record<string, string> = {
  NO_CANDIDATE: "did not match a place in the passage",
  LOW_CONFIDENCE: "not enough clear words yet",
  LOW_MARGIN: "two places fit about equally well",
  IDENTICAL_AYAH_UNRESOLVED: "this Ayah appears twice; waiting for the next words",
};

export function ActivityLog({
  snapshot,
  wordText,
  onShowWord,
}: {
  snapshot: RecitationSnapshot;
  wordText: (wordId: string) => string | null;
  onShowWord?: (wordId: string) => void;
}) {
  const events = [...snapshot.activity].reverse();
  const confirmedCount = snapshot.stats.trackedPositions.length;
  const uncertain = snapshot.stats.statusCounts.UNCERTAIN ?? 0;
  return (
    <section className="card activity" aria-label="Recognition activity">
      <div className="card-head">
        <h2>Recognition activity</h2>
        <span className="muted small">
          {confirmedCount} word{confirmedCount === 1 ? "" : "s"} confirmed · {uncertain} uncertain answer
          {uncertain === 1 ? "" : "s"}
        </span>
      </div>
      <p className="muted small">
        Each line is an answer from the server. A confirmed word moves the highlight; uncertain answers keep it where
        it was. These are position events, not pronunciation or Tajweed judgements.
      </p>
      {events.length === 0 ? (
        <p className="muted">Nothing yet. Start a session and begin reciting.</p>
      ) : (
        <ol className="activity-list">
          {events.map((e) => {
            const text = e.wordId ? wordText(e.wordId) : null;
            return (
              <li key={`${e.sequence}-${e.kind}`} className={`activity-item activity-${e.kind.toLowerCase()}`}>
                <span className="activity-time">{formatDuration(e.atS)}</span>
                <span className="activity-kind">{KIND_LABEL[e.kind]}</span>
                <span className="activity-detail">
                  {e.wordId ? (
                    <button type="button" className="link-btn" onClick={() => onShowWord?.(e.wordId as string)}>
                      {text ? (
                        <span lang="ar" dir="rtl" className="activity-ar">
                          {text}
                        </span>
                      ) : null}{" "}
                      {wordLabel(e.wordId)}
                    </button>
                  ) : e.reason ? (
                    REASON_TEXT[e.reason] ?? e.reason
                  ) : e.errorCode ? (
                    e.errorCode === "PROVIDER_TIMEOUT" ? "recognition took too long" : "could not be processed"
                  ) : null}
                </span>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
