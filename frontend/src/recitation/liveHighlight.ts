// Live highlight rules (Implementation Phase 1, A8).
//
// Turns the recitation controller's snapshot into what the reader may highlight.
// Pure functions only, so every rule is unit-tested:
// - The highlighted word is the controller's `confirmed` position, which moves
//   only on a POSITION_AVAILABLE answer from the server (A7, D-006). Nothing
//   here computes, guesses or advances a position.
// - It belongs to one session and one passage selection: if the reader shows
//   another passage, or the passage was re-selected (the session is "retired"),
//   nothing is highlighted.
// - Its appearance says how current it is: "live" right after a confirmation,
//   "held" while the tracker is unsure, waiting, off the passage, paused or a
//   chunk failed (the last confirmed word is kept), and "ended" once the session
//   stopped or failed, so a finished session never looks active.
// - The reader highlights a word only if both its passage position and its
//   word ID match; a mismatch highlights nothing.
// - F-05: the session's mistake marks travel with the same summary, so they
//   disappear with it when the passage changes or the session is retired.

import type { PassageId, ProviderKind, TrackingStatus } from "../api/contracts.ts";
import type { RecitationPhase, RecitationSnapshot } from "./recitationController.ts";
import type { MistakeMark } from "./mistakeMarks.ts";

export type HighlightMode = "live" | "held" | "ended";

export interface ReaderHighlight {
  passageId: PassageId;
  position: number;
  wordId: string;
  mode: HighlightMode;
}

export interface TrackingSummary {
  /** The session is for the passage on screen. */
  phase: RecitationPhase;
  status: TrackingStatus | null;
  providerKind: ProviderKind;
  testMode: boolean;
  highlight: ReaderHighlight | null;
  /** F-05: flagged words of this session (absent or empty for another passage or a retired session). */
  mistakes?: readonly MistakeMark[];
}

const ACTIVE_PHASES: ReadonlySet<RecitationPhase> = new Set<RecitationPhase>(["recording", "paused", "resuming"]);

export function highlightMode(phase: RecitationPhase, status: TrackingStatus | null): HighlightMode {
  if (!ACTIVE_PHASES.has(phase)) return "ended";
  return phase === "recording" && status === "POSITION_AVAILABLE" ? "live" : "held";
}

/** What the reader shows for `displayedPassageId`, or null when the session is for another passage. */
export function trackingSummary(
  snapshot: RecitationSnapshot,
  displayedPassageId: PassageId | null,
  retiredSessionId: string | null = null,
): TrackingSummary | null {
  const session = snapshot.session;
  if (!session || displayedPassageId === null || session.passage_id !== displayedPassageId) return null;
  // A session that belonged to an earlier selection is never shown again, even
  // if the same passage is chosen again (e.g. Surah 1 after Al-Fatiha).
  if (retiredSessionId !== null && session.session_id === retiredSessionId) return null;
  if (snapshot.phase === "starting") return null; // a new session has nothing confirmed yet
  const confirmed = snapshot.confirmed;
  const highlight: ReaderHighlight | null = confirmed
    ? {
        passageId: session.passage_id,
        position: confirmed.position,
        wordId: confirmed.wordId,
        mode: highlightMode(snapshot.phase, snapshot.latestStatus),
      }
    : null;
  return {
    phase: snapshot.phase,
    status: snapshot.latestStatus,
    providerKind: session.provider.kind,
    testMode: session.provider.kind === "SCRIPTED",
    highlight,
    mistakes: snapshot.mistakes ?? [],
  };
}

/** True only when the rendered word is exactly the confirmed one (position and ID). */
export function isHighlightedWord(
  highlight: ReaderHighlight | null,
  passageId: PassageId,
  position: number,
  wordId: string,
): boolean {
  return (
    highlight !== null &&
    highlight.passageId === passageId &&
    highlight.position === position &&
    highlight.wordId === wordId
  );
}
