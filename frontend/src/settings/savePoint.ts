// When to save "where you stopped" (Implementation Phase 1, A11).
//
// A save is requested only when the session is paused or stopped AND no chunk is
// still waiting for the server: chunks recorded before Pause or Stop are still
// answered in order and may confirm one more word, so asking earlier would name
// a position the server has already moved past (it would refuse it with 422).
// Only a position the server confirmed in a chunk answer (POSITION_AVAILABLE) is
// sent; a position that came with the session itself (a seeded resume) never is.
// The server checks the position again (API-06) and refuses anything it did not
// confirm. The key includes the position, so a later confirmed word gets its own
// request while a repeat of the same one does not.

import type { RecitationPhase, RecitationSnapshot } from "../recitation/recitationController.ts";

export interface SavePoint {
  sessionId: string;
  passageId: string;
  position: number;
  /** De-duplication key: one request per session and position. */
  key: string;
}

const STOPPED: ReadonlySet<RecitationPhase> = new Set(["paused", "stopping", "idle"]);

export function savePointFor(snapshot: RecitationSnapshot): SavePoint | null {
  if (!STOPPED.has(snapshot.phase) || snapshot.counts.pending > 0) return null;
  const { session, confirmed } = snapshot;
  if (session === null || confirmed === null || confirmed.sequence === null) return null;
  return {
    sessionId: session.session_id,
    passageId: session.passage_id,
    position: confirmed.position,
    key: `${session.session_id}:${confirmed.position}`,
  };
}
