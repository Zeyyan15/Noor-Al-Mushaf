// Mistake marks (F-05): which passage words the server flagged in a session.
//
// Built only from `event_details` on server answers (F-04). Pure functions, so
// every rule is unit-tested:
// - A mark is added only from an answer that the controller also accepts as a
//   new confirmed position (POSITION_AVAILABLE, newer than the current one).
//   A late, repeated or out-of-order answer adds nothing, the same rule that
//   protects the live highlight (A8).
// - Malformed details are ignored, never guessed at.
// - Each word gets at most one mark of each kind.
// - After a restart, marks from the restart word onwards are cleared: the
//   reciter went back and is reading those words again.
// - Marks belong to one session. A new session starts with none, and the reader
//   shows them only for the session and passage on screen (liveHighlight.ts).
//
// What a mark means: the tracker's alignment passed this word without hearing it
// (skipped), with a poor match (unclear), or the reciter went back here (restart).
// It is a position event, not a judgement of pronunciation, Tajweed or
// proficiency (D-007). An unclear match can be a wrong word or a recognition
// error; the system cannot tell which. What was actually said is never known
// to the frontend.

import { DETAILED_EVENTS, type DetailedEvent, type TrackingEventDetail, type TrackingUpdate } from "../api/contracts.ts";

export type MistakeKind = "skipped" | "unclear" | "restart";

export interface MistakeMark {
  kind: MistakeKind;
  /** The expected passage word: its canonical text is the correct reading. */
  position: number;
  wordId: string;
  /** The chunk whose answer reported it. */
  sequence: number;
  /** Restart only: the last confirmed word before going back. */
  fromPosition: number | null;
  fromWordId: string | null;
  /**
   * D-060: raw letters the model heard just before this mark was reported (real recognition
   * only). Context for the learner, not a confirmed reading of the word.
   */
  heard?: string;
}

/** How many recent raw letters are kept for context (about the last few words). */
export const HEARD_CONTEXT = 60;

/** Rolling raw-letter context after one answer (D-060). Spaces separate heard words. */
export function nextHeard(current: string, update: TrackingUpdate): string {
  const add = (update.heard_letters ?? "").trim();
  if (!add) return current;
  const joined = current ? `${current} ${add}` : add;
  return joined.length > HEARD_CONTEXT ? joined.slice(joined.length - HEARD_CONTEXT).replace(/^\S*\s/, "") : joined;
}

/** Upper bound on kept marks; the oldest are dropped first. */
export const MAX_MARKS = 300;

const KIND: Record<DetailedEvent, MistakeKind> = {
  SKIP_DETECTED: "skipped",
  LOW_MATCH_WORD: "unclear",
  RESTART: "restart",
};

const isPosition = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v >= 0;
const isWordId = (v: unknown): v is string => typeof v === "string" && /^\d{1,3}:\d{1,3}:\d{1,3}$/.test(v);

/** A detail the frontend can trust, or null. */
export function validDetail(detail: unknown, events: readonly string[]): TrackingEventDetail | null {
  const d = detail as TrackingEventDetail | null;
  if (!d || typeof d !== "object") return null;
  if (!(DETAILED_EVENTS as readonly string[]).includes(d.event) || !events.includes(d.event)) return null;
  if (!Array.isArray(d.positions) || !Array.isArray(d.word_ids)) return null;
  if (d.positions.length === 0 || d.positions.length !== d.word_ids.length) return null;
  if (!d.positions.every(isPosition) || !d.word_ids.every(isWordId)) return null;
  for (let i = 1; i < d.positions.length; i += 1) if (d.positions[i] <= d.positions[i - 1]) return null;
  if (d.event === "RESTART") {
    if (!isPosition(d.from_position) || !isWordId(d.from_word_id)) return null;
    if (d.positions.length !== 1 || d.positions[0] >= d.from_position) return null;
  } else if (d.from_position != null || d.from_word_id != null) {
    return null;
  }
  return d;
}

/** The marks one answer reports (no checks on ordering; see `nextMarks`). */
export function marksFromUpdate(update: TrackingUpdate, heard: string | null = null): MistakeMark[] {
  if (update.status !== "POSITION_AVAILABLE" || update.position === null) return [];
  const out: MistakeMark[] = [];
  for (const raw of update.event_details ?? []) {
    const d = validDetail(raw, update.events ?? []);
    if (d === null) continue;
    d.positions.forEach((position, i) => {
      out.push({
        kind: KIND[d.event],
        position,
        wordId: d.word_ids[i],
        sequence: update.sequence_number,
        fromPosition: d.event === "RESTART" ? d.from_position : null,
        fromWordId: d.event === "RESTART" ? d.from_word_id : null,
        ...(heard ? { heard } : {}),
      });
    });
  }
  return out;
}

/**
 * The marks after an answer. `confirmedSequence` is the chunk that set the current
 * confirmed position before this answer (null if none or if it came with the session).
 */
export function nextMarks(
  current: readonly MistakeMark[],
  confirmedSequence: number | null,
  update: TrackingUpdate,
  heard: string | null = null,
): readonly MistakeMark[] {
  if (confirmedSequence !== null && update.sequence_number <= confirmedSequence) return current;
  const added = marksFromUpdate(update, heard);
  if (added.length === 0) return current;
  let kept = [...current];
  for (const mark of added) {
    if (mark.kind === "restart") kept = kept.filter((m) => m.position < mark.position);
  }
  for (const mark of added) {
    if (!kept.some((m) => m.kind === mark.kind && m.position === mark.position)) kept.push(mark);
  }
  return kept.length > MAX_MARKS ? kept.slice(kept.length - MAX_MARKS) : kept;
}

/** Marks keyed by passage position, for the reader. */
export function marksByPosition(marks: readonly MistakeMark[]): Map<number, MistakeMark[]> {
  const map = new Map<number, MistakeMark[]>();
  for (const mark of marks) {
    const list = map.get(mark.position);
    if (list) list.push(mark);
    else map.set(mark.position, [mark]);
  }
  return map;
}

/**
 * How strong the evidence behind a mark is. No mark is a confirmed mistake: the detectors are
 * not validated against annotated recitations, and the frontend never knows what was said.
 * "possible": may be a mistake, may be a recognition error. "information": not a mistake.
 */
export type MarkEvidence = "possible" | "information";

export const MARK_EVIDENCE: Record<MistakeKind, MarkEvidence> = {
  skipped: "possible",
  unclear: "possible",
  restart: "information",
};

export const EVIDENCE_LABEL: Record<MarkEvidence, string> = {
  possible: "Possible, not confirmed",
  information: "Information, not a mistake",
};

/** One-paragraph explanation per kind, shown when an entry is opened. */
export const MARK_EXPLANATION: Record<MistakeKind, string> = {
  skipped:
    "The tracking moved past this word without hearing it. You may have missed it, or the recognition may have missed it. Read the word shown here to check.",
  unclear:
    "This word was heard only as a weak match. It may have been read differently, or the recognition may be unclear. Read the word shown here to check.",
  restart: "You went back and started reading again from this word. Going back to correct yourself is not a mistake.",
};

/** Session counts by evidence level, for the feedback history header. */
export function evidenceCounts(marks: readonly MistakeMark[]): Record<MarkEvidence, number> {
  const counts: Record<MarkEvidence, number> = { possible: 0, information: 0 };
  for (const m of marks) counts[MARK_EVIDENCE[m.kind]] += 1;
  return counts;
}

/** What the recitation analysis does not assess yet, stated with every list (no over-claiming). */
export const NOT_ASSESSED_NOTE =
  "Not assessed yet: pronunciation, Tajweed and comparison with a reference Qari (no validated analysis and no approved reference recitations).";

/** Short label for a mark kind. Wording describes position events only (D-007). */
export const MARK_LABEL: Record<MistakeKind, string> = {
  skipped: "Not heard",
  unclear: "Unclear match",
  restart: "Went back",
};
