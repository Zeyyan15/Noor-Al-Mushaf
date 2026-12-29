// Quran reader (Implementation Phase 1, A3; live highlight A8): Surah list,
// passage choice and canonical passage display. No audio or recognition here.
//
// A8: the reader receives a `TrackingSummary` (see recitation/liveHighlight.ts)
// and marks the one word whose passage position AND word ID equal the
// server-confirmed position. Highlighting only adds a class and attributes to
// the existing word element; the canonical text is never touched.
//
// Rendering rules (see passageModel.ts):
// - Arabic text comes only from the A2 API and is rendered verbatim.
// - Each word is its own element carrying the API's `word_id` and
//   `passage_word_index` (data-word-id / data-passage-word-index), so A8 can
//   highlight by position without searching text.
// - The Ayah number marker is a separate element, outside the canonical text.
//
// F-05: the session's mistake marks (recitation/mistakeMarks.ts) add a class to
// a word only if its position AND word ID match the mark, and a short list shows
// each flagged word's canonical text as the correct reading. Marks are position
// events from the tracker, never a pronunciation or Tajweed judgement (D-007).

import { memo, useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";

import { withNames } from "./studyTools.ts";
import type { PassageId } from "../api/contracts.ts";
import { ApiError, fetchPassage, fetchSurahs, type FetchLike } from "../api/client.ts";
import {
  buildPassagePresets,
  buildPassageView,
  buildSurahPresets,
  PassageIntegrityError,
  type AyahView,
  type PassagePreset,
  type PassageView,
  type SurahGroupView,
} from "./passageModel.ts";
import { initialReaderState, readerReducer, type ReaderState } from "./readerState.ts";
import { isHighlightedWord, type HighlightMode, type ReaderHighlight, type TrackingSummary } from "../recitation/liveHighlight.ts";
import {
  EVIDENCE_LABEL,
  evidenceCounts,
  MARK_EVIDENCE,
  MARK_EXPLANATION,
  MARK_LABEL,
  NOT_ASSESSED_NOTE,
  type MistakeKind,
  type MistakeMark,
} from "../recitation/mistakeMarks.ts";

const browserFetch: FetchLike = (input, init) => fetch(input, init);

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

/** A10: the backend did not answer a content request. */
export const SERVER_NOT_RESPONDING_MESSAGE =
  "The server is not responding. Check that it is running, then select Try again.";

export function describeLoadError(error: unknown): string {
  if (error instanceof PassageIntegrityError) {
    return "The passage data failed an integrity check, so it was not displayed.";
  }
  if (error instanceof ApiError) {
    // A10: no contract error body means the backend itself did not answer (it is
    // stopped or restarting, and the dev proxy or network answered instead).
    if (error.errorCode === null && (error.status === null || error.status >= 500)) {
      return SERVER_NOT_RESPONDING_MESSAGE;
    }
    if (error.errorCode === "INTERNAL_ERROR") {
      return "The server had an unexpected problem loading this. Please try again.";
    }
    return error.message;
  }
  return "Something went wrong while loading.";
}

// Ayah numbers shown in Arabic-Indic digits. This formats a number only; it is
// never inserted into or mixed with the canonical Ayah text.
const ayahNumberFormat = new Intl.NumberFormat("ar-u-nu-arab", { useGrouping: false });

// ---------------------------------------------------------------------------
// Container
// ---------------------------------------------------------------------------

export interface QuranReaderProps {
  fetchImpl?: FetchLike;
  /** A6: told which passage is displayed (null while none is), so a session can use it. */
  onPassageChange?: (passageId: PassageId | null) => void;
  /** A8: the recitation session's status and confirmed word for the passage on screen. */
  tracking?: TrackingSummary | null;
  /** A11: where the user stopped last time, shown only on that passage (never moves the live highlight). */
  savedPosition?: SavedPosition | null;
  /** A11: open this passage (a user action in the settings panel); `nonce` changes per request. */
  openRequest?: OpenRequest | null;
}

/** A11: a saved "where you stopped" position, as the server stored it. */
export interface SavedPosition {
  passageId: string;
  position: number;
  wordId: string;
  savedAt: string;
}

export interface OpenRequest {
  passageId: string;
  nonce: number;
}

/** The passage ID on screen, or null while loading, failed or not chosen. */
export function displayedPassageId(state: ReaderState): PassageId | null {
  return state.passage.status === "ready" ? state.passage.view.passageId : null;
}

export default function QuranReader({
  fetchImpl = browserFetch,
  onPassageChange,
  tracking = null,
  savedPosition = null,
  openRequest = null,
}: QuranReaderProps) {
  const [state, dispatch] = useReducer(readerReducer, initialReaderState);
  const shownPassageId = displayedPassageId(state);
  useEffect(() => {
    onPassageChange?.(shownPassageId);
  }, [shownPassageId, onPassageChange]);
  const requestCounter = useRef(0);
  const passageAbort = useRef<AbortController | null>(null);
  const surahAbort = useRef<AbortController | null>(null);

  const loadSurahs = useCallback(() => {
    surahAbort.current?.abort();
    const controller = new AbortController();
    surahAbort.current = controller;
    dispatch({ type: "surahs/loading" });
    fetchSurahs(fetchImpl, controller.signal)
      .then(async (data) => {
        dispatch({ type: "surahs/loaded", data });
        const rows = await withNames(data.surahs);
        if (rows !== data.surahs && !controller.signal.aborted)
          dispatch({ type: "surahs/loaded", data: { ...data, surahs: rows } });
      })
      .catch((error: unknown) => {
        if (!isAbort(error)) dispatch({ type: "surahs/failed", message: describeLoadError(error) });
      });
  }, [fetchImpl]);

  const selectPreset = useCallback(
    (preset: PassagePreset) => {
      passageAbort.current?.abort();
      const controller = new AbortController();
      passageAbort.current = controller;
      requestCounter.current += 1;
      const requestId = requestCounter.current;
      dispatch({ type: "passage/requested", preset, requestId });
      fetchPassage(fetchImpl, preset.passageId, controller.signal)
        .then((passage) => dispatch({ type: "passage/loaded", requestId, view: buildPassageView(passage) }))
        .catch((error: unknown) => {
          if (!isAbort(error)) {
            dispatch({ type: "passage/failed", requestId, message: describeLoadError(error) });
          }
        });
    },
    [fetchImpl],
  );

  useEffect(() => {
    loadSurahs();
    return () => {
      surahAbort.current?.abort();
      passageAbort.current?.abort();
    };
  }, [loadSurahs]);

  // A11: open a passage the user asked for from the saved-positions list. Applied once
  // per request (nonce), so it never overrides a passage chosen afterwards.
  const handledOpen = useRef<number | null>(null);
  const surahData = state.surahs.status === "ready" ? state.surahs.data.surahs : null;
  useEffect(() => {
    if (openRequest === null || surahData === null || handledOpen.current === openRequest.nonce) return;
    handledOpen.current = openRequest.nonce;
    const preset = [...buildPassagePresets(surahData), ...buildSurahPresets(surahData)].find(
      (p) => p.passageId === openRequest.passageId,
    );
    if (preset) selectPreset(preset);
    else {
      const m = /^([0-9]+):([0-9]+)-([0-9]+):([0-9]+)$/.exec(openRequest.passageId);
      const surah = m && surahData.find(s => s.surah_number === Number(m[1]));
      if (m && surah && m[1] === m[3] && +m[2] > 0 && +m[2] <= +m[4] && +m[4] <= surah.ayah_count) {
        selectPreset({ key: `ayah-${surah.surah_number}-${Number(m[2])}`, label: "Surah " + m[1] + " · Ayah " + m[2],
          description: openRequest.passageId, passageId: openRequest.passageId, ayahCount: +m[4]-Number(m[2])+1,
          recitable:surah.in_mvp_scope, surahNumbers:[surah.surah_number] });
      }
    }
  }, [openRequest, surahData, selectPreset]);

  // A8: keep a newly confirmed word in view (live mode only; never scrolls on held or ended).
  const live = tracking?.highlight?.mode !== "ended" ? tracking?.highlight : null;
  const livePassage = live?.passageId ?? null;
  const livePosition = live?.position ?? null;
  useEffect(() => {
    if (livePassage === null || livePosition === null) return;
    const element = document.querySelector(
      `.passage[data-passage-id="${livePassage}"] [data-passage-word-index="${livePosition}"]`,
    );
    if (!element?.getClientRects().length) return;
    const rect = element.getBoundingClientRect();
    if (rect.top < 95 || rect.bottom > window.innerHeight-40)
      element.scrollIntoView?.({block:"center",behavior:window.matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth"});
  }, [livePassage, livePosition]);

  return (
    <ReaderView
      state={state}
      onSelectPreset={selectPreset}
      onRetrySurahs={loadSurahs}
      tracking={tracking}
      savedPosition={savedPosition}
    />
  );
}

// ---------------------------------------------------------------------------
// Presentational components (pure; rendered directly in tests)
// ---------------------------------------------------------------------------

export interface ReaderViewProps {
  state: ReaderState;
  onSelectPreset: (preset: PassagePreset) => void;
  onRetrySurahs: () => void;
  tracking?: TrackingSummary | null;
  savedPosition?: SavedPosition | null;
}

export function ReaderView({
  state,
  onSelectPreset,
  onRetrySurahs,
  tracking = null,
  savedPosition = null,
}: ReaderViewProps) {
  const { surahs, passage } = state;
  const presets = surahs.status === "ready" ? buildPassagePresets(surahs.data.surahs) : [];
  const surahPresets = surahs.status === "ready" ? buildSurahPresets(surahs.data.surahs) : [];
  const selectedKey = passage.status === "idle" ? null : passage.preset.key;

  return (
    <div className="reader">
      <aside className="reader-sidebar" aria-label="Passage selection">
        <h2>Choose a passage</h2>
        {surahs.status === "loading" && <StatusMessage kind="loading" text="Loading the Surah list…" />}
        {surahs.status === "error" && (
          <StatusMessage
            kind="error"
            text={`The Surah list could not be loaded. ${surahs.message}`}
            actionLabel="Try again"
            onAction={onRetrySurahs}
          />
        )}
        {surahs.status === "ready" && (
          <>
            <PassagePicker presets={presets} selectedKey={selectedKey} onSelect={onSelectPreset} />
            <SurahBrowser presets={surahPresets} selectedKey={selectedKey} onSelect={onSelectPreset} />
          </>
        )}
      </aside>

      <section className="reader-main" aria-live="polite" aria-busy={passage.status === "loading"}>
        {surahPresets.length > 0 && (
          <SurahSelector presets={surahPresets} selectedKey={selectedKey} onSelect={onSelectPreset} />
        )}
        {passage.status === "idle" && (
          <StatusMessage kind="empty" text="Select Al-Fatiha, Juz 30 or a single Surah to display its text." />
        )}
        {passage.status === "loading" && (
          <StatusMessage kind="loading" text={`Loading ${passage.preset.label}…`} />
        )}
        {passage.status === "error" && (
          <StatusMessage
            kind="error"
            text={`${passage.preset.label} could not be loaded. ${passage.message}`}
            actionLabel="Try again"
            onAction={() => onSelectPreset(passage.preset)}
          />
        )}
        {passage.status === "ready" && (
          <PassageDisplay
            label={passage.preset.label}
            view={passage.view}
            tracking={tracking}
            savedPosition={savedPosition}
          />
        )}
      </section>
    </div>
  );
}

export interface StatusMessageProps {
  kind: "loading" | "error" | "empty";
  text: string;
  actionLabel?: string;
  onAction?: () => void;
}

export function StatusMessage({ kind, text, actionLabel, onAction }: StatusMessageProps) {
  return (
    <div className={`status status-${kind}`} role={kind === "error" ? "alert" : "status"}>
      <p>{text}</p>
      {actionLabel && onAction && (
        <button type="button" onClick={onAction}>
          {actionLabel}
        </button>
      )}
    </div>
  );
}

export interface PassagePickerProps {
  presets: readonly PassagePreset[];
  selectedKey: string | null;
  onSelect: (preset: PassagePreset) => void;
}

export function PassagePicker({ presets, selectedKey, onSelect }: PassagePickerProps) {
  if (presets.length === 0) {
    return <StatusMessage kind="empty" text="No passages are currently available." />;
  }
  return (
    <div className="passage-picker" role="group" aria-label="Passages">
      {presets.map((preset) => (
        <button
          key={preset.key}
          type="button"
          className="passage-option"
          aria-pressed={preset.key === selectedKey}
          data-passage-id={preset.passageId}
          onClick={() => onSelect(preset)}
        >
          <span className="passage-option-label">{preset.label}</span>
          <span className="passage-option-detail">
            {preset.description} · {preset.ayahCount} Ayahs
          </span>
        </button>
      ))}
    </div>
  );
}

export interface SurahSelectorProps {
  presets: readonly PassagePreset[];
  selectedKey: string | null;
  onSelect: (preset: PassagePreset) => void;
}

/**
 * Whole-Surah choice above the text. Offers only the Surahs the API flags as in
 * scope; a native select so it works with touch, keyboard and screen readers.
 */
export function SurahSelector({ presets, selectedKey, onSelect }: SurahSelectorProps) {
  const value = presets.some((p) => p.key === selectedKey) ? (selectedKey as string) : "";
  return (
    <div className="surah-selector">
      <label htmlFor="surah-select">Read a single Surah</label>
      <select
        id="surah-select"
        value={value}
        onChange={(event) => {
          const preset = presets.find((p) => p.key === event.target.value);
          if (preset) onSelect(preset);
        }}
      >
        <option value="" disabled>
          Choose a Surah…
        </option>
        {presets.map((preset) => (
          <option key={preset.key} value={preset.key} data-passage-id={preset.passageId}>
            {`${preset.label} · ${preset.ayahCount} Ayahs${preset.recitable === false ? " · reading only" : ""}`}
          </option>
        ))}
      </select>
      <p className="surah-selector-note">
        All 114 Surahs can be read. Live recitation supports Al-Fatiha and Juz 30 (Surahs 78–114).
      </p>
    </div>
  );
}

/** Matches a Surah by number, transliterated or English name, or Arabic name (as the server sent them). */
export function matchesSurah(preset: PassagePreset, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (q === "") return true;
  const n = String(preset.surahNumbers[0]);
  if (/^\d+$/.test(q)) return n.startsWith(q);
  // Transliterations vary ("Ikhlas", "Al-Ikhlaas"): ignore case, punctuation and doubled letters.
  const fold = (s: string) =>
    s
      .toLowerCase()
      .replace(/[^a-z\u0600-\u06ff]/g, "")
      .replace(/(.)\1+/g, "$1");
  const fq = fold(q);
  return [preset.label, preset.nameEnglish ?? "", preset.nameArabic ?? ""].some((t) => fold(t).includes(fq));
}

/** D-056: all 114 Surahs with names from the server, searchable; a click opens the Surah. */
export function SurahBrowser({ presets, selectedKey, onSelect }: SurahSelectorProps) {
  const [query, setQuery] = useState("");
  const shown = presets.filter((p) => matchesSurah(p, query));
  return (
    <div className="surah-browser">
      <label className="surah-search">
        <span>Find a Surah</span>
        <input
          type="search"
          placeholder="Name or number, e.g. 112 or Ikhlas"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </label>
      <ul className="surah-browser-list" aria-label="All Surahs">
        {shown.map((p) => (
          <li key={p.key}>
            <button
              type="button"
              className={p.key === selectedKey ? "surah-row is-selected" : "surah-row"}
              aria-pressed={p.key === selectedKey}
              data-surah-key={p.key}
              onClick={() => onSelect(p)}
            >
              <span className="surah-row-num">{p.surahNumbers[0]}</span>
              <span className="surah-row-names">
                <span className="surah-row-name">{p.label.replace(/^Surah \d+ · /, "") || p.label}</span>
                <span className="surah-row-meta">
                  {p.nameEnglish ? `${p.nameEnglish} · ` : ""}
                  {p.ayahCount} Ayahs{p.recitable ? "" : " · reading only"}
                </span>
              </span>
              {p.nameArabic ? (
                <span className="surah-row-ar" lang="ar" dir="rtl">
                  {p.nameArabic}
                </span>
              ) : null}
            </button>
          </li>
        ))}
        {shown.length === 0 ? <li className="surah-browser-empty">No Surah matches “{query}”.</li> : null}
      </ul>
    </div>
  );
}

const TRACKING_TEXT: Record<string, string> = {
  WAITING: "Waiting for recitation",
  POSITION_AVAILABLE: "Following",
  UNCERTAIN: "Not sure of the position: last confirmed word kept",
  PAUSED: "Paused: last confirmed word kept",
  OFF_PASSAGE: "Not matching this passage: last confirmed word kept",
  INVALID_AUDIO: "Audio problem: last confirmed word kept",
  PROCESSING_ERROR: "Processing problem: last confirmed word kept",
};

/** One-line status above the text: short, so it does not crowd the Quran. */
export function trackingLine(tracking: TrackingSummary): string {
  if (tracking.phase === "stopping" || tracking.phase === "idle" || tracking.phase === "failed") {
    return tracking.highlight ? "Session ended: showing the last confirmed word" : "Session ended";
  }
  if (tracking.phase === "paused" || tracking.phase === "resuming") return "Paused: last confirmed word kept";
  return tracking.status ? TRACKING_TEXT[tracking.status] : "Waiting for recitation";
}

export function TrackingBar({ tracking }: { tracking: TrackingSummary }) {
  const mode: HighlightMode | "none" = tracking.highlight?.mode ?? "none";
  return (
    <div className={`tracking-bar tracking-bar-${mode}`} role="status" aria-live="polite">
      {tracking.testMode ? <span className="tracking-test-mode">TEST MODE: scripted, not speech recognition</span> : null}
      <span className="tracking-text">{trackingLine(tracking)}</span>
      <span className="guide-key"><i/> Confirmed <i/> Listening</span>
      {tracking.highlight ? <span className="tracking-word">{tracking.highlight.wordId}</span> : null}
    </div>
  );
}

export interface PassageDisplayProps {
  label: string;
  view: PassageView;
  tracking?: TrackingSummary | null;
  savedPosition?: SavedPosition | null;
}

/**
 * A11: the saved position applies only if it belongs to this passage and its word ID
 * matches the word at that position here; otherwise nothing is shown.
 */
export function savedForView(view: PassageView, saved: SavedPosition | null): SavedPosition | null {
  if (saved === null || saved.passageId !== view.passageId) return null;
  for (const group of view.groups) {
    for (const ayahView of group.ayahs) {
      if (saved.position < ayahView.ayah.first_position || saved.position > ayahView.ayah.last_position) continue;
      const match = ayahView.segments.some(
        (segment) => segment.kind === "word" && segment.position === saved.position && segment.wordId === saved.wordId,
      );
      return match ? saved : null;
    }
  }
  return null;
}

function scrollToSaved(passageId: string, position: number): void {
  const element = document.querySelector(
    `.passage[data-passage-id="${passageId}"] [data-passage-word-index="${position}"]`,
  );
  element?.scrollIntoView?.({ block: "center", behavior: "smooth" });
}

/** A11: "where you stopped" note. Wording describes position only, never achievement. */
export function SavedBanner({ saved }: { saved: SavedPosition }) {
  const when = new Date(saved.savedAt);
  const date = Number.isNaN(when.getTime()) ? null : when.toLocaleDateString();
  return (
    <div className="saved-banner" role="note">
      <span>
        Where you stopped last time: word {saved.wordId}
        {date ? ` (saved ${date})` : ""}. This is only a bookmark; it does not start the microphone.
      </span>
      <button type="button" onClick={() => scrollToSaved(saved.passageId, saved.position)}>
        Go to it
      </button>
    </div>
  );
}

/** Canonical word text by passage position, for showing the correct reading of a mark. */
export function wordsByPosition(view: PassageView): Map<number, { wordId: string; text: string }> {
  const map = new Map<number, { wordId: string; text: string }>();
  for (const group of view.groups) {
    for (const ayahView of group.ayahs) {
      for (const segment of ayahView.segments) {
        if (segment.kind === "word") map.set(segment.position, { wordId: segment.wordId, text: segment.text });
      }
    }
  }
  return map;
}

/** Marks whose word ID matches the word at their position here; others are dropped. */
export function marksForView(
  marks: readonly MistakeMark[] | undefined,
  words: Map<number, { wordId: string; text: string }>,
): MistakeMark[] {
  return (marks ?? []).filter((m) => words.get(m.position)?.wordId === m.wordId);
}

/** Per-Ayah key of marks ("position|wordId|kind,kind;..."), so unchanged Ayahs skip re-rendering. */
function ayahMarkKey(ayahView: AyahView, marks: readonly MistakeMark[]): string | null {
  const { ayah } = ayahView;
  const inAyah = marks.filter((m) => m.position >= ayah.first_position && m.position <= ayah.last_position);
  if (inAyah.length === 0) return null;
  const byWord = new Map<string, Set<MistakeKind>>();
  for (const m of inAyah) {
    const key = `${m.position}|${m.wordId}`;
    const kinds = byWord.get(key) ?? new Set<MistakeKind>();
    kinds.add(m.kind);
    byWord.set(key, kinds);
  }
  return [...byWord.entries()]
    .sort(([a], [b]) => Number(a.split("|")[0]) - Number(b.split("|")[0]))
    .map(([key, kinds]) => `${key}|${[...kinds].sort().join(",")}`)
    .join(";");
}

function parseMarkKey(key: string | null): Map<number, { wordId: string; kinds: MistakeKind[] }> {
  const map = new Map<number, { wordId: string; kinds: MistakeKind[] }>();
  if (key === null) return map;
  for (const part of key.split(";")) {
    const [position, wordId, kinds] = part.split("|");
    map.set(Number(position), { wordId, kinds: kinds.split(",") as MistakeKind[] });
  }
  return map;
}

const LIST_LIMIT = 5;

/** "Surah 112, Ayah 3, word 2" from a stable word ID. */
export function whereLabel(wordId: string): string {
  const [surah, ayah, word] = wordId.split(":");
  return `Surah ${surah}, Ayah ${ayah}, word ${word}`;
}

/** F-05: the latest flagged words with their correct (canonical) text. */
export function MistakeList({
  marks,
  words,
  testMode,
}: {
  marks: readonly MistakeMark[];
  words: Map<number, { wordId: string; text: string }>;
  testMode: boolean;
}) {
  if (marks.length === 0) return null;
  const latest = [...marks].reverse().slice(0, LIST_LIMIT);
  const counts = evidenceCounts(marks);
  return (
    <div className="mistake-list" role="region" aria-label="Marked words">
      <p className="mistake-list-summary">
        Feedback this session: {counts.possible} possible {counts.possible === 1 ? "issue" : "issues"} (not
        confirmed), {counts.information} {counts.information === 1 ? "note" : "notes"}.
      </p>
      <p className="mistake-list-note">
        {testMode ? <strong>TEST MODE: these marks come from a prepared script, not your recitation. </strong> : null}
        Marked words are where the position tracker did not hear a word, matched it poorly, or where recitation went
        back. They are not a pronunciation or Tajweed check.
      </p>
      <ul>
        {latest.map((m) => {
          const word = words.get(m.position);
          const from = m.fromPosition !== null ? words.get(m.fromPosition) : undefined;
          return (
            <li
              key={`${m.kind}-${m.position}`}
              className={`mistake-item mistake-item-${m.kind}`}
              data-mark={m.kind}
              data-evidence={MARK_EVIDENCE[m.kind]}
            >
              <span className={`mistake-evidence mistake-evidence-${MARK_EVIDENCE[m.kind]}`}>
                {EVIDENCE_LABEL[MARK_EVIDENCE[m.kind]]}
              </span>{" "}
              <span className="mistake-kind">{MARK_LABEL[m.kind]}</span>{" "}
              {m.kind === "restart" ? (
                <span>
                  from <span className="mistake-ref">{m.fromWordId}</span>
                  {from ? (
                    <>
                      {" "}
                      (<span className="mistake-arabic" lang="ar" dir="rtl">{from.text}</span>)
                    </>
                  ) : null}{" "}
                  to{" "}
                </span>
              ) : (
                <span>expected </span>
              )}
              <span className="mistake-arabic" lang="ar" dir="rtl">
                {word?.text}
              </span>{" "}
              <span className="mistake-ref">{m.wordId}</span>
              <span className="mistake-where"> · {whereLabel(m.wordId)}</span>
              {m.heard && m.kind !== "restart" ? (
                <span className="mistake-heard">
                  {" "}
                  · heard around here (raw model letters, not a confirmed reading):{" "}
                  <span className="mistake-arabic" lang="ar" dir="rtl">
                    {m.heard}
                  </span>
                </span>
              ) : null}
              <details className="mistake-details">
                <summary>Why?</summary>
                <p>{MARK_EXPLANATION[m.kind]}</p>
              </details>
            </li>
          );
        })}
      </ul>
      {marks.length > LIST_LIMIT ? (
        <p className="mistake-list-more">{marks.length - LIST_LIMIT} earlier marks are shown in the text.</p>
      ) : null}
      <p className="mistake-list-scope">{NOT_ASSESSED_NOTE}</p>
    </div>
  );
}

export function PassageDisplay({ label, view, tracking = null, savedPosition = null }: PassageDisplayProps) {
  const highlight = tracking?.highlight ?? null;
  const saved = savedForView(view, savedPosition);
  const words = useMemo(() => wordsByPosition(view), [view]);
  const marks = useMemo(() => marksForView(tracking?.mistakes, words), [tracking?.mistakes, words]);
  return (
    <article className="passage" data-passage-id={view.passageId}>
      <header className="passage-header">
        <h2>{label}</h2>
        <p>
          {view.totalAyahs} Ayahs · {view.totalWords} words · passage {view.passageId}
        </p>
      </header>
      {saved ? <SavedBanner saved={saved} /> : null}
      {tracking ? <TrackingBar tracking={tracking} /> : null}
      {tracking && marks.length>0 && <details className="session-notes">
        <summary>Review {marks.length} observations</summary>
        <MistakeList marks={marks} words={words} testMode={tracking.testMode} />
      </details>}
      {view.groups.map((group) => (
        <SurahSection
          key={group.surahNumber}
          group={group}
          passageId={view.passageId}
          highlight={highlight}
          saved={saved}
          marks={marks}
        />
      ))}
    </article>
  );
}

interface AyahHighlightProps {
  /** Set only on the Ayah that contains the confirmed position, so other Ayahs skip re-rendering. */
  hlPosition: number | null;
  hlWordId: string | null;
  hlMode: HighlightMode | null;
}

function ayahSaved(ayahView: AyahView, saved: SavedPosition | null): number | null {
  const { ayah } = ayahView;
  return saved !== null && saved.position >= ayah.first_position && saved.position <= ayah.last_position
    ? saved.position
    : null;
}

function ayahHighlight(ayahView: AyahView, passageId: PassageId, highlight: ReaderHighlight | null): AyahHighlightProps {
  const { ayah } = ayahView;
  if (
    highlight === null ||
    highlight.passageId !== passageId ||
    highlight.position < ayah.first_position ||
    highlight.position > ayah.last_position
  ) {
    return { hlPosition: null, hlWordId: null, hlMode: null };
  }
  return { hlPosition: highlight.position, hlWordId: highlight.wordId, hlMode: highlight.mode };
}

function SurahSection({
  group,
  passageId,
  highlight,
  saved,
  marks,
}: {
  group: SurahGroupView;
  passageId: PassageId;
  highlight: ReaderHighlight | null;
  saved: SavedPosition | null;
  marks: readonly MistakeMark[];
}) {
  const headingId = `surah-${group.surahNumber}-heading`;
  return (
    <section className="surah" data-surah-number={group.surahNumber} aria-labelledby={headingId}>
      <h3 id={headingId} className="surah-heading">
        Surah {group.surahNumber}
      </h3>
      <ol className="ayahs" dir="rtl" lang="ar">
        {group.ayahs.map((ayahView) => (
          <AyahItem
            key={ayahView.ayah.ayah_id}
            ayahView={ayahView}
            passageId={passageId}
            {...ayahHighlight(ayahView, passageId, highlight)}
            savedAt={ayahSaved(ayahView, saved)}
            markKey={ayahMarkKey(ayahView, marks)}
          />
        ))}
      </ol>
    </section>
  );
}

const AyahItem = memo(function AyahItem({
  ayahView,
  passageId,
  hlPosition,
  hlWordId,
  hlMode,
  savedAt,
  markKey,
}: { ayahView: AyahView; passageId: PassageId; savedAt: number | null; markKey: string | null } & AyahHighlightProps) {
  const { ayah, segments } = ayahView;
  const wordMarks = parseMarkKey(markKey);
  const markOf = (position: number, wordId: string): MistakeKind[] => {
    const m = wordMarks.get(position);
    return m !== undefined && m.wordId === wordId ? m.kinds : [];
  };
  const markClass = (kinds: MistakeKind[]): string =>
    kinds.length ? ` word-mark ${kinds.map((k) => `word-mark-${k}`).join(" ")}` : "";
  const markTitle = (kinds: MistakeKind[]): string | undefined =>
    kinds.length ? kinds.map((k) => MARK_LABEL[k]).join(", ") : undefined;
  const highlight: ReaderHighlight | null =
    hlPosition !== null && hlWordId !== null && hlMode !== null
      ? { passageId, position: hlPosition, wordId: hlWordId, mode: hlMode }
      : null;
  return (
    <li
      className="ayah"
      data-ayah-id={ayah.ayah_id}
      data-first-position={ayah.first_position}
      data-last-position={ayah.last_position}
    >
      <span className="ayah-text">
        {segments.map((segment) =>
          segment.kind === "word" ? (
            isHighlightedWord(highlight, passageId, segment.position, segment.wordId) ? (
              <span
                key={segment.position}
                className={`word word-highlight word-highlight-${hlMode}${savedAt === segment.position ? " word-saved" : ""}${markClass(markOf(segment.position, segment.wordId))}`}
                data-word-id={segment.wordId}
                data-passage-word-index={segment.position}
                data-highlight={hlMode ?? undefined}
                data-mark={markOf(segment.position, segment.wordId).join(" ") || undefined}
                title={markTitle(markOf(segment.position, segment.wordId))}
                data-saved={savedAt === segment.position ? "true" : undefined}
                aria-current={hlMode === "live" ? "true" : undefined}
              >
                {segment.text}
              </span>
            ) : (
              <span
                key={segment.position}
                className={`${savedAt === segment.position ? "word word-saved" : "word"}${markClass(markOf(segment.position, segment.wordId))}`}
                data-word-id={segment.wordId}
                data-passage-word-index={segment.position}
                data-mark={markOf(segment.position, segment.wordId).join(" ") || undefined}
                title={markTitle(markOf(segment.position, segment.wordId))}
                data-saved={savedAt === segment.position ? "true" : undefined}
              >
                {segment.text}
              </span>
            )
          ) : (
            segment.text
          ),
        )}
      </span>{" "}
      <span className="ayah-marker" role="img" aria-label={`Ayah ${ayah.surah_number}:${ayah.ayah_number}`}>
        {ayahNumberFormat.format(ayah.ayah_number)}
      </span>
    </li>
  );
});
