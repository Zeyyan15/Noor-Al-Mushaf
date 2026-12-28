import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from "react";

import type { PassageId } from "./api/contracts.ts";
import MicCapturePanel from "./audio/MicCapturePanel.tsx";
import "./audio/audio.css";
import RecitationLibrary, { ReferencePlayer, type ReferenceChoice } from "./library/RecitationLibrary.tsx";
import { ActivityLog, InputLevel, PipelineStages } from "./live/LiveExtras.tsx";
import { AL_FATIHA_SURAH, JUZ_30_FIRST_SURAH, JUZ_30_LAST_SURAH } from "./reader/passageModel.ts";
import QuranReader, { type OpenRequest, type SavedPosition } from "./reader/QuranReader.tsx";
import "./reader/reader.css";
import { trackingSummary } from "./recitation/liveHighlight.ts";
import RecitationPanel from "./recitation/RecitationPanel.tsx";
import { initialSnapshot, type RecitationSnapshot } from "./recitation/recitationController.ts";
import "./recitation/recitation.css";
import { browserStore, displayAttributes, TEXT_SIZES, TEXT_SIZE_LABELS } from "./settings/displayPreferences.ts";
import SettingsPanel, { type SettingsActions } from "./settings/SettingsPanel.tsx";
import { StorageController, type StorageSnapshot } from "./settings/storageController.ts";
import { savePointFor } from "./settings/savePoint.ts";
import "./settings/settings.css";
import { AppShell, Icon, ThemeSwitcher } from "./shell/AppShell.tsx";
import {
  Card,
  Dashboard,
  LiveStatusCard,
  ProgressPage,
  TajweedPage,
  WordInspector,
  type SelectedWord,
} from "./shell/pages.tsx";
import {
  addSession,
  loadTheme,
  parseRoute,
  recordingState,
  resolveTheme,
  routeHash,
  saveTheme,
  sessionRecord,
  type Route,
  type SessionRecord,
  type ThemeChoice,
} from "./shell/shellModel.ts";
import "./theme/theme.css";

const browserHttp = (input: string, init?: RequestInit) => fetch(input, init);
const hasWindow = typeof window !== "undefined";

/** Read a rendered word span (the reader's own data attributes; nothing is computed). */
/** Live recitation scope (D-003): every Surah in the passage is Al-Fatiha or in Juz 30. */
export function isRecitablePassage(passageId: string | null): boolean {
  const m = passageId ? /^(\d+):\d+-(\d+):\d+$/.exec(passageId) : null;
  if (!m) return false;
  for (let s = Number(m[1]); s <= Number(m[2]); s += 1) {
    if (s !== AL_FATIHA_SURAH && (s < JUZ_30_FIRST_SURAH || s > JUZ_30_LAST_SURAH)) return false;
  }
  return true;
}

/** Surahs a passage ID covers. */
function passageSurahs(passageId: string | null): number[] {
  const m = passageId ? /^(\d+):\d+-(\d+):\d+$/.exec(passageId) : null;
  if (!m) return [];
  return Array.from({ length: Number(m[2]) - Number(m[1]) + 1 }, (_, i) => Number(m[1]) + i);
}

function wordFromElement(el: Element | null): SelectedWord | null {
  const span = el?.closest?.(".word[data-word-id]");
  const passage = span?.closest(".passage[data-passage-id]");
  if (!span || !passage) return null;
  return {
    passageId: passage.getAttribute("data-passage-id") ?? "",
    wordId: span.getAttribute("data-word-id") ?? "",
    position: Number(span.getAttribute("data-passage-word-index")),
    text: span.textContent ?? "",
  };
}

export default function App() {
  // -- routing (hash) and shell state ---------------------------------------------------
  const [route, setRoute] = useState<Route>(() => (hasWindow ? parseRoute(window.location.hash) : "dashboard"));
  useEffect(() => {
    const onHash = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const navigate = useCallback((r: Route) => {
    setRoute(r);
    if (hasWindow && window.location.hash !== routeHash(r)) window.location.hash = routeHash(r);
  }, []);
  const [collapsed, setCollapsed] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  useEffect(() => {
    if (route !== "reader" && route !== "live") setFocusMode(false);
  }, [route]);
  useEffect(() => {
    if (!focusMode) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setFocusMode(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [focusMode]);

  // -- theme (local to this browser only) ------------------------------------------------
  const [theme, setTheme] = useState<ThemeChoice>(() => loadTheme(browserStore()));
  const [systemDark, setSystemDark] = useState(
    () => hasWindow && typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches,
  );
  useEffect(() => {
    if (!hasWindow || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => setSystemDark(mq.matches);
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);
  const resolved = resolveTheme(theme, systemDark);
  useEffect(() => {
    document.documentElement.dataset.theme = resolved;
  }, [resolved]);
  const chooseTheme = (t: ThemeChoice) => {
    setTheme(t);
    saveTheme(browserStore(), t);
  };

  // -- recitation (unchanged A6-A8 wiring) ------------------------------------------------
  const [passageId, setPassageId] = useState<PassageId | null>(null);
  const [snapshot, setSnapshot] = useState<RecitationSnapshot>(initialSnapshot);
  // A passage change ends the session (RecitationPanel) and retires it here, so its
  // old highlight never reappears, even if the same passage is chosen again.
  const snapshotRef = useRef(snapshot);
  snapshotRef.current = snapshot;
  const [retiredSessionId, setRetiredSessionId] = useState<string | null>(null);
  useEffect(() => {
    setRetiredSessionId(snapshotRef.current.session?.session_id ?? null);
  }, [passageId]);
  // A8: the confirmed word of a session for the passage on screen (null otherwise).
  const tracking = useMemo(
    () => trackingSummary(snapshot, passageId, retiredSessionId),
    [snapshot, passageId, retiredSessionId],
  );
  const recording = useMemo(() => recordingState(snapshot), [snapshot]);
  const testMode = snapshot.session?.provider.kind === "SCRIPTED";
  const realAsr = snapshot.session?.provider.kind === "TEMPORARY_BASELINE";
  // The confirmed word's canonical text, read from the reader's own rendering.
  const confirmedWordId = tracking?.highlight?.wordId ?? null;
  const [currentWord, setCurrentWord] = useState<{ wordId: string; text: string } | null>(null);
  useEffect(() => {
    if (confirmedWordId === null) {
      setCurrentWord(null);
      return;
    }
    const el = document.querySelector(`.passage [data-word-id="${confirmedWordId}"]`);
    setCurrentWord(el ? { wordId: confirmedWordId, text: el.textContent ?? "" } : null);
  }, [confirmedWordId]);

  // Sessions ended during this visit (memory only; never stored or sent).
  const [history, setHistory] = useState<SessionRecord[]>([]);
  useEffect(() => {
    const rec = sessionRecord(snapshot, Date.now());
    if (rec === null) return;
    setHistory((h) => {
      const prev = h.find((r) => r.sessionId === rec.sessionId);
      const next = prev ? { ...rec, endedAt: prev.endedAt } : rec;
      if (prev && JSON.stringify(prev) === JSON.stringify(next)) return h;
      return addSession(h, next);
    });
  }, [snapshot]);

  // Short notices for real events only (session ended, session failed).
  const [toast, setToast] = useState<{ id: number; text: string; kind: "info" | "error" } | null>(null);
  const lastKey = useRef(recording.key);
  useEffect(() => {
    if (recording.key === lastKey.current) return;
    lastKey.current = recording.key;
    if (recording.key === "completed") setToast({ id: Date.now(), text: "Session ended. The summary is ready.", kind: "info" });
    if (recording.key === "error") setToast({ id: Date.now(), text: recording.detail, kind: "error" });
  }, [recording]);
  useEffect(() => {
    if (toast === null) return;
    const t = setTimeout(() => setToast(null), 6000);
    return () => clearTimeout(t);
  }, [toast]);

  // -- A11 storage (unchanged) -------------------------------------------------------------
  const [storage, setStorage] = useState<StorageSnapshot | null>(null);
  const controllerRef = useRef<StorageController | null>(null);
  if (controllerRef.current === null) {
    controllerRef.current = new StorageController(browserHttp, browserStore(), setStorage);
  }
  const controller = controllerRef.current;
  useEffect(() => {
    void controller.init();
  }, [controller]);
  const storageSnap = storage ?? controller.snapshot;

  const lastSaved = useRef<string | null>(null);
  useEffect(() => {
    const point = savePointFor(snapshot);
    if (point === null || point.key === lastSaved.current) return;
    lastSaved.current = point.key;
    void controller.saveWhereStopped(point.sessionId, point.passageId, point.position);
  }, [snapshot, controller]);

  const [openRequest, setOpenRequest] = useState<OpenRequest | null>(null);
  const nonce = useRef(0);
  const openPassage = useCallback(
    (id: string, target: Route = "reader") => {
      nonce.current += 1;
      setOpenRequest({ passageId: id, nonce: nonce.current });
      navigate(target);
    },
    [navigate],
  );
  // D-057: the expert recording chosen in the Recitation Library as a practice reference.
  const [reference, setReference] = useState<ReferenceChoice | null>(null);
  const recitable = isRecitablePassage(passageId);
  const referenceHere = reference !== null && passageSurahs(passageId).includes(reference.surah);
  const wordText = (wordId: string): string | null =>
    document.querySelector(`.passage [data-word-id="${wordId}"]`)?.textContent ?? null;

  const saved = controller.savedFor(passageId);
  const savedPosition: SavedPosition | null = saved
    ? { passageId: saved.passage_id, position: saved.last_valid_position, wordId: saved.last_valid_word_id, savedAt: saved.saved_at }
    : null;

  const actions: SettingsActions = {
    setPreferences: (prefs) => void controller.setPreferences(prefs),
    optIn: () => void controller.optIn(),
    pauseSaving: () => void controller.pauseSaving(),
    resumeSaving: () => void controller.resumeSaving(),
    deleteSavedPositions: () => void controller.deleteSavedPositions(),
    requestDeleteAll: () => controller.requestDeleteAll(),
    cancelDeleteAll: () => controller.cancelDeleteAll(),
    confirmDeleteAll: () => void controller.confirmDeleteAll(),
    openPassage,
  };

  // -- word inspector -------------------------------------------------------------------
  const [selected, setSelected] = useState<SelectedWord | null>(null);
  useEffect(() => setSelected(null), [passageId]);
  const onReaderClick = (e: MouseEvent<HTMLDivElement>) => {
    const word = wordFromElement(e.target as Element);
    if (word) setSelected(word);
  };
  const stepWord = (delta: number) => {
    if (selected === null) return;
    const el = document.querySelector(
      `.passage[data-passage-id="${selected.passageId}"] [data-passage-word-index="${selected.position + delta}"]`,
    );
    const word = wordFromElement(el);
    if (word) {
      setSelected(word);
      el?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
    }
  };
  const showWord = (wordId: string) => {
    navigate("live");
    setTimeout(() => {
      const el = document.querySelector(`.passage [data-word-id="${wordId}"]`);
      const word = wordFromElement(el);
      if (word) {
        setSelected(word);
        el?.scrollIntoView?.({ block: "center", behavior: "smooth" });
      }
    }, 0);
  };
  const report = snapshot.tajweed.kind === "ok" && snapshot.tajweed.report.available ? snapshot.tajweed.report : null;
  const selectedMarks = selected ? (tracking?.mistakes ?? []).filter((m) => m.wordId === selected.wordId) : [];
  const selectedTajweed = selected && report ? report.results.filter((r) => r.word_id === selected.wordId && r.rule !== "QALQALAH") : [];

  // -- reader tools ------------------------------------------------------------------------
  const [ayahQuery, setAyahQuery] = useState("");
  const [ayahMessage, setAyahMessage] = useState<string | null>(null);
  const jumpToAyah = () => {
    const m = /^\s*(\d{1,3})\s*[:.\s]\s*(\d{1,3})\s*$/.exec(ayahQuery);
    if (!m) return setAyahMessage("Type a Surah and Ayah, for example 89:1.");
    const el = document.querySelector(`.passage [data-ayah-id="${Number(m[1])}:${Number(m[2])}"]`);
    if (!el) return setAyahMessage(`Ayah ${Number(m[1])}:${Number(m[2])} is not in the passage on screen.`);
    setAyahMessage(null);
    el.scrollIntoView?.({ block: "start", behavior: "smooth" });
    el.classList.add("ayah-flash");
    setTimeout(() => el.classList.remove("ayah-flash"), 1600);
  };
  const sizeIndex = TEXT_SIZES.indexOf(storageSnap.preferences.textSize);
  const setSize = (i: number) =>
    actions.setPreferences({ ...storageSnap.preferences, textSize: TEXT_SIZES[Math.max(0, Math.min(TEXT_SIZES.length - 1, i))] });

  const readerVisible = route === "reader" || route === "live";

  return (
    <div
      className={`app-root${focusMode ? " is-focus" : ""}`}
      {...displayAttributes(storageSnap.preferences)}
      data-theme={resolved}
    >
      <AppShell
        route={route}
        collapsed={collapsed}
        drawerOpen={drawerOpen}
        theme={theme}
        recording={recording}
        testMode={testMode}
        realAsr={realAsr}
        onToggleCollapsed={() => setCollapsed((c) => !c)}
        onDrawer={setDrawerOpen}
        onTheme={chooseTheme}
        onNavigate={navigate}
      >
        {route === "dashboard" ? (
          <Dashboard
            saving={storageSnap.saving !== "off"}
            savedItems={storageSnap.items}
            history={history}
            recording={recording}
            currentPassage={passageId}
            onNavigate={navigate}
            onOpenPassage={openPassage}
          />
        ) : null}
        {route === "library" ? (
          <RecitationLibrary
            reference={reference}
            onUseReference={setReference}
            onPractise={(id) => openPassage(id, "live")}
          />
        ) : null}
        {route === "tajweed" ? <TajweedPage snapshot={snapshot} onShowWord={showWord} /> : null}
        {route === "progress" ? (
          <ProgressPage
            saving={storageSnap.saving !== "off"}
            savedItems={storageSnap.items}
            history={history}
            onOpenPassage={openPassage}
          />
        ) : null}
        {route === "settings" ? (
          <div className="page-grid settings-page">
            <Card title="Appearance" icon="settings">
              <div className="setting-row">
                <div>
                  <p className="setting-name">Theme</p>
                  <p className="setting-help">Stored in this browser only.</p>
                </div>
                <ThemeSwitcher theme={theme} onChange={chooseTheme} />
              </div>
            </Card>
            <Card title="Recitation" icon="live">
              <div className="setting-row">
                <div>
                  <p className="setting-name">Recitation style (madd munfasil)</p>
                  <p className="setting-help">
                    Not available in this version: the server does not yet accept a style per session, so madd
                    munfasil is not assessed.
                  </p>
                </div>
                <span className="tag">Unavailable</span>
              </div>
            </Card>
            <Card title="Reading and saving" icon="reader" className="wide">
              <SettingsPanel snapshot={storageSnap} actions={actions} />
            </Card>
            <Card title="Microphone check" icon="live" className="wide">
              <p className="card-lead">Local only: nothing is sent to the server.</p>
              <MicCapturePanel />
            </Card>
          </div>
        ) : null}

        <div className={`stage stage-${route}`}>
          <section className="live-console" hidden={route !== "live"} aria-label="Recitation controls">
            <LiveStatusCard recording={recording} snapshot={snapshot} currentWord={currentWord} />
            <div className="card live-meter">
              <InputLevel snapshot={snapshot} />
              <PipelineStages snapshot={snapshot} />
            </div>
            {passageId !== null && !recitable ? (
              <div className="notice" role="note">
                Live recitation supports Al-Fatiha and Juz 30 (Surahs 78–114). This Surah can be read and, where a
                recording exists, listened to in the Recitation Library.
              </div>
            ) : null}
            <RecitationPanel passageId={recitable ? passageId : null} onSnapshot={setSnapshot} />
            <section className="card reference-card" aria-label="Reference recitation">
              <div className="card-head">
                <h2>Reference recitation</h2>
                <button type="button" className="btn btn-small" onClick={() => navigate("library")}>
                  {reference ? "Change" : "Choose a Qari"}
                </button>
              </div>
              {reference && referenceHere ? (
                <>
                  <p className="muted small">
                    Listen before or between attempts. Pause the reference while you recite, so the microphone hears only
                    you.
                  </p>
                  <ReferencePlayer choice={reference} compact />
                </>
              ) : reference ? (
                <p className="muted small">
                  Your reference is {reference.recording.reciter_english_name}, {reference.surahLabel}, which is not in
                  the passage on screen. You are practising independently.
                </p>
              ) : (
                <p className="muted small">
                  Practising independently. Choose a reciter in the Recitation Library to listen to a reference for this
                  Surah.
                </p>
              )}
            </section>
            <ActivityLog snapshot={snapshot} wordText={wordText} onShowWord={showWord} />
          </section>
          <section className="reader-slot" hidden={!readerVisible} aria-label="Quran text">
            <div className="reader-toolbar" role="toolbar" aria-label="Reader tools">
              <div className="toolbar-group" role="group" aria-label="Text size">
                <button type="button" className="icon-btn" onClick={() => setSize(sizeIndex - 1)} disabled={sizeIndex <= 0} aria-label="Smaller text">
                  A−
                </button>
                <span className="toolbar-value">{TEXT_SIZE_LABELS[storageSnap.preferences.textSize]}</span>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setSize(sizeIndex + 1)}
                  disabled={sizeIndex >= TEXT_SIZES.length - 1}
                  aria-label="Larger text"
                >
                  A+
                </button>
              </div>
              <form
                className="toolbar-group ayah-jump"
                onSubmit={(e) => {
                  e.preventDefault();
                  jumpToAyah();
                }}
              >
                <label htmlFor="ayah-jump-input">Go to Ayah</label>
                <input
                  id="ayah-jump-input"
                  inputMode="numeric"
                  placeholder="89:1"
                  value={ayahQuery}
                  onChange={(e) => setAyahQuery(e.target.value)}
                />
                <button type="submit" className="btn btn-small">
                  Go
                </button>
              </form>
              <button
                type="button"
                className={focusMode ? "btn btn-small is-active" : "btn btn-small"}
                aria-pressed={focusMode}
                onClick={() => setFocusMode((f) => !f)}
              >
                {focusMode ? "Exit focus" : "Focus mode"}
              </button>
              {ayahMessage ? (
                <p className="toolbar-message" role="status">
                  {ayahMessage}
                </p>
              ) : null}
            </div>
            <p className="reader-tip">Tip: click any word to see its reference and any marks from this session.</p>
            <div className="reader-click" onClick={onReaderClick}>
              <QuranReader
                onPassageChange={setPassageId}
                tracking={tracking}
                savedPosition={savedPosition}
                openRequest={openRequest}
              />
            </div>
            {selected ? (
              <>
                <style>{`.passage [data-word-id="${selected.wordId}"]{outline:2px solid var(--gold);outline-offset:3px;border-radius:4px}`}</style>
                <WordInspector
                  word={selected}
                  marks={selectedMarks}
                  tajweed={selectedTajweed}
                  isConfirmed={tracking?.highlight?.wordId === selected.wordId}
                  onPrev={() => stepWord(-1)}
                  onNext={() => stepWord(1)}
                  onClose={() => setSelected(null)}
                />
              </>
            ) : null}
          </section>
        </div>
      </AppShell>

      {focusMode ? (
        <button type="button" className="focus-exit btn" onClick={() => setFocusMode(false)}>
          <Icon name="close" size={16} /> Exit focus (Esc)
        </button>
      ) : null}
      <div className="toast-region" aria-live="polite">
        {toast ? (
          <div key={toast.id} className={`toast toast-${toast.kind}`} role={toast.kind === "error" ? "alert" : "status"}>
            {toast.text}
            <button type="button" className="icon-btn" onClick={() => setToast(null)} aria-label="Dismiss">
              <Icon name="close" size={16} />
            </button>
          </div>
        ) : null}
      </div>
    </div>
  );
}
