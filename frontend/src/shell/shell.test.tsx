import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import type { SessionResponse, TajweedResult } from "../api/contracts.ts";
import { initialSnapshot, emptyStats, type RecitationSnapshot } from "../recitation/recitationController.ts";
import { AppShell } from "./AppShell.tsx";
import { Dashboard, ProgressPage, TajweedPage, WordInspector, LiveStatusCard } from "./pages.tsx";
import {
  addSession,
  loadTheme,
  parseRoute,
  passageLabel,
  recordingState,
  resolveTheme,
  ROUTES,
  routeHash,
  saveTheme,
  sessionRecord,
  THEME_KEY,
  visitTotals,
  type SessionRecord,
} from "./shellModel.ts";

const noop = () => {};

function session(kind: "SCRIPTED" | "CTC_BASELINE" = "SCRIPTED", id = "s-1"): SessionResponse {
  return {
    session_id: id,
    passage_id: "1:1-1:7",
    provider: { kind, disclosure_label: kind === "SCRIPTED" ? "TEST MODE" : "Real" },
  } as unknown as SessionResponse;
}

function snap(patch: Partial<RecitationSnapshot>): RecitationSnapshot {
  return { ...initialSnapshot, ...patch };
}

function memoryStore(): { getItem(k: string): string | null; setItem(k: string, v: string): void; removeItem(k: string): void } {
  const m = new Map<string, string>();
  return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => void m.set(k, v), removeItem: (k) => void m.delete(k) };
}

const result = (outcome: TajweedResult["outcome"], rule = "MADD_MUTTASIL", word = "110:1:6"): TajweedResult => ({
  word_id: word,
  rule,
  rule_name: rule === "MADD_MUTTASIL" ? "Madd muttasil" : "Madd lazim",
  outcome,
  measured_counts: 1.6,
  required_counts: 4,
  evidence: "The vowel was held about as long as your natural madd.",
  guidance: "Lengthen the vowel before the hamza.",
  validated: false,
});

// -- routes ---------------------------------------------------------------------------

test("hash routes parse to known pages and fall back to the dashboard", () => {
  for (const r of ROUTES) assert.equal(parseRoute(routeHash(r)), r);
  assert.equal(parseRoute(""), "dashboard");
  assert.equal(parseRoute("#/nowhere"), "dashboard");
  assert.equal(parseRoute("#live"), "live");
  assert.equal(parseRoute("#/reader?x=1"), "reader");
});

// -- theme ------------------------------------------------------------------------------

test("theme is stored locally and system follows the browser preference", () => {
  const store = memoryStore();
  assert.equal(loadTheme(store), "system");
  saveTheme(store, "dark");
  assert.equal(store.getItem(THEME_KEY), "dark");
  assert.equal(loadTheme(store), "dark");
  store.setItem(THEME_KEY, "neon");
  assert.equal(loadTheme(store), "system");
  assert.equal(loadTheme(null), "system");
  assert.equal(resolveTheme("system", true), "dark");
  assert.equal(resolveTheme("system", false), "light");
  assert.equal(resolveTheme("light", true), "light");
});

// -- recording state -----------------------------------------------------------------------

test("recording state follows the real phase and status only", () => {
  assert.equal(recordingState(initialSnapshot).key, "ready");
  assert.equal(recordingState(snap({ phase: "starting" })).key, "connecting");
  assert.equal(recordingState(snap({ phase: "resuming" })).key, "connecting");
  const listening = recordingState(snap({ phase: "recording" }));
  assert.equal(listening.key, "listening");
  assert.equal(listening.micLive, true);
  assert.equal(recordingState(snap({ phase: "recording", latestStatus: "UNCERTAIN" })).key, "uncertain");
  assert.equal(
    recordingState(snap({ phase: "recording", counts: { ...initialSnapshot.counts, pending: 2 } })).key,
    "processing",
  );
  const paused = recordingState(snap({ phase: "paused" }));
  assert.equal(paused.key, "paused");
  assert.equal(paused.micLive, false);
  const failed = recordingState(snap({ phase: "failed", failure: { message: "Server gone." } as RecitationSnapshot["failure"] }));
  assert.equal(failed.key, "error");
  assert.equal(failed.detail, "Server gone.");
  assert.equal(recordingState(snap({ stats: { ...emptyStats(), ended: true } })).key, "completed");
});

// -- session history ----------------------------------------------------------------------

test("a session record exists only after Stop and marks TEST MODE", () => {
  assert.equal(sessionRecord(snap({ session: session() }), 1), null);
  const ended = snap({
    session: session(),
    stats: { passageId: "1:1-1:7", statusCounts: { POSITION_AVAILABLE: 3 }, trackedPositions: [0, 1, 2], audioSeconds: 12, ended: true },
  });
  const rec = sessionRecord(ended, 5);
  assert.ok(rec);
  assert.equal(rec.testMode, true);
  assert.equal(rec.wordsTracked, 3);
  assert.equal(rec.tajweed, null, "no Tajweed tally without an available report");
  const withReport = sessionRecord(
    {
      ...ended,
      session: session("CTC_BASELINE"),
      tajweed: {
        kind: "ok",
        report: { session_id: "s-1", available: true, reason: null, results: [result("POSSIBLE_ISSUE")], rules_assessed: [], rules_not_assessed: {} },
      },
    },
    5,
  );
  assert.equal(withReport?.testMode, false);
  assert.equal(withReport?.tajweed?.POSSIBLE_ISSUE, 1);
});

test("history de-duplicates by session, keeps newest first and sums the visit", () => {
  const r = (id: string, passage: string, secs: number): SessionRecord => ({
    sessionId: id,
    passageId: passage,
    endedAt: 0,
    audioSeconds: secs,
    wordsTracked: 2,
    statusCounts: {},
    marks: 0,
    testMode: true,
    tajweed: null,
  });
  let h = addSession([], r("a", "1:1-1:7", 10));
  h = addSession(h, r("b", "78:1-114:6", 5));
  h = addSession(h, r("a", "1:1-1:7", 12));
  assert.deepEqual(
    h.map((x) => x.sessionId),
    ["a", "b"],
  );
  assert.deepEqual(visitTotals(h), { sessions: 2, audioSeconds: 17, wordsTracked: 4, passages: 2 });
  const many = Array.from({ length: 25 }, (_, i) => r(String(i), "1:1-1:7", 1)).reduce((acc, x) => addSession(acc, x), [] as SessionRecord[]);
  assert.equal(many.length, 20);
});

test("passage labels name no Surah (no approved source for names)", () => {
  assert.equal(passageLabel("1:1-1:7"), "Al-Fatiha (1:1–1:7)");
  assert.equal(passageLabel("78:1-114:6"), "Juz 30 (78:1–114:6)");
  assert.equal(passageLabel("89:1-89:30"), "Surah 89 (89:1–89:30)");
  assert.equal(passageLabel(null), "No passage");
});

// -- shell rendering ------------------------------------------------------------------------

function renderShell(route: Parameters<typeof AppShell>[0]["route"], extra: Partial<Parameters<typeof AppShell>[0]> = {}) {
  return renderToStaticMarkup(
    <AppShell
      route={route}
      collapsed={false}
      drawerOpen={false}
      theme="system"
      recording={recordingState(initialSnapshot)}
      testMode={false}
      onToggleCollapsed={noop}
      onDrawer={noop}
      onTheme={noop}
      onNavigate={noop}
      {...extra}
    >
      <p>page body</p>
    </AppShell>,
  );
}

test("shell lists all six pages and marks the current one", () => {
  const html = renderShell("tajweed");
  for (const label of ["Dashboard", "Quran Reader", "Recitation Library", "Live Recitation", "Tajweed Feedback", "Learning Progress", "Settings"]) {
    assert.ok(html.includes(label), label);
  }
  assert.match(html, /href="#\/tajweed"[^>]*aria-current="page"/);
  assert.ok(html.includes("page body"));
  assert.ok(html.includes('aria-label="Colour theme"'));
  assert.ok(html.includes("Skip to content"));
  assert.ok(!html.includes("session-pill"), "no session pill while ready");
});

test("shell shows the live session pill and the TEST MODE note only when true", () => {
  const html = renderShell("dashboard", { recording: recordingState(snap({ phase: "recording" })), testMode: true });
  assert.ok(html.includes("session-pill-listening"));
  assert.ok(html.includes("TEST MODE server"));
  assert.ok(!renderShell("dashboard").includes("TEST MODE"));
});

// -- pages --------------------------------------------------------------------------------

test("dashboard shows honest empty states without saved data or sessions", () => {
  const html = renderToStaticMarkup(
    <Dashboard
      saving={false}
      savedItems={[]}
      history={[]}
      recording={recordingState(initialSnapshot)}
      currentPassage={null}
      onNavigate={noop}
      onOpenPassage={noop}
    />,
  );
  assert.ok(html.includes("Saving is off"));
  assert.ok(html.includes("No sessions yet"));
  assert.ok(html.includes("Madd muttasil"));
  assert.ok(!/\d+%/.test(html), "no accuracy or percentage figures are invented");
});

test("dashboard continue card uses the newest saved position", () => {
  const html = renderToStaticMarkup(
    <Dashboard
      saving
      savedItems={[
        { passage_id: "1:1-1:7", last_valid_position: 3, last_valid_word_id: "1:2:2", saved_at: "2026-12-01T10:00:00Z" },
        { passage_id: "89:1-89:30", last_valid_position: 9, last_valid_word_id: "89:3:1", saved_at: "2026-12-20T10:00:00Z" },
      ]}
      history={[]}
      recording={recordingState(initialSnapshot)}
      currentPassage="1:1-1:7"
      onNavigate={noop}
      onOpenPassage={noop}
    />,
  );
  assert.ok(html.includes("Surah 89 (89:1–89:30)"));
  assert.ok(html.includes("Surah 89, Ayah 3, word 1"));
  assert.ok(html.includes("Continue where I stopped"));
});

test("progress page says activity is not proficiency and hides Tajweed tallies without reports", () => {
  const html = renderToStaticMarkup(<ProgressPage saving savedItems={[]} history={[]} onOpenPassage={noop} />);
  assert.ok(html.includes("activity, not proficiency"));
  assert.ok(html.includes("No Tajweed results"));
  assert.ok(html.includes("No saved positions"));
});

test("Tajweed page lists the supported scope and says TEST MODE is not assessed", () => {
  const html = renderToStaticMarkup(<TajweedPage snapshot={snap({ session: session() })} onShowWord={noop} />);
  for (const name of ["Madd muttasil", "Madd lazim", "Madd munfasil", "Ghunnah", "Qalqalah"]) assert.ok(html.includes(name), name);
  assert.ok(html.includes("TEST MODE does not listen"));
  assert.ok(!html.includes("observation-card"));
});

test("Tajweed page shows real report results without counts unless a possible issue", () => {
  const report = {
    session_id: "s-1",
    available: true,
    reason: null,
    results: [result("NO_ISSUE_DETECTED"), result("POSSIBLE_ISSUE", "MADD_LAZIM", "112:1:1")],
    rules_assessed: ["MADD_MUTTASIL", "MADD_LAZIM"],
    rules_not_assessed: {},
  };
  const html = renderToStaticMarkup(
    <TajweedPage snapshot={snap({ session: session("CTC_BASELINE"), tajweed: { kind: "ok", report } })} onShowWord={noop} />,
  );
  assert.ok(html.includes("1 / 2"));
  assert.ok(html.includes("No issue detected within this check"));
  assert.ok(!html.includes("counts measured"), "no count figure for a no-issue result");
  assert.ok(html.includes("Show this word in the text"));
});

test("Tajweed page shows the server's reason when the report is unavailable", () => {
  const report = { session_id: "s", available: false, reason: "Real recognition is not active.", results: [], rules_assessed: [], rules_not_assessed: {} };
  const html = renderToStaticMarkup(<TajweedPage snapshot={snap({ session: session("CTC_BASELINE"), tajweed: { kind: "ok", report } })} onShowWord={noop} />);
  assert.ok(html.includes("Not assessed"));
  assert.ok(html.includes("Real recognition is not active."));
});

test("live status card names the state and flags TEST MODE", () => {
  const html = renderToStaticMarkup(
    <LiveStatusCard recording={recordingState(snap({ phase: "paused" }))} snapshot={snap({ phase: "paused", session: session() })} />,
  );
  assert.ok(html.includes("Paused"));
  assert.ok(html.includes("TEST MODE"));
  assert.match(html, /class="is-current">Paused/);
});

test("word inspector shows the canonical word, its ID and marks as possible, not confirmed", () => {
  const html = renderToStaticMarkup(
    <WordInspector
      word={{ passageId: "1:1-1:7", wordId: "1:5:2", position: 18, text: "WORD" }}
      marks={[{ kind: "skipped", position: 18, wordId: "1:5:2", sequence: 4, fromPosition: null, fromWordId: null }]}
      tajweed={[]}
      isConfirmed={false}
      onPrev={noop}
      onNext={noop}
      onClose={noop}
    />,
  );
  assert.ok(html.includes("WORD"));
  assert.ok(html.includes("1:5:2"));
  assert.ok(html.includes("Not heard"));
  assert.ok(html.includes("Possible, not confirmed"));
});

test("live status card labels real recognition as not validated and shows the confirmed word", () => {
  const real = snap({ phase: "recording", session: session("CTC_BASELINE") });
  const realKind = { ...real, session: { ...real.session!, provider: { ...real.session!.provider, kind: "TEMPORARY_BASELINE" } } } as RecitationSnapshot;
  const html = renderToStaticMarkup(
    <LiveStatusCard recording={recordingState(realKind)} snapshot={realKind} currentWord={{ wordId: "112:2:2", text: "WORD" }} />,
  );
  assert.ok(html.includes("Real speech recognition · not validated"));
  assert.ok(!html.includes("TEST MODE"));
  assert.ok(html.includes("WORD"));
  assert.ok(html.includes("Surah 112, Ayah 2, word 2"));
  const none = renderToStaticMarkup(<LiveStatusCard recording={recordingState(realKind)} snapshot={realKind} />);
  assert.ok(none.includes("None yet. The highlight moves only when a word is confirmed."));
});
