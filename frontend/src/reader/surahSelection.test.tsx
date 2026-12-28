// Single-Surah selection (A8 follow-up): choices come from the A2 Surah list,
// load through the existing passage API, and a passage change never carries an
// old session's highlight. Synthetic fixtures only (letter names, not Quran text).

import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { ApiError, fetchPassage, type FetchLike } from "../api/client.ts";
import { trackingSummary } from "../recitation/liveHighlight.ts";
import { initialSnapshot, type RecitationSnapshot } from "../recitation/recitationController.ts";
import { FakeRecitationServer } from "../test-support/fakeRecitationServer.ts";
import { jsonResponse, makePassage, surahList } from "../test-support/fixtures.ts";
import { buildPassagePresets, buildPassageView, buildSurahPresets, type PassagePreset } from "./passageModel.ts";
import { describeLoadError, displayedPassageId, ReaderView } from "./QuranReader.tsx";
import { initialReaderState, readerReducer, type ReaderState } from "./readerState.ts";

const noop = () => {};
const surahs = surahList();
const surahPresets = buildSurahPresets(surahs.surahs);
const [, juz30] = buildPassagePresets(surahs.surahs);
const preset = (n: number): PassagePreset => {
  const found = surahPresets.find((p) => p.key === `surah-${n}`);
  assert.ok(found, `no preset for Surah ${n}`);
  return found;
};
const ready: ReaderState = { surahs: { status: "ready", data: surahs }, passage: { status: "idle" } };

function render(state: ReaderState): string {
  return renderToStaticMarkup(<ReaderView state={state} onSelectPreset={noop} onRetrySurahs={noop} />);
}

/** A whole-Surah fixture passage with `count` Ayahs of two synthetic words each. */
function surahPassage(n: number, count: number) {
  const ayahs = Array.from({ length: count }, (_, i) => ({ surah: n, ayah: i + 1, text: `أَلِفٌ بَاءٌ${i + 1}` }));
  return makePassage(`${n}:1-${n}:${count}`, ayahs);
}

// -- Choices ----------------------------------------------------------------------------

test("one choice per Surah (D-056), with its range taken from the API's Ayah count", () => {
  const inScope = surahPresets.filter((p) => p.recitable);
  assert.deepEqual(
    inScope.map((p) => p.surahNumbers[0]),
    [1, ...Array.from({ length: 37 }, (_, i) => 78 + i)],
  );
  assert.ok(surahPresets.every((p) => p.recitable === surahs.surahs.find((s) => s.surah_number === p.surahNumbers[0])?.in_mvp_scope));
  for (const p of surahPresets) {
    const summary = surahs.surahs.find((s) => s.surah_number === p.surahNumbers[0]);
    assert.ok(summary);
    assert.equal(p.passageId, `${summary.surah_number}:1-${summary.surah_number}:${summary.ayah_count}`);
    assert.equal(p.ayahCount, summary.ayah_count);
    assert.equal(p.label, `Surah ${summary.surah_number}`); // no name sent, so none is shown
  }
  assert.equal(preset(114).passageId, "114:1-114:6");
});

test("out-of-scope Surahs are readable but not recitable; missing or empty ones are never offered", () => {
  const list = surahList({ outOfScope: [90], omit: [100] }).surahs;
  const presets = buildSurahPresets(list);
  const keys = presets.map((p) => p.key);
  assert.equal(presets.find((p) => p.key === "surah-90")?.recitable, false);
  assert.ok(!keys.includes("surah-100"));
  const broken = list.map((s) => (s.surah_number === 112 ? { ...s, ayah_count: 0 } : s));
  assert.ok(!buildSurahPresets(broken).some((p) => p.key === "surah-112"));
  assert.deepEqual(buildSurahPresets([]), []);
});

test("the selector is shown above the text with every supported Surah and no others", () => {
  const html = render(ready);
  assert.ok(html.indexOf('class="surah-selector"') < html.indexOf("Select Al-Fatiha, Juz 30 or a single Surah"));
  assert.match(html, /<label for="surah-select">Read a single Surah<\/label>/);
  const options = [...html.matchAll(/<option value="(surah-\d+)" data-passage-id="([^"]+)">([^<]+)<\/option>/g)];
  assert.equal(options.length, 114);
  assert.deepEqual(options[77].slice(1), ["surah-78", `78:1-78:${preset(78).ayahCount}`, `Surah 78 · ${preset(78).ayahCount} Ayahs`]);
  assert.match(html, /Choose a Surah…/);
  assert.match(options[1][3], /reading only/); // Surah 2 can be read, not recited
});

test("the selector shows the selected Surah, and a preset choice resets it", () => {
  const html = render({ ...ready, passage: { status: "loading", preset: preset(112), requestId: 1 } });
  assert.match(html, /<option value="surah-112" data-passage-id="112:1-112:\d+" selected="">/);
  assert.match(html, /Loading Surah 112/);
  const juz = render({ ...ready, passage: { status: "loading", preset: juz30, requestId: 2 } });
  assert.doesNotMatch(juz, /value="surah-\d+" data-passage-id="[^"]+" selected=""/);
  assert.match(juz, /<option value="" disabled="" selected="">Choose a Surah…<\/option>/);
  assert.match(juz, /aria-pressed="true" data-passage-id="78:1-114:6"/); // the Juz 30 preset still works
});

test("the existing Al-Fatiha and Juz 30 presets are unchanged", () => {
  assert.deepEqual(
    buildPassagePresets(surahs.surahs).map((p) => [p.key, p.passageId]),
    [
      ["al-fatiha", "1:1-1:7"],
      ["juz-30", "78:1-114:6"],
    ],
  );
});

// -- Loading a Surah ----------------------------------------------------------------------

test("selecting a Surah requests its complete range from the existing passage API", async () => {
  const requested: string[] = [];
  const fetchImpl: FetchLike = async (input) => {
    requested.push(String(input));
    return jsonResponse(surahPassage(112, 4));
  };
  const surah112 = { ...preset(112), passageId: "112:1-112:4" };
  const passage = await fetchPassage(fetchImpl, surah112.passageId);
  assert.deepEqual(requested, ["/api/v1/passages/112:1-112:4"]);
  assert.equal(passage.passage_id, "112:1-112:4");
});

test("a loaded Surah shows every Ayah from the first to the last, with API IDs", () => {
  const passage = surahPassage(112, 4);
  const view = buildPassageView(passage);
  const html = render({ ...ready, passage: { status: "ready", preset: preset(112), view } });
  const ayahIds = [...html.matchAll(/<li class="ayah" data-ayah-id="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(ayahIds, ["112:1", "112:2", "112:3", "112:4"]);
  const sections = [...html.matchAll(/<section class="surah" data-surah-number="(\d+)"/g)].map((m) => m[1]);
  assert.deepEqual(sections, ["112"]);
  assert.match(html, /4 Ayahs · 8 words · passage 112:1-112:4/);
  assert.equal(displayedPassageId({ ...ready, passage: { status: "ready", preset: preset(112), view } }), "112:1-112:4");
});

test("switching between Surahs, and between a Surah and Juz 30, shows only the latest choice", () => {
  let state = readerReducer(ready, { type: "passage/requested", preset: preset(112), requestId: 1 });
  state = readerReducer(state, { type: "passage/requested", preset: preset(113), requestId: 2 });
  // The slow answer for Surah 112 arrives after Surah 113 was chosen: ignored.
  state = readerReducer(state, { type: "passage/loaded", requestId: 1, view: buildPassageView(surahPassage(112, 4)) });
  assert.equal(displayedPassageId(state), null);
  state = readerReducer(state, { type: "passage/loaded", requestId: 2, view: buildPassageView(surahPassage(113, 5)) });
  assert.equal(displayedPassageId(state), "113:1-113:5");
  state = readerReducer(state, { type: "passage/requested", preset: juz30, requestId: 3 });
  assert.equal(displayedPassageId(state), null); // nothing is tracked while the passage is replaced
  state = readerReducer(state, { type: "passage/requested", preset: preset(114), requestId: 4 });
  state = readerReducer(state, { type: "passage/loaded", requestId: 4, view: buildPassageView(surahPassage(114, 6)) });
  assert.equal(displayedPassageId(state), "114:1-114:6");
  assert.equal(state.passage.status === "ready" && state.passage.preset.key, "surah-114");
});

test("an API error for a Surah is shown with a retry, and no text is displayed", () => {
  const message = describeLoadError(new ApiError("This passage is outside the supported scope.", 422, "OUT_OF_MVP_SCOPE"));
  const html = render({ ...ready, passage: { status: "error", preset: preset(90), message } });
  assert.match(html, /role="alert"/);
  assert.match(html, /Surah 90 could not be loaded\. This passage is outside the supported scope\./);
  assert.match(html, /Try again/);
  assert.doesNotMatch(html, /class="ayahs"/);
  const failed = readerReducer(
    readerReducer(initialReaderState, { type: "passage/requested", preset: preset(112), requestId: 1 }),
    { type: "passage/failed", requestId: 1, message: "Request failed (HTTP 500)." },
  );
  assert.equal(displayedPassageId(failed), null); // no session can target a failed load
});

// -- Highlight across passage changes ----------------------------------------------------------

function sessionFor(passageId: string, sessionId: string): RecitationSnapshot {
  const server = new FakeRecitationServer();
  return {
    ...initialSnapshot,
    phase: "idle",
    session: { ...server.session(), passage_id: passageId, session_id: sessionId },
    confirmed: { position: 2, wordId: `${passageId.split(":")[0]}:2:1`, sequence: 3 },
    latestStatus: "POSITION_AVAILABLE",
  };
}

test("changing to another Surah clears the previous session's highlight", () => {
  const old = sessionFor("112:1-112:4", "aaaaaaaa-0000-4000-8000-000000000001");
  assert.notEqual(trackingSummary(old, "112:1-112:4")?.highlight, null);
  assert.equal(trackingSummary(old, "113:1-113:5"), null);
  assert.equal(trackingSummary(old, "78:1-114:6"), null);
});

test("re-selecting the same passage does not bring back a retired session's highlight", () => {
  const old = sessionFor("1:1-1:7", "aaaaaaaa-0000-4000-8000-000000000002");
  // Al-Fatiha preset -> Surah 1 in the selector: the same passage ID, a new selection.
  assert.equal(trackingSummary(old, "1:1-1:7", old.session?.session_id ?? null), null);
  // A new session for the newly selected passage is tracked normally.
  const fresh = sessionFor("1:1-1:7", "aaaaaaaa-0000-4000-8000-000000000003");
  assert.equal(trackingSummary({ ...fresh, phase: "recording" }, "1:1-1:7", old.session?.session_id ?? null)?.highlight?.mode, "live");
});
