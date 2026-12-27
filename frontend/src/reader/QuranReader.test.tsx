import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { ApiError } from "../api/client.ts";
import { crossSurahPassage, DECOMPOSED_MADDAH, surahList } from "../test-support/fixtures.ts";
import { buildPassagePresets, buildPassageView, PassageIntegrityError } from "./passageModel.ts";
import { describeLoadError, ReaderView, SERVER_NOT_RESPONDING_MESSAGE } from "./QuranReader.tsx";
import { initialReaderState, type ReaderState } from "./readerState.ts";

const noop = () => {};
const surahs = surahList();
const [fatiha, juz30] = buildPassagePresets(surahs.surahs);

function render(state: ReaderState): string {
  return renderToStaticMarkup(<ReaderView state={state} onSelectPreset={noop} onRetrySurahs={noop} />);
}

function stripTags(html: string): string {
  return html.replace(/<[^>]+>/g, "");
}

const ready: ReaderState = { surahs: { status: "ready", data: surahs }, passage: { status: "idle" } };

test("the Surah list loading state is shown", () => {
  const html = render(initialReaderState);
  assert.match(html, /Loading the Surah list/);
  assert.match(html, /Select Al-Fatiha, Juz 30 or a single Surah/);
});

test("a Surah list error is shown as an alert with a retry button", () => {
  const html = render({ ...initialReaderState, surahs: { status: "error", message: "The server could not be reached." } });
  assert.match(html, /role="alert"/);
  assert.match(html, /The Surah list could not be loaded\. The server could not be reached\./);
  assert.match(html, /<button type="button">Try again<\/button>/);
});

test("the Surah list shows in-scope Surah numbers and Ayah counts, without names", () => {
  const html = render(ready);
  const items = [...html.matchAll(/<li data-surah-number="(\d+)">(.*?)<\/li>/g)];
  assert.equal(items.length, 38);
  assert.equal(items[0][1], "1");
  assert.equal(stripTags(items[0][2]), "Surah 17 Ayahs");
  assert.equal(items[37][1], "114");
  assert.equal(stripTags(items[37][2]), "Surah 1146 Ayahs");
  assert.match(html, /76 other Surahs are outside the current scope/);
});

test("both passage choices are offered with their API passage IDs", () => {
  const html = render(ready);
  // The preset buttons (the single-Surah selector's options are tested separately).
  const ids = [...html.matchAll(/<button[^>]*data-passage-id="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(ids, ["1:1-1:7", "78:1-114:6"]);
  assert.match(html, /aria-pressed="false"/);
});

test("the selected passage is marked pressed while it loads", () => {
  const html = render({ ...ready, passage: { status: "loading", preset: juz30, requestId: 1 } });
  assert.match(html, /Loading Juz 30/);
  assert.match(html, /aria-pressed="true" data-passage-id="78:1-114:6"/);
  assert.match(html, /aria-busy="true"/);
});

test("a passage error is shown with a retry button", () => {
  const html = render({ ...ready, passage: { status: "error", preset: fatiha, message: "No such Ayah." } });
  assert.match(html, /role="alert"/);
  assert.match(html, /Al-Fatiha could not be loaded\. No such Ayah\./);
  assert.match(html, /Try again/);
});

test("a loaded passage renders RTL Arabic words carrying API IDs and positions", () => {
  const passage = crossSurahPassage();
  const html = render({ ...ready, passage: { status: "ready", preset: juz30, view: buildPassageView(passage) } });

  assert.match(html, /<ol class="ayahs" dir="rtl" lang="ar">/);
  const words = [
    ...html.matchAll(/<span class="word" data-word-id="([^"]+)" data-passage-word-index="(\d+)">([^<]*)<\/span>/g),
  ];
  assert.deepEqual(
    words.map((m) => [m[1], Number(m[2]), m[3]]),
    passage.words.map((w) => [w.word_id, w.passage_word_index, w.display_text]),
  );
});

test("Ayah boundaries are rendered and each Ayah's text is exactly its display text", () => {
  const passage = crossSurahPassage();
  const html = render({ ...ready, passage: { status: "ready", preset: juz30, view: buildPassageView(passage) } });

  const sections = [...html.matchAll(/<section class="surah" data-surah-number="(\d+)"/g)].map((m) => m[1]);
  assert.deepEqual(sections, ["113", "114"]);

  const ayahs = [
    ...html.matchAll(
      /<li class="ayah" data-ayah-id="([^"]+)" data-first-position="(\d+)" data-last-position="(\d+)"><span class="ayah-text">(.*?)<\/span> <span class="ayah-marker" role="img" aria-label="Ayah ([^"]+)">/g,
    ),
  ];
  assert.deepEqual(
    ayahs.map((m) => [m[1], Number(m[2]), Number(m[3]), stripTags(m[4]), m[5]]),
    passage.ayahs.map((a) => [a.ayah_id, a.first_position, a.last_position, a.display_text, a.ayah_id]),
  );
  // The Ayah number marker is outside the canonical text span.
  assert.ok(ayahs.every((m) => !m[4].includes("ayah-marker")));
});

test("rendered Arabic is not normalised", () => {
  const html = render({
    ...ready,
    passage: { status: "ready", preset: juz30, view: buildPassageView(crossSurahPassage()) },
  });
  assert.ok(html.includes(DECOMPOSED_MADDAH));
  assert.ok(!html.includes("آ"));
});

test("load errors are described for the user", () => {
  assert.equal(describeLoadError(new ApiError("No such Ayah.", 404, "PASSAGE_NOT_FOUND")), "No such Ayah.");
  assert.match(describeLoadError(new PassageIntegrityError(["x"])), /integrity check/);
  assert.equal(describeLoadError(new Error("boom")), "Something went wrong while loading.");
  // A10: backend stopped (dev proxy 500/502 page, or no answer at all).
  for (const err of [new ApiError("Request failed (HTTP 500).", 500, null), new ApiError("Request failed (HTTP 502).", 502, null), new ApiError("The server could not be reached.", null, null)]) {
    assert.equal(describeLoadError(err), SERVER_NOT_RESPONDING_MESSAGE);
  }
  // A10: an unexpected server error never shows server text.
  assert.doesNotMatch(describeLoadError(new ApiError("KeyError at line 3", 500, "INTERNAL_ERROR")), /KeyError/);
  // A client-side shape problem keeps its own message.
  assert.match(describeLoadError(new ApiError("The passage response has an unexpected shape.", 200, null)), /unexpected shape/);
});
