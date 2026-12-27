// A11: the saved "where you stopped" marker is separate from the live highlight,
// applies only to its own passage, and never alters the text.
// Synthetic fixture passage (letter names, not Quran text).

import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import type { TrackingSummary } from "../recitation/liveHighlight.ts";
import { crossSurahPassage, surahList } from "../test-support/fixtures.ts";
import { buildPassagePresets, buildPassageView } from "./passageModel.ts";
import { ReaderView, savedForView, type SavedPosition } from "./QuranReader.tsx";
import type { ReaderState } from "./readerState.ts";

const noop = () => {};
const surahs = surahList();
const [, juz30] = buildPassagePresets(surahs.surahs);
const view = buildPassageView(crossSurahPassage()); // passage "113:4-114:2", 9 words
const state: ReaderState = {
  surahs: { status: "ready", data: surahs },
  passage: { status: "ready", preset: juz30, view },
};
const saved: SavedPosition = { passageId: "113:4-114:2", position: 4, wordId: "113:5:2", savedAt: "2026-12-25T10:05:00Z" };

function render(savedPosition: SavedPosition | null, tracking: TrackingSummary | null = null): string {
  return renderToStaticMarkup(
    <ReaderView state={state} onSelectPreset={noop} onRetrySurahs={noop} tracking={tracking} savedPosition={savedPosition} />,
  );
}

const savedWords = (html: string) => [...html.matchAll(/data-word-id="([^"]+)" data-passage-word-index="(\d+)"[^>]*data-saved="true"/g)].map((m) => m[1]);

function text(html: string): string {
  const start = html.indexOf('<article class="passage"');
  return html
    .slice(start)
    .replace(/<div class="saved-banner[\s\S]*?<\/div>/, "")
    .replace(/<[^>]+>/g, "");
}

test("a saved position marks exactly its word and shows a 'where you stopped' banner", () => {
  const html = render(saved);
  assert.deepEqual(savedWords(html), ["113:5:2"]);
  assert.match(html, /class="word word-saved"/);
  assert.match(html, /Where you stopped last time: word 113:5:2/);
  assert.match(html, /does not start the microphone/);
  assert.doesNotMatch(html, /word-highlight/, "a saved position is not a live highlight");
  assert.doesNotMatch(html, /aria-current/);
});

test("no achievement or proficiency wording is used", () => {
  const html = render(saved).toLowerCase();
  for (const word of ["memoris", "memoriz", "proficien", "fluen", "score", "complete", "achiev", "mastered"]) {
    assert.ok(!html.includes(word), word);
  }
});

test("the saved marker never alters the canonical text", () => {
  assert.equal(text(render(saved)), text(render(null)));
});

test("a saved position for another passage, or with a mismatched word ID, shows nothing", () => {
  for (const other of [
    { ...saved, passageId: "1:1-1:7" },
    { ...saved, wordId: "113:5:1" },
    { ...saved, position: 99 },
  ]) {
    assert.equal(savedForView(view, other), null);
    const html = render(other);
    assert.deepEqual(savedWords(html), []);
    assert.doesNotMatch(html, /saved-banner/);
  }
});

function wordIdAt(position: number): string {
  for (const group of view.groups)
    for (const ayahView of group.ayahs)
      for (const segment of ayahView.segments)
        if (segment.kind === "word" && segment.position === position) return segment.wordId;
  throw new Error(`no word at ${position}`);
}

test("saved marker and live highlight are distinct and can coexist", () => {
  const liveId = wordIdAt(6);
  const tracking: TrackingSummary = {
    phase: "recording",
    status: "POSITION_AVAILABLE",
    providerKind: "SCRIPTED",
    testMode: true,
    highlight: { passageId: "113:4-114:2", position: 6, wordId: liveId, mode: "live" },
  };
  const html = render(saved, tracking);
  assert.deepEqual(savedWords(html), ["113:5:2"]);
  assert.match(html, new RegExp(`class="word word-highlight word-highlight-live" data-word-id="${liveId}"`));
  // Same word: both classes on one element.
  const same = render(saved, { ...tracking, highlight: { ...tracking.highlight!, position: 4, wordId: "113:5:2" } });
  assert.match(same, /class="word word-highlight word-highlight-live word-saved"/);
});
