// A8: the reader highlights exactly the confirmed word and never alters the text.
// Synthetic fixture passage (letter names, not Quran text).

import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import type { TrackingSummary } from "../recitation/liveHighlight.ts";
import { crossSurahPassage, surahList } from "../test-support/fixtures.ts";
import { buildPassagePresets, buildPassageView } from "./passageModel.ts";
import { ReaderView, trackingLine } from "./QuranReader.tsx";
import type { ReaderState } from "./readerState.ts";

const noop = () => {};
const surahs = surahList();
const [, juz30] = buildPassagePresets(surahs.surahs);
const view = buildPassageView(crossSurahPassage()); // passage "113:4-114:2", 9 words
const state: ReaderState = {
  surahs: { status: "ready", data: surahs },
  passage: { status: "ready", preset: juz30, view },
};

function render(tracking: TrackingSummary | null): string {
  return renderToStaticMarkup(
    <ReaderView state={state} onSelectPreset={noop} onRetrySurahs={noop} tracking={tracking} />,
  );
}

function summary(patch: Partial<TrackingSummary> = {}, highlight: TrackingSummary["highlight"] = null): TrackingSummary {
  return { phase: "recording", status: "WAITING", providerKind: "SCRIPTED", testMode: true, highlight, ...patch };
}

function highlighted(html: string): { wordId: string; position: string; mode: string }[] {
  return [...html.matchAll(/class="word word-highlight word-highlight-(\w+)" data-word-id="([^"]+)" data-passage-word-index="(\d+)"/g)].map(
    (m) => ({ mode: m[1], wordId: m[2], position: m[3] }),
  );
}

/** The passage's text content, with every tag (and so every highlight attribute) removed. */
function passageText(html: string): string {
  const start = html.indexOf('<article class="passage"');
  const body = html.slice(start).replace(/<div class="tracking-bar[\s\S]*?<\/div>/, "");
  return body.replace(/<[^>]+>/g, "");
}

test("without tracking nothing is highlighted and no status bar is shown", () => {
  const html = render(null);
  assert.deepEqual(highlighted(html), []);
  assert.doesNotMatch(html, /tracking-bar/);
});

test("a confirmed position highlights exactly that word, by position and word ID", () => {
  const html = render(
    summary({ status: "POSITION_AVAILABLE" }, { passageId: "113:4-114:2", position: 4, wordId: "113:5:2", mode: "live" }),
  );
  assert.deepEqual(highlighted(html), [{ mode: "live", wordId: "113:5:2", position: "4" }]);
  assert.match(html, /aria-current="true"/);
  assert.equal((html.match(/data-highlight="/g) ?? []).length, 1);
});

test("a later confirmation moves the highlight across a Surah boundary", () => {
  const html = render(
    summary({ status: "POSITION_AVAILABLE" }, { passageId: "113:4-114:2", position: 6, wordId: "114:1:1", mode: "live" }),
  );
  assert.deepEqual(highlighted(html), [{ mode: "live", wordId: "114:1:1", position: "6" }]);
});

test("held and ended highlights are marked differently and are never aria-current", () => {
  const held = render(
    summary({ status: "UNCERTAIN" }, { passageId: "113:4-114:2", position: 4, wordId: "113:5:2", mode: "held" }),
  );
  assert.deepEqual(highlighted(held), [{ mode: "held", wordId: "113:5:2", position: "4" }]);
  assert.doesNotMatch(held, /aria-current/);
  const ended = render(
    summary({ phase: "idle", status: "POSITION_AVAILABLE" }, { passageId: "113:4-114:2", position: 4, wordId: "113:5:2", mode: "ended" }),
  );
  assert.deepEqual(highlighted(ended), [{ mode: "ended", wordId: "113:5:2", position: "4" }]);
  assert.doesNotMatch(ended, /aria-current/);
  assert.match(ended, /Session ended: showing the last confirmed word/);
});

test("a position whose word ID does not match is not highlighted (never guessed)", () => {
  const html = render(summary({}, { passageId: "113:4-114:2", position: 4, wordId: "113:5:3", mode: "live" }));
  assert.deepEqual(highlighted(html), []);
  const outside = render(summary({}, { passageId: "113:4-114:2", position: 99, wordId: "114:9:9", mode: "live" }));
  assert.deepEqual(highlighted(outside), []);
});

test("a highlight for another passage is not shown on this one", () => {
  const html = render(summary({}, { passageId: "1:1-1:7", position: 4, wordId: "113:5:2", mode: "live" }));
  assert.deepEqual(highlighted(html), []);
});

test("highlighting never modifies the Quran text", () => {
  const plain = passageText(render(null));
  for (let position = 0; position < view.totalWords; position += 1) {
    const word = crossSurahPassage().words[position];
    for (const mode of ["live", "held", "ended"] as const) {
      const html = render(summary({}, { passageId: view.passageId, position, wordId: word.word_id, mode }));
      assert.equal(highlighted(html).length, 1);
      assert.equal(passageText(html), plain, `text changed when highlighting ${word.word_id} (${mode})`);
    }
  }
});

test("the status bar is short, shows TEST MODE for scripted sessions and the confirmed word", () => {
  const html = render(
    summary({ status: "UNCERTAIN" }, { passageId: "113:4-114:2", position: 4, wordId: "113:5:2", mode: "held" }),
  );
  assert.match(html, /TEST MODE: scripted, not speech recognition/);
  assert.match(html, /Not sure of the position: last confirmed word kept/);
  assert.match(html, /<span class="tracking-word">113:5:2<\/span>/);
  const real = render(summary({ testMode: false, providerKind: "TEMPORARY_BASELINE" }));
  assert.doesNotMatch(real, /TEST MODE/);
});

test("status lines for every state keep the last confirmed word and claim nothing else", () => {
  const base = summary();
  assert.equal(trackingLine({ ...base, status: "WAITING" }), "Waiting for recitation");
  assert.equal(trackingLine({ ...base, status: "POSITION_AVAILABLE" }), "Following");
  for (const status of ["UNCERTAIN", "OFF_PASSAGE", "INVALID_AUDIO", "PROCESSING_ERROR", "PAUSED"] as const) {
    assert.match(trackingLine({ ...base, status }), /last confirmed word kept/);
  }
  assert.equal(trackingLine({ ...base, phase: "paused", status: "PAUSED" }), "Paused: last confirmed word kept");
  assert.equal(trackingLine({ ...base, phase: "failed" }), "Session ended");
});
