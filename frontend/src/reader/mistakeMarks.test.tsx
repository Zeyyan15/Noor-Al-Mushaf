// F-05: the reader marks flagged words and shows their correct (canonical) text.
// Synthetic fixture passage (letter names, not Quran text).

import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import type { TrackingSummary } from "../recitation/liveHighlight.ts";
import type { MistakeMark } from "../recitation/mistakeMarks.ts";
import { crossSurahPassage, surahList } from "../test-support/fixtures.ts";
import { buildPassagePresets, buildPassageView } from "./passageModel.ts";
import { marksForView, ReaderView, wordsByPosition } from "./QuranReader.tsx";
import type { ReaderState } from "./readerState.ts";

const noop = () => {};
const surahs = surahList();
const [, juz30] = buildPassagePresets(surahs.surahs);
const view = buildPassageView(crossSurahPassage()); // passage "113:4-114:2", 9 words
const state: ReaderState = {
  surahs: { status: "ready", data: surahs },
  passage: { status: "ready", preset: juz30, view },
};
const words = wordsByPosition(view);
const word = (position: number) => {
  const w = words.get(position);
  assert.ok(w, `no word at ${position}`);
  return w;
};

function render(tracking: TrackingSummary | null): string {
  return renderToStaticMarkup(<ReaderView state={state} onSelectPreset={noop} onRetrySurahs={noop} tracking={tracking} />);
}

function mark(kind: MistakeMark["kind"], position: number, extra: Partial<MistakeMark> = {}): MistakeMark {
  return { kind, position, wordId: word(position).wordId, sequence: 1, fromPosition: null, fromWordId: null, ...extra };
}

function summary(mistakes: MistakeMark[], patch: Partial<TrackingSummary> = {}): TrackingSummary {
  return {
    phase: "recording",
    status: "POSITION_AVAILABLE",
    providerKind: "SCRIPTED",
    testMode: true,
    highlight: { passageId: "113:4-114:2", position: 6, wordId: word(6).wordId, mode: "live" },
    mistakes,
    ...patch,
  };
}

/** Marked word elements: position -> data-mark value. */
function marked(html: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const m of html.matchAll(/<span class="[^"]*word-mark[^"]*"[^>]*data-passage-word-index="(\d+)"[^>]*data-mark="([^"]+)"/g)) {
    out[m[1]] = m[2];
  }
  return out;
}

/** Text of the passage body only, with the status line and marked-words list removed. */
function passageText(html: string): string {
  const start = html.indexOf('<section class="surah"');
  return html.slice(start).replace(/<[^>]+>/g, "");
}

test("each mark kind is shown on its own word, by position and word ID", () => {
  const html = render(summary([mark("skipped", 1), mark("unclear", 4), mark("restart", 5, { fromPosition: 7, fromWordId: word(7).wordId })]));
  assert.deepEqual(marked(html), { "1": "skipped", "4": "unclear", "5": "restart" });
  assert.match(html, /word-mark-skipped/);
  assert.match(html, /word-mark-unclear/);
  assert.match(html, /word-mark-restart/);
});

test("a mark whose word ID does not match the word here is dropped", () => {
  const wrong = { ...mark("skipped", 1), wordId: "113:4:9" };
  assert.deepEqual(marksForView([wrong], words), []);
  const html = render(summary([wrong]));
  assert.deepEqual(marked(html), {});
  assert.doesNotMatch(html, /mistake-list/);
  const outside = { ...mark("skipped", 1), position: 99 };
  assert.deepEqual(marksForView([outside], words), []);
});

test("the list shows the correct canonical text for each mark and the TEST MODE note", () => {
  const html = render(summary([mark("skipped", 1), mark("restart", 2, { fromPosition: 5, fromWordId: word(5).wordId })]));
  assert.match(html, /TEST MODE: these marks come from a prepared script, not your recitation/);
  assert.match(html, /not a pronunciation or Tajweed check/);
  assert.ok(html.includes(`expected </span><span class="mistake-arabic" lang="ar" dir="rtl">${word(1).text}</span>`));
  assert.ok(html.includes(word(5).text) && html.includes(word(2).text));
  assert.match(html, /Not heard/);
  assert.match(html, /Went back/);
});

test("for a real provider the TEST MODE note is not shown", () => {
  const html = render(summary([mark("unclear", 3)], { testMode: false, providerKind: "TEMPORARY_BASELINE" }));
  assert.doesNotMatch(html, /TEST MODE/);
  assert.match(html, /Unclear match/);
});

test("no marks: no list and no marked words", () => {
  const html = render(summary([]));
  assert.doesNotMatch(html, /mistake-list/);
  assert.deepEqual(marked(html), {});
  const legacy = render(summary([], { mistakes: undefined }));
  assert.doesNotMatch(legacy, /mistake-list/);
});

test("without tracking (another passage or retired session) nothing is marked", () => {
  const html = render(null);
  assert.deepEqual(marked(html), {});
  assert.doesNotMatch(html, /mistake-list/);
});

test("a mark and the live highlight can sit on the same word", () => {
  const html = render(summary([mark("unclear", 6)]));
  assert.match(html, /class="word word-highlight word-highlight-live word-mark word-mark-unclear"/);
});

test("marks never modify the Quran text", () => {
  const plain = passageText(render(null));
  const all = [0, 1, 2, 3, 4, 5, 6, 7, 8].flatMap((p) => [mark("skipped", p), mark("unclear", p)]);
  const withMarks = passageText(render(summary(all)));
  assert.equal(withMarks, plain);
});

test("the list shows only the five latest marks and says how many more are in the text", () => {
  const all = [0, 1, 2, 3, 4, 5, 6, 7].map((p) => mark("skipped", p));
  const html = render(summary(all));
  assert.equal((html.match(/class="mistake-item /g) ?? []).length, 5);
  assert.match(html, /3 earlier marks are shown in the text/);
  assert.equal(Object.keys(marked(html)).length, 8);
});

test("every entry states its evidence level: no mark is shown as a confirmed mistake", () => {
  const html = render(summary([mark("skipped", 1), mark("unclear", 4), mark("restart", 5, { fromPosition: 7, fromWordId: word(7).wordId })]));
  assert.equal((html.match(/data-evidence="possible"/g) ?? []).length, 2);
  assert.equal((html.match(/data-evidence="information"/g) ?? []).length, 1);
  assert.match(html, /Possible, not confirmed/);
  assert.match(html, /Information, not a mistake/);
  assert.doesNotMatch(html, /[Cc]onfirmed mistake/);
});

test("each entry opens an explanation and the session counts are shown", () => {
  const html = render(summary([mark("skipped", 1), mark("unclear", 4), mark("restart", 5, { fromPosition: 7, fromWordId: word(7).wordId })]));
  assert.equal((html.match(/<details class="mistake-details">/g) ?? []).length, 3);
  assert.match(html, /You may have missed it, or the recognition may have missed it/);
  assert.match(html, /Going back to correct yourself is not a mistake/);
  assert.match(html, /Feedback this session: 2 possible issues \(not confirmed\), 1 note\./);
});

test("the list says what is not assessed: pronunciation, Tajweed and reference Qari", () => {
  const html = render(summary([mark("unclear", 3)], { testMode: false, providerKind: "TEMPORARY_BASELINE" }));
  assert.match(html, /Not assessed yet: pronunciation, Tajweed and comparison with a reference Qari/);
});

test("explanations and evidence labels do not change the Quran text", () => {
  const plain = passageText(render(null));
  assert.equal(passageText(render(summary([mark("skipped", 1), mark("restart", 0, { fromPosition: 3, fromWordId: word(3).wordId })]))), plain);
});

test("D-060: a flagged word shows where it is and the raw letters heard there, labelled as unconfirmed", () => {
  const html = render(
    summary([mark("unclear", 4, { heard: "xyz abc" }), mark("skipped", 1)], { providerKind: "TEMPORARY_BASELINE", testMode: false }),
  );
  const [s, a, w] = word(4).wordId.split(":");
  assert.ok(html.includes(`Surah ${s}, Ayah ${a}, word ${w}`));
  assert.ok(html.includes("heard around here (raw model letters, not a confirmed reading)"));
  assert.ok(html.includes("xyz abc"));
  assert.equal(html.split("raw model letters").length - 1, 1); // only the mark that has heard letters
  assert.deepEqual(marked(html), { "1": "skipped", "4": "unclear" });
});
