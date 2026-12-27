import assert from "node:assert/strict";
import { test } from "node:test";

import type { PassageResponse } from "../api/contracts.ts";
import { crossSurahPassage, DECOMPOSED_MADDAH, makePassage, surahList } from "../test-support/fixtures.ts";
import {
  buildAyahSegments,
  buildPassagePresets,
  buildPassageView,
  PassageIntegrityError,
  validatePassage,
} from "./passageModel.ts";

function clone(passage: PassageResponse): PassageResponse {
  return JSON.parse(JSON.stringify(passage)) as PassageResponse;
}

test("presets request Al-Fatiha and Juz 30 with end Ayahs taken from the Surah list", () => {
  const presets = buildPassagePresets(surahList().surahs);
  assert.deepEqual(
    presets.map((p) => [p.key, p.passageId]),
    [
      ["al-fatiha", "1:1-1:7"],
      ["juz-30", "78:1-114:6"],
    ],
  );
  const juz = presets[1];
  assert.equal(juz.surahNumbers.length, 37);
  assert.equal(juz.surahNumbers[0], 78);
  assert.equal(juz.surahNumbers[36], 114);
  const expectedAyahs = surahList()
    .surahs.filter((s) => s.surah_number >= 78)
    .reduce((sum, s) => sum + s.ayah_count, 0);
  assert.equal(juz.ayahCount, expectedAyahs);
});

test("a preset is omitted when one of its Surahs is missing or out of scope", () => {
  assert.deepEqual(
    buildPassagePresets(surahList({ omit: [90] }).surahs).map((p) => p.key),
    ["al-fatiha"],
  );
  assert.deepEqual(
    buildPassagePresets(surahList({ outOfScope: [1] }).surahs).map((p) => p.key),
    ["juz-30"],
  );
  assert.deepEqual(buildPassagePresets([]), []);
});

test("segments rebuild every Ayah's display text exactly", () => {
  const passage = crossSurahPassage();
  for (const ayah of passage.ayahs) {
    const words = passage.words.slice(ayah.first_position, ayah.last_position + 1);
    const segments = buildAyahSegments(ayah, words);
    assert.equal(segments.map((s) => s.text).join(""), ayah.display_text);
  }
});

test("word IDs and passage positions are copied from the API, in order", () => {
  const passage = crossSurahPassage();
  const view = buildPassageView(passage);
  const rendered = view.groups.flatMap((g) =>
    g.ayahs.flatMap((a) => a.segments.filter((s) => s.kind === "word")),
  );
  assert.deepEqual(
    rendered.map((s) => (s.kind === "word" ? [s.wordId, s.position, s.text] : null)),
    passage.words.map((w) => [w.word_id, w.passage_word_index, w.display_text]),
  );
});

test("Ayah boundaries and Surah grouping follow the API", () => {
  const view = buildPassageView(crossSurahPassage());
  assert.deepEqual(
    view.groups.map((g) => [g.surahNumber, g.ayahs.map((a) => a.ayah.ayah_id)]),
    [
      [113, ["113:4", "113:5"]],
      [114, ["114:1", "114:2"]],
    ],
  );
  assert.equal(view.totalAyahs, 4);
  assert.equal(view.totalWords, 9);
});

test("a non-word token inside an Ayah is kept as text, not turned into a word", () => {
  const view = buildPassageView(crossSurahPassage());
  const ayah = view.groups[0].ayahs[1];
  const textSegments = ayah.segments.filter((s) => s.kind === "text").map((s) => s.text);
  assert.ok(textSegments.includes(" ۞ "));
  assert.equal(ayah.segments.filter((s) => s.kind === "word").length, 3);
});

test("display text is not normalised (decomposed forms survive) and input is not mutated", () => {
  const passage = crossSurahPassage();
  const before = clone(passage);
  const view = buildPassageView(passage);
  assert.deepEqual(passage, before);
  const word = view.groups[0].ayahs[1].segments.find((s) => s.kind === "word" && s.text.startsWith(DECOMPOSED_MADDAH));
  assert.ok(word, "decomposed word should be present verbatim");
  assert.notEqual(word.text, word.text.normalize("NFC"));
});

test("integrity problems are detected and the view refuses to build", () => {
  const badIndex = clone(crossSurahPassage());
  badIndex.words[2].passage_word_index = 7;
  assert.ok(validatePassage(badIndex).some((p) => p.includes("passage_word_index")));

  const badText = clone(crossSurahPassage());
  badText.words[0].display_text = "x";
  assert.ok(validatePassage(badText).some((p) => p.includes("does not match")));

  const badRange = clone(crossSurahPassage());
  badRange.ayahs[1].first_position += 1;
  assert.ok(validatePassage(badRange).length > 0);

  const badCount = clone(crossSurahPassage());
  badCount.total_words += 1;
  assert.ok(validatePassage(badCount).some((p) => p.includes("total_words")));

  assert.throws(() => buildPassageView(badText), PassageIntegrityError);
  assert.deepEqual(validatePassage(crossSurahPassage()), []);
});

test("a single-Ayah passage builds one group", () => {
  const view = buildPassageView(makePassage("1:1-1:1", [{ surah: 1, ayah: 1, text: "أَلِفٌ" }]));
  assert.equal(view.groups.length, 1);
  assert.equal(view.groups[0].ayahs[0].segments.length, 1);
});
