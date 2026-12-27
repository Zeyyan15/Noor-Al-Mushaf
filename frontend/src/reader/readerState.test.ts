import assert from "node:assert/strict";
import { test } from "node:test";

import { crossSurahPassage, surahList } from "../test-support/fixtures.ts";
import { buildPassagePresets, buildPassageView } from "./passageModel.ts";
import { initialReaderState, readerReducer, type ReaderState } from "./readerState.ts";

const [fatiha, juz30] = buildPassagePresets(surahList().surahs);
const view = buildPassageView(crossSurahPassage());

test("the reader starts loading the Surah list with no passage selected", () => {
  assert.deepEqual(initialReaderState, { surahs: { status: "loading" }, passage: { status: "idle" } });
});

test("Surah list loads, fails and retries", () => {
  const data = surahList();
  let state: ReaderState = readerReducer(initialReaderState, { type: "surahs/failed", message: "down" });
  assert.deepEqual(state.surahs, { status: "error", message: "down" });
  state = readerReducer(state, { type: "surahs/loading" });
  assert.deepEqual(state.surahs, { status: "loading" });
  state = readerReducer(state, { type: "surahs/loaded", data });
  assert.deepEqual(state.surahs, { status: "ready", data });
});

test("a passage request moves through loading to ready", () => {
  let state = readerReducer(initialReaderState, { type: "passage/requested", preset: fatiha, requestId: 1 });
  assert.deepEqual(state.passage, { status: "loading", preset: fatiha, requestId: 1 });
  state = readerReducer(state, { type: "passage/loaded", requestId: 1, view });
  assert.deepEqual(state.passage, { status: "ready", preset: fatiha, view });
});

test("a failed passage request keeps its preset for retry", () => {
  let state = readerReducer(initialReaderState, { type: "passage/requested", preset: juz30, requestId: 4 });
  state = readerReducer(state, { type: "passage/failed", requestId: 4, message: "offline" });
  assert.deepEqual(state.passage, { status: "error", preset: juz30, message: "offline" });
});

test("a response for an earlier selection is ignored", () => {
  let state = readerReducer(initialReaderState, { type: "passage/requested", preset: fatiha, requestId: 1 });
  state = readerReducer(state, { type: "passage/requested", preset: juz30, requestId: 2 });
  const stale = readerReducer(state, { type: "passage/loaded", requestId: 1, view });
  assert.equal(stale, state);
  const staleFail = readerReducer(state, { type: "passage/failed", requestId: 1, message: "x" });
  assert.equal(staleFail, state);
  const current = readerReducer(state, { type: "passage/loaded", requestId: 2, view });
  assert.equal(current.passage.status, "ready");
  assert.equal(current.passage.status === "ready" && current.passage.preset.key, "juz-30");
});

test("a late response after the passage is already ready is ignored", () => {
  let state = readerReducer(initialReaderState, { type: "passage/requested", preset: fatiha, requestId: 1 });
  state = readerReducer(state, { type: "passage/loaded", requestId: 1, view });
  assert.equal(readerReducer(state, { type: "passage/failed", requestId: 1, message: "x" }), state);
});
