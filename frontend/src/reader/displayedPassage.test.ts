// A6: the reader reports which passage is on screen so a session can use it.
import assert from "node:assert/strict";
import { test } from "node:test";

import { crossSurahPassage, surahList } from "../test-support/fixtures.ts";
import { buildPassagePresets, buildPassageView } from "./passageModel.ts";
import { displayedPassageId } from "./QuranReader.tsx";
import { initialReaderState, readerReducer } from "./readerState.ts";

const [preset] = buildPassagePresets(surahList().surahs);

test("no passage is reported until one is displayed", () => {
  assert.equal(displayedPassageId(initialReaderState), null);
  const loading = readerReducer(initialReaderState, { type: "passage/requested", preset, requestId: 1 });
  assert.equal(displayedPassageId(loading), null);
  const failed = readerReducer(loading, { type: "passage/failed", requestId: 1, message: "x" });
  assert.equal(displayedPassageId(failed), null);
});

test("the displayed passage ID is the API's own passage_id", () => {
  const loading = readerReducer(initialReaderState, { type: "passage/requested", preset, requestId: 1 });
  const view = buildPassageView(crossSurahPassage());
  const ready = readerReducer(loading, { type: "passage/loaded", requestId: 1, view });
  assert.equal(displayedPassageId(ready), "113:4-114:2");
  const switching = readerReducer(ready, { type: "passage/requested", preset, requestId: 2 });
  assert.equal(displayedPassageId(switching), null); // a session never targets a passage being replaced
});
