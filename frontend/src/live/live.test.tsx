import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { ayahAt, formatClock } from "../library/RecitationLibrary.tsx";
import { buildSurahPresets } from "../reader/passageModel.ts";
import { matchesSurah } from "../reader/QuranReader.tsx";
import {
  ACTIVITY_LIMIT,
  chunkLevelDb,
  initialSnapshot,
  nextActivity,
  type ActivityEvent,
} from "../recitation/recitationController.ts";
import { ActivityLog, InputLevel, levelPercent, PipelineStages } from "./LiveExtras.tsx";

function l16(values: number[]): ArrayBuffer {
  const buf = new ArrayBuffer(values.length * 2);
  const view = new DataView(buf);
  values.forEach((v, i) => view.setInt16(i * 2, v, false));
  return buf;
}

test("the input level is measured from the real big-endian samples", () => {
  assert.equal(chunkLevelDb(l16([0, 0, 0])), -Infinity);
  const full = chunkLevelDb(l16([32767, -32768, 32767, -32768]));
  assert.ok(full > -0.1 && full <= 0);
  const quiet = chunkLevelDb(l16([328, -328, 328, -328])); // about 1% of full scale
  assert.ok(Math.abs(quiet - -40) < 0.2);
  assert.equal(levelPercent(null), 0);
  assert.equal(levelPercent(0), 100);
});

const ev = (kind: ActivityEvent["kind"], sequence: number, extra: Partial<ActivityEvent> = {}): ActivityEvent => ({
  sequence,
  atS: sequence * 0.5,
  kind,
  wordId: null,
  position: null,
  reason: null,
  errorCode: null,
  ...extra,
});

test("the activity log keeps status changes and every confirmation, never repeats", () => {
  let log = nextActivity([], ev("WAITING", 0));
  log = nextActivity(log, ev("WAITING", 1)); // same status: not added
  log = nextActivity(log, ev("UNCERTAIN", 2, { reason: "LOW_CONFIDENCE" }));
  log = nextActivity(log, ev("UNCERTAIN", 3, { reason: "LOW_MARGIN" })); // new reason
  log = nextActivity(log, ev("POSITION_AVAILABLE", 4, { wordId: "1:1:4", position: 3 }));
  log = nextActivity(log, ev("POSITION_AVAILABLE", 5, { wordId: "1:2:1", position: 4 }));
  assert.deepEqual(
    log.map((e) => e.sequence),
    [0, 2, 3, 4, 5],
  );
  let long: readonly ActivityEvent[] = [];
  for (let i = 0; i < ACTIVITY_LIMIT + 20; i += 1) long = nextActivity(long, ev("POSITION_AVAILABLE", i, { wordId: "1:1:1" }));
  assert.equal(long.length, ACTIVITY_LIMIT);
});

test("the activity log shows server answers with the word text read from the page", () => {
  const snapshot = {
    ...initialSnapshot,
    activity: [ev("UNCERTAIN", 1, { reason: "LOW_MARGIN" }), ev("POSITION_AVAILABLE", 2, { wordId: "112:1:6", position: 5 })],
  };
  const html = renderToStaticMarkup(<ActivityLog snapshot={snapshot} wordText={() => null} />);
  assert.match(html, /Confirmed/);
  assert.match(html, /two places fit about equally well/);
  assert.match(html, /not pronunciation or Tajweed judgements/);
});

test("the level card shows the raw letters the model heard, labelled as unchecked", () => {
  const none = renderToStaticMarkup(<InputLevel snapshot={initialSnapshot} />);
  assert.doesNotMatch(none, /Model heard/);
  const html = renderToStaticMarkup(<InputLevel snapshot={{ ...initialSnapshot, heard: "abc def" }} />);
  assert.match(html, /Model heard \(raw letters, not checked\)/);
  assert.match(html, /abc def/);
});

test("level and stages say plainly when the microphone is off or nothing is confirmed", () => {
  assert.match(renderToStaticMarkup(<InputLevel snapshot={initialSnapshot} />), /microphone off/);
  const stages = renderToStaticMarkup(<PipelineStages snapshot={initialSnapshot} />);
  assert.match(stages, /Word confirmed/);
  assert.match(stages, /None yet/);
});

test("Surah search matches numbers and server-sent names", () => {
  const presets = buildSurahPresets([
    { surah_number: 81, ayah_count: 29, in_mvp_scope: true, name_transliterated: "At-Takwir", name_english: "The Overthrowing" },
    { surah_number: 112, ayah_count: 4, in_mvp_scope: true, name_transliterated: "Al-Ikhlaas", name_english: "Sincerity" },
  ]);
  assert.deepEqual(presets.filter((p) => matchesSurah(p, "81")).map((p) => p.surahNumbers[0]), [81]);
  assert.deepEqual(presets.filter((p) => matchesSurah(p, "ikhlaas")).map((p) => p.surahNumbers[0]), [112]);
  assert.deepEqual(presets.filter((p) => matchesSurah(p, "Ikhlas")).map((p) => p.surahNumbers[0]), [112]);
  assert.deepEqual(presets.filter((p) => matchesSurah(p, "takwir")).map((p) => p.surahNumbers[0]), [81]);
  assert.equal(presets[0].label, "Surah 81 · At-Takwir");
});

test("the player reports the Ayah from the server's start times", () => {
  assert.equal(ayahAt([0, 3.8, 8.98], 0), 1);
  assert.equal(ayahAt([0, 3.8, 8.98], 5), 2);
  assert.equal(ayahAt([0, 3.8, 8.98], 100), 3);
  assert.equal(ayahAt([], 1), null);
  assert.equal(formatClock(125), "2:05");
});
