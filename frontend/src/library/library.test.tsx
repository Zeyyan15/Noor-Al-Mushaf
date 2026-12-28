import assert from "node:assert/strict";
import { test } from "node:test";

import { checkText, pollLibrary, type LibraryCheck } from "./RecitationLibrary.tsx";

function reply(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

test("pollLibrary keeps polling while the server is still checking, then returns the answer", async () => {
  const answers = [
    reply({ ready: false, checked: 0, total: 0, surahs: [] }),
    reply({ ready: false, checked: 4, total: 10, surahs: [] }),
    reply({ ready: true, checked: 10, total: 10, surahs: [{ surah_number: 81, recordings: 8 }] }),
  ];
  const seen: LibraryCheck[] = [];
  const urls: string[] = [];
  const result = await pollLibrary<{ ready: boolean; surahs: { surah_number: number; recordings: number }[] }>(
    "/api/v1/library/surahs",
    new AbortController().signal,
    (c) => seen.push(c),
    async (url) => {
      urls.push(url);
      return answers.shift() as Response;
    },
    async () => {},
  );
  assert.deepEqual(result.surahs, [{ surah_number: 81, recordings: 8 }]);
  assert.equal(urls.length, 3);
  assert.deepEqual(seen.map((c) => c.checked), [0, 4]);
});

test("pollLibrary accepts an answer without a ready field and rejects an HTTP error", async () => {
  const ok = await pollLibrary<{ value: number; ready?: boolean }>("/x", new AbortController().signal, () => {}, async () => reply({ value: 1 }), async () => {});
  assert.equal(ok.value, 1);
  await assert.rejects(
    pollLibrary("/x", new AbortController().signal, () => {}, async () => reply({ error: {} }, 503), async () => {}),
  );
});

test("pollLibrary stops when the page is left", async () => {
  const ac = new AbortController();
  await assert.rejects(
    pollLibrary("/x", ac.signal, () => {}, async () => reply({ ready: false, checked: 1, total: 10 }), async () => ac.abort()),
    (e: unknown) => e instanceof DOMException,
  );
});

test("checkText reports real progress only", () => {
  assert.match(checkText(null), /Checking the recordings/);
  assert.doesNotMatch(checkText({ ready: false, checked: 0, total: 0 }), /of/);
  assert.match(checkText({ ready: false, checked: 3, total: 10 }), /3 of 10 files/);
});
