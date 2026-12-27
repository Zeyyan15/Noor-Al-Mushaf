import assert from "node:assert/strict";
import { test } from "node:test";

import { crossSurahPassage, jsonResponse, surahList } from "../test-support/fixtures.ts";
import { ApiError, fetchPassage, fetchSurahs, passageUrl, surahsUrl, type FetchLike } from "./client.ts";

function recordingFetch(respond: () => Response | Promise<Response>): { fetchImpl: FetchLike; urls: string[] } {
  const urls: string[] = [];
  const fetchImpl: FetchLike = async (input) => {
    urls.push(input);
    return respond();
  };
  return { fetchImpl, urls };
}

test("URLs follow the A2 contract", () => {
  assert.equal(surahsUrl(), "/api/v1/surahs");
  assert.equal(passageUrl("1:1-1:7"), "/api/v1/passages/1:1-1:7");
  assert.equal(passageUrl("78:1-114:6"), "/api/v1/passages/78:1-114:6");
});

test("fetchSurahs requests the Surah list and returns it unchanged", async () => {
  const body = surahList();
  const { fetchImpl, urls } = recordingFetch(() => jsonResponse(body));
  const result = await fetchSurahs(fetchImpl);
  assert.deepEqual(urls, ["/api/v1/surahs"]);
  assert.deepEqual(result, body);
});

test("fetchPassage requests the exact passage ID and returns the body unchanged", async () => {
  const body = crossSurahPassage();
  const { fetchImpl, urls } = recordingFetch(() => jsonResponse(body));
  const result = await fetchPassage(fetchImpl, "113:4-114:2");
  assert.deepEqual(urls, ["/api/v1/passages/113:4-114:2"]);
  assert.deepEqual(result, body);
});

test("a contract ErrorBody becomes an ApiError with its code, status and message", async () => {
  const { fetchImpl } = recordingFetch(() =>
    jsonResponse({ error_code: "PASSAGE_NOT_FOUND", message: "No such Ayah." }, 404),
  );
  await assert.rejects(fetchPassage(fetchImpl, "1:8-1:9"), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, 404);
    assert.equal(error.errorCode, "PASSAGE_NOT_FOUND");
    assert.equal(error.message, "No such Ayah.");
    return true;
  });
});

test("a non-contract error body gives a generic message without an error code", async () => {
  const { fetchImpl } = recordingFetch(() => jsonResponse({ detail: "Not Found" }, 404));
  await assert.rejects(fetchSurahs(fetchImpl), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.errorCode, null);
    assert.equal(error.message, "Request failed (HTTP 404).");
    return true;
  });
});

test("an unknown error_code is not trusted as a contract ErrorBody", async () => {
  const { fetchImpl } = recordingFetch(() => jsonResponse({ error_code: "MADE_UP", message: "x" }, 500));
  await assert.rejects(fetchSurahs(fetchImpl), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.errorCode, null);
    return true;
  });
});

test("a network failure is reported as unreachable", async () => {
  const fetchImpl: FetchLike = async () => {
    throw new TypeError("fetch failed");
  };
  await assert.rejects(fetchSurahs(fetchImpl), (error: unknown) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, null);
    assert.equal(error.message, "The server could not be reached.");
    return true;
  });
});

test("an aborted request is rethrown as an AbortError, not an ApiError", async () => {
  const fetchImpl: FetchLike = async () => {
    throw new DOMException("aborted", "AbortError");
  };
  await assert.rejects(fetchPassage(fetchImpl, "1:1-1:7"), (error: unknown) => {
    assert.ok(error instanceof DOMException);
    assert.equal(error.name, "AbortError");
    return true;
  });
});

test("unexpected response shapes and unreadable bodies are rejected", async () => {
  const wrongShape = recordingFetch(() => jsonResponse({ hello: "world" }));
  await assert.rejects(fetchPassage(wrongShape.fetchImpl, "1:1-1:7"), ApiError);
  const notJson = recordingFetch(() => new Response("<html>", { status: 200 }));
  await assert.rejects(fetchSurahs(notJson.fetchImpl), ApiError);
});
