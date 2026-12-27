import assert from "node:assert/strict";
import { test } from "node:test";

import { FakeStorageServer, MemoryStore } from "../test-support/fakeStorageServer.ts";
import { PREFERENCES_KEY } from "./displayPreferences.ts";
import {
  DATA_GONE_MESSAGE,
  DELETE_FAILED_MESSAGE,
  DELETED_MESSAGE,
  STORAGE_UNREACHABLE_MESSAGE,
  StorageController,
  TOKEN_KEY,
  type StorageSnapshot,
} from "./storageController.ts";

function setup(store = new MemoryStore(), server = new FakeStorageServer()) {
  const seen: StorageSnapshot[] = [];
  const controller = new StorageController(server.fetch, store, (s) => seen.push(s));
  return { controller, server, store, seen };
}

async function optedIn() {
  const ctx = setup();
  await ctx.controller.optIn();
  const token = ctx.store.getItem(TOKEN_KEY) as string;
  return { ...ctx, token };
}

test("before opt-in nothing is sent to the server; preferences stay local", async () => {
  const { controller, server, store } = setup();
  await controller.init();
  await controller.setPreferences({ textSize: "large", contrast: "high" });
  await controller.saveWhereStopped("s1", "1:1-1:7", 3);
  assert.equal(server.requests.length, 0);
  assert.equal(controller.snapshot.saving, "off");
  assert.deepEqual(JSON.parse(store.getItem(PREFERENCES_KEY) as string), { textSize: "large", contrast: "high" });
  assert.equal(store.getItem(TOKEN_KEY), null);
});

test("local preferences load at start and fall back to defaults when invalid", () => {
  const store = new MemoryStore();
  store.setItem(PREFERENCES_KEY, JSON.stringify({ textSize: "x-large", contrast: "high" }));
  assert.deepEqual(setup(store).controller.snapshot.preferences, { textSize: "x-large", contrast: "high" });
  store.setItem(PREFERENCES_KEY, JSON.stringify({ textSize: "huge", contrast: "neon" }));
  assert.deepEqual(setup(store).controller.snapshot.preferences, { textSize: "medium", contrast: "standard" });
  store.setItem(PREFERENCES_KEY, "{not json");
  assert.deepEqual(setup(store).controller.snapshot.preferences, { textSize: "medium", contrast: "standard" });
});

test("opt-in stores the token locally, sends current preferences, and uses only the Authorization header", async () => {
  const { controller, server, store } = setup();
  await controller.setPreferences({ textSize: "small", contrast: "high" });
  await controller.optIn();
  const token = store.getItem(TOKEN_KEY) as string;
  assert.match(token, /^[A-Za-z0-9_-]{43}$/);
  assert.equal(controller.snapshot.saving, "on");
  assert.equal(controller.snapshot.retentionDays, 90);
  assert.deepEqual(server.clients.get(token)?.prefs, { text_size: "small", contrast: "high" });
  for (const request of server.requests) {
    assert.ok(!request.url.includes(token), "token never in a URL");
    assert.ok(!(request.body ?? "").includes(token), "token never in a body");
  }
  assert.equal(server.requests[0].headers.Authorization, undefined, "opt-in itself carries no token");
  assert.equal(server.requests[1].headers.Authorization, `Bearer ${token}`);
});

test("the token is never placed in the snapshot shown to the UI", async () => {
  const { seen, token } = await optedIn();
  for (const snap of seen) assert.ok(!JSON.stringify(snap).includes(token));
});

test("init restores saving state, server preferences and saved positions for a returning browser", async () => {
  const first = await optedIn();
  first.server.confirmed.set("s1", ["1:1-1:7", 4, "1:3:1"]);
  await first.controller.setPreferences({ textSize: "large", contrast: "standard" });
  await first.controller.saveWhereStopped("s1", "1:1-1:7", 4);
  const again = new StorageController(first.server.fetch, first.store, () => {});
  await again.init();
  assert.equal(again.snapshot.saving, "on");
  assert.deepEqual(again.snapshot.preferences, { textSize: "large", contrast: "standard" });
  assert.equal(again.snapshot.items.length, 1);
  assert.equal(again.savedFor("1:1-1:7")?.last_valid_word_id, "1:3:1");
});

test("only positions the server confirmed are saved; refused ones leave nothing saved", async () => {
  const { controller, server } = await optedIn();
  server.confirmed.set("s1", ["1:1-1:7", 4, "1:3:1"]);
  await controller.saveWhereStopped("s1", "1:1-1:7", 5); // not what the server confirmed
  assert.equal(controller.snapshot.items.length, 0);
  assert.equal(controller.snapshot.error, null, "a refused save is not shown as a fault");
  await controller.saveWhereStopped("unknown", "1:1-1:7", 4);
  assert.equal(controller.snapshot.items.length, 0);
  await controller.saveWhereStopped("s1", "1:1-1:7", 4);
  assert.deepEqual(
    controller.snapshot.items.map((i) => [i.passage_id, i.last_valid_position, i.last_valid_word_id]),
    [["1:1-1:7", 4, "1:3:1"]],
  );
});

test("saved positions are kept per passage and never mixed", async () => {
  const { controller, server } = await optedIn();
  server.confirmed.set("a", ["1:1-1:7", 4, "1:3:1"]);
  server.confirmed.set("b", ["112:1-112:4", 2, "112:1:3"]);
  await controller.saveWhereStopped("a", "1:1-1:7", 4);
  await controller.saveWhereStopped("b", "112:1-112:4", 2);
  assert.equal(controller.savedFor("1:1-1:7")?.last_valid_position, 4);
  assert.equal(controller.savedFor("112:1-112:4")?.last_valid_position, 2);
  assert.equal(controller.savedFor("78:1-114:6"), null);
  assert.equal(controller.savedFor(null), null);
  server.confirmed.set("c", ["1:1-1:7", 9, "1:5:2"]);
  await controller.saveWhereStopped("c", "1:1-1:7", 9);
  assert.equal(controller.snapshot.items.length, 2, "one row per passage");
  assert.equal(controller.savedFor("1:1-1:7")?.last_valid_position, 9);
});

test("pause saving keeps data, sends no saves, and resume turns it back on", async () => {
  const { controller, server, token } = await optedIn();
  server.confirmed.set("a", ["1:1-1:7", 4, "1:3:1"]);
  await controller.saveWhereStopped("a", "1:1-1:7", 4);
  await controller.pauseSaving();
  assert.equal(controller.snapshot.saving, "paused");
  assert.equal(server.clients.get(token)?.progressEnabled, false);
  assert.equal(controller.snapshot.items.length, 1, "existing data kept");
  const before = server.requests.length;
  await controller.saveWhereStopped("a", "1:1-1:7", 4);
  assert.equal(server.requests.length, before, "no save request while paused");
  await controller.resumeSaving();
  assert.equal(controller.snapshot.saving, "on");
});

test("a 409 PROGRESS_DISABLED from another tab switches the view to paused", async () => {
  const { controller, server, token } = await optedIn();
  server.confirmed.set("a", ["1:1-1:7", 4, "1:3:1"]);
  (server.clients.get(token) as { progressEnabled: boolean }).progressEnabled = false;
  await controller.saveWhereStopped("a", "1:1-1:7", 4);
  assert.equal(controller.snapshot.saving, "paused");
  assert.equal(controller.snapshot.items.length, 0);
});

test("delete saved positions removes progress only", async () => {
  const { controller, server, token } = await optedIn();
  server.confirmed.set("a", ["1:1-1:7", 4, "1:3:1"]);
  await controller.saveWhereStopped("a", "1:1-1:7", 4);
  await controller.deleteSavedPositions();
  assert.equal(controller.snapshot.items.length, 0);
  assert.equal(server.clients.get(token)?.progress.size, 0);
  assert.ok(server.clients.has(token), "the client and its preferences remain");
  assert.equal(controller.snapshot.saving, "on");
});

test("turn off and delete needs confirmation, then deletes on the server and forgets the token", async () => {
  const { controller, server, store, token } = await optedIn();
  await controller.setPreferences({ textSize: "large", contrast: "high" });
  await controller.confirmDeleteAll(); // without requesting first: nothing happens
  assert.ok(server.clients.has(token));
  controller.requestDeleteAll();
  assert.equal(controller.snapshot.confirmingDelete, true);
  controller.cancelDeleteAll();
  assert.equal(controller.snapshot.confirmingDelete, false);
  assert.ok(server.clients.has(token), "cancel deletes nothing");
  controller.requestDeleteAll();
  await controller.confirmDeleteAll();
  assert.equal(server.clients.has(token), false);
  assert.equal(store.getItem(TOKEN_KEY), null);
  assert.equal(controller.snapshot.saving, "off");
  assert.equal(controller.snapshot.message, DELETED_MESSAGE);
  assert.deepEqual(controller.snapshot.preferences, { textSize: "large", contrast: "high" }, "local display kept");
  const before = server.requests.length;
  await controller.saveWhereStopped("a", "1:1-1:7", 4);
  await controller.setPreferences({ textSize: "small", contrast: "standard" });
  assert.equal(server.requests.length, before, "nothing is sent after deletion");
});

test("a failed deletion keeps the token and says nothing was removed", async () => {
  const { controller, server, store, token } = await optedIn();
  controller.requestDeleteAll();
  server.offline = true;
  await controller.confirmDeleteAll();
  assert.equal(store.getItem(TOKEN_KEY), token);
  assert.equal(controller.snapshot.saving, "on");
  assert.equal(controller.snapshot.error, DELETE_FAILED_MESSAGE);
});

test("a deleted or expired token (401) is forgotten and never re-creates data", async () => {
  const { controller, server, store, token } = await optedIn();
  server.clients.delete(token); // e.g. removed after 90 days without use
  const again = new StorageController(server.fetch, store, () => {});
  await again.init();
  assert.equal(store.getItem(TOKEN_KEY), null);
  assert.equal(again.snapshot.saving, "off");
  assert.equal(again.snapshot.message, DATA_GONE_MESSAGE);
  assert.equal(server.clients.size, 0, "no new client was created silently");
  void controller;
});

test("storage outages and network errors show a short message and keep local settings working", async () => {
  const { controller, server } = await optedIn();
  server.failWith = new Response(
    JSON.stringify({ error_code: "STORAGE_UNAVAILABLE", message: "internal detail must not show" }),
    { status: 503 },
  );
  await controller.setPreferences({ textSize: "x-large", contrast: "standard" });
  assert.equal(controller.snapshot.error, STORAGE_UNREACHABLE_MESSAGE);
  assert.equal(controller.snapshot.preferences.textSize, "x-large", "applied locally anyway");
  assert.ok(!JSON.stringify(controller.snapshot).includes("internal detail"));
  server.failWith = null;
  server.offline = true;
  await controller.pauseSaving();
  assert.equal(controller.snapshot.error, STORAGE_UNREACHABLE_MESSAGE);
  assert.equal(controller.snapshot.saving, "on", "unchanged when the server did not confirm");
});

test("opt-in failure leaves saving off and stores no token", async () => {
  const server = new FakeStorageServer();
  server.offline = true;
  const { controller, store } = setup(new MemoryStore(), server);
  await controller.optIn();
  assert.equal(controller.snapshot.saving, "off");
  assert.equal(store.getItem(TOKEN_KEY), null);
  assert.equal(controller.snapshot.error, STORAGE_UNREACHABLE_MESSAGE);
});

test("a malformed stored token is ignored and never sent", async () => {
  const store = new MemoryStore();
  store.setItem(TOKEN_KEY, "not a token");
  const { controller, server } = setup(store);
  await controller.init();
  assert.equal(server.requests.length, 0);
  assert.equal(controller.snapshot.saving, "off");
});
