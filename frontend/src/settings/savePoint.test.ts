import assert from "node:assert/strict";
import { test } from "node:test";

import type { SessionResponse } from "../api/contracts.ts";
import { initialSnapshot, type RecitationSnapshot } from "../recitation/recitationController.ts";
import { savePointFor } from "./savePoint.ts";

const session = { session_id: "s1", passage_id: "1:1-1:7" } as SessionResponse;
const counts = (pending: number) => ({ ...initialSnapshot.counts, pending });

function snap(patch: Partial<RecitationSnapshot>): RecitationSnapshot {
  return { ...initialSnapshot, session, counts: counts(0), ...patch };
}

const confirmed = { position: 4, wordId: "1:3:1", sequence: 7 };

test("paused or stopped with nothing waiting: save the confirmed word", () => {
  assert.deepEqual(savePointFor(snap({ phase: "paused", confirmed })), {
    sessionId: "s1",
    passageId: "1:1-1:7",
    position: 4,
    key: "s1:4",
  });
  assert.equal(savePointFor(snap({ phase: "stopping", confirmed }))?.position, 4);
  assert.equal(savePointFor(snap({ phase: "idle", confirmed }))?.position, 4);
});

test("no save while chunks recorded before Pause/Stop still wait for the server", () => {
  assert.equal(savePointFor(snap({ phase: "paused", confirmed, counts: counts(1) })), null);
  assert.equal(savePointFor(snap({ phase: "stopping", confirmed, counts: counts(2) })), null);
});

test("a word confirmed by a late answer gets its own save key", () => {
  const first = savePointFor(snap({ phase: "stopping", confirmed }));
  const later = savePointFor(snap({ phase: "idle", confirmed: { position: 5, wordId: "1:3:2", sequence: 8 } }));
  assert.notEqual(first?.key, later?.key);
  assert.equal(later?.position, 5);
});

test("no save without a confirmed word, for a seeded resume position, or while active or failed", () => {
  assert.equal(savePointFor(snap({ phase: "paused", confirmed: null })), null);
  assert.equal(savePointFor(snap({ phase: "paused", confirmed: { ...confirmed, sequence: null } })), null);
  for (const phase of ["recording", "starting", "resuming", "failed"] as const) {
    assert.equal(savePointFor(snap({ phase, confirmed })), null, phase);
  }
  assert.equal(savePointFor(snap({ phase: "paused", confirmed, session: null })), null);
});
