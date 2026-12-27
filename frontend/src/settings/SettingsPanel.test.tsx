import assert from "node:assert/strict";
import { test } from "node:test";
import { renderToStaticMarkup } from "react-dom/server";

import { DEFAULT_PREFERENCES } from "./displayPreferences.ts";
import { PAUSE_EXPLANATION, SAVING_EXPLANATION, SettingsPanel, type SettingsActions } from "./SettingsPanel.tsx";
import { STORAGE_UNREACHABLE_MESSAGE, type StorageSnapshot } from "./storageController.ts";

const noop = () => {};
const actions: SettingsActions = {
  setPreferences: noop,
  optIn: noop,
  pauseSaving: noop,
  resumeSaving: noop,
  deleteSavedPositions: noop,
  requestDeleteAll: noop,
  cancelDeleteAll: noop,
  confirmDeleteAll: noop,
  openPassage: noop,
};
const base: StorageSnapshot = {
  saving: "off",
  busy: false,
  preferences: DEFAULT_PREFERENCES,
  items: [],
  retentionDays: null,
  message: null,
  error: null,
  confirmingDelete: false,
};
const render = (patch: Partial<StorageSnapshot>) =>
  renderToStaticMarkup(<SettingsPanel snapshot={{ ...base, ...patch }} actions={actions} />);
const item = { passage_id: "1:1-1:7", last_valid_position: 4, last_valid_word_id: "1:3:1", saved_at: "2026-12-25T10:05:00Z" };

test("before opt-in: display settings, explanation and only the turn-on action", () => {
  const html = render({});
  assert.match(html, /id="text-size-select"/);
  assert.match(html, /id="contrast-select"/);
  assert.match(html, /kept in this browser only/);
  assert.ok(html.includes(SAVING_EXPLANATION.replace(/'/g, "&#x27;")));
  assert.match(html, /Turn on saving where I stopped/);
  assert.doesNotMatch(html, /Turn off and delete my data/);
  assert.doesNotMatch(html, /Pause saving/);
});

test("the explanation states the privacy limits", () => {
  for (const phrase of ["No audio", "no account", "cannot be recovered", "90 days"]) {
    assert.ok(SAVING_EXPLANATION.includes(phrase), phrase);
  }
  assert.match(PAUSE_EXPLANATION, /keeps what is already saved/);
});

test("saving on: pause, delete positions, delete-all and the 'where you stopped' list", () => {
  const html = render({ saving: "on", items: [item] });
  assert.match(html, /Pause saving \(keep my data\)/);
  assert.match(html, /Delete saved positions/);
  assert.match(html, /Turn off and delete my data/);
  assert.match(html, /you stopped at word 1:3:1/);
  assert.match(html, />Open</);
  assert.doesNotMatch(html, /Yes, delete everything/);
});

test("saving paused offers resume and keeps the data list", () => {
  const html = render({ saving: "paused", items: [item] });
  assert.match(html, /Resume saving/);
  assert.match(html, /what is already saved is kept/);
  assert.match(html, /you stopped at word 1:3:1/);
});

test("delete-all asks for confirmation with a cancel option", () => {
  const html = render({ saving: "on", confirmingDelete: true });
  assert.match(html, /role="alertdialog"/);
  assert.match(html, /cannot be undone/);
  assert.match(html, /Yes, delete everything/);
  assert.match(html, />Cancel</);
});

test("errors and notices are shown; wording never claims achievement", () => {
  const html = render({ saving: "on", error: STORAGE_UNREACHABLE_MESSAGE, items: [item] });
  assert.match(html, /role="alert"/);
  assert.ok(html.includes("can&#x27;t be reached"));
  for (const word of ["memoris", "memoriz", "proficien", "fluen", "score", "achiev", "mastered"]) {
    assert.ok(!html.toLowerCase().includes(word), word);
  }
});
