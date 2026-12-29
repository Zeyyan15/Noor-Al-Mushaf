// Display settings and "save where I stopped" panel (Implementation Phase 1, A11).
// Presentational: all state lives in StorageController (storageController.ts).

import {
  CONTRAST_LABELS,
  CONTRASTS,
  isContrast,
  isTextSize,
  TEXT_SIZE_LABELS,
  TEXT_SIZES,
  type DisplayPreferences,
} from "./displayPreferences.ts";
import type { StorageSnapshot } from "./storageController.ts";

export interface SettingsActions {
  setPreferences: (prefs: DisplayPreferences) => void;
  optIn: () => void;
  pauseSaving: () => void;
  resumeSaving: () => void;
  deleteSavedPositions: () => void;
  requestDeleteAll: () => void;
  cancelDeleteAll: () => void;
  confirmDeleteAll: () => void;
  openPassage: (passageId: string) => void;
}

export const SAVING_EXPLANATION =
  "If you turn on saving, this browser remembers where you stopped in each passage (the last word the server confirmed), your display settings, and any revision cards you choose to save on this device. No audio, transcript or recognition output is ever saved. A random key in this browser identifies your data; there is no account, so clearing this browser's data loses access and it cannot be recovered. Saved data is deleted automatically after 90 days without use.";

export const PAUSE_EXPLANATION =
  "Pause saving stops new positions being saved but keeps what is already saved. Turn off and delete removes everything from the server.";

export function SettingsPanel({ snapshot, actions }: { snapshot: StorageSnapshot; actions: SettingsActions }) {
  const { preferences, saving, busy, items } = snapshot;
  return (
    <section className="settings-panel" aria-label="Display and saving settings">
      <h2>Display and saving</h2>
      <div className="settings-row">
        <label htmlFor="text-size-select">Quran text size</label>
        <select
          id="text-size-select"
          value={preferences.textSize}
          onChange={(event) => {
            if (isTextSize(event.target.value)) actions.setPreferences({ ...preferences, textSize: event.target.value });
          }}
        >
          {TEXT_SIZES.map((size) => (
            <option key={size} value={size}>
              {TEXT_SIZE_LABELS[size]}
            </option>
          ))}
        </select>
        <label htmlFor="contrast-select">Contrast</label>
        <select
          id="contrast-select"
          value={preferences.contrast}
          onChange={(event) => {
            if (isContrast(event.target.value)) actions.setPreferences({ ...preferences, contrast: event.target.value });
          }}
        >
          {CONTRASTS.map((contrast) => (
            <option key={contrast} value={contrast}>
              {CONTRAST_LABELS[contrast]}
            </option>
          ))}
        </select>
      </div>
      <p className="settings-note">
        {saving === "off"
          ? "Display settings are kept in this browser only."
          : "Display settings are also saved on the server for this browser."}
      </p>

      {snapshot.message ? (
        <p className="settings-message" role="status">
          {snapshot.message}
        </p>
      ) : null}
      {snapshot.error ? (
        <p className="settings-error" role="alert">
          {snapshot.error}
        </p>
      ) : null}

      <h3>Save where I stopped</h3>
      {saving === "off" ? (
        <>
          <p className="settings-note">{SAVING_EXPLANATION}</p>
          <button type="button" onClick={actions.optIn} disabled={busy}>
            Turn on saving where I stopped
          </button>
        </>
      ) : (
        <>
          <p className="settings-note" role="status">
            {saving === "on"
              ? "Saving is on: when you pause or stop a recitation, the last confirmed word is saved."
              : "Saving is paused: nothing new is saved, and what is already saved is kept."}
          </p>
          <p className="settings-note">{PAUSE_EXPLANATION}</p>
          <div className="settings-actions">
            {saving === "on" ? (
              <button type="button" onClick={actions.pauseSaving} disabled={busy}>
                Pause saving (keep my data)
              </button>
            ) : (
              <button type="button" onClick={actions.resumeSaving} disabled={busy}>
                Resume saving
              </button>
            )}
            <button type="button" onClick={actions.deleteSavedPositions} disabled={busy || items.length === 0}>
              Delete saved positions
            </button>
            {!snapshot.confirmingDelete ? (
              <button type="button" className="danger" onClick={actions.requestDeleteAll} disabled={busy}>
                Turn off and delete my data
              </button>
            ) : null}
          </div>
          {snapshot.confirmingDelete ? (
            <div className="settings-confirm" role="alertdialog" aria-label="Confirm deletion">
              <p>
                Delete all your saved positions and settings from the server, and remove this browser's saving key?
                This cannot be undone.
              </p>
              <button type="button" className="danger" onClick={actions.confirmDeleteAll} disabled={busy}>
                Yes, delete everything
              </button>
              <button type="button" onClick={actions.cancelDeleteAll} disabled={busy}>
                Cancel
              </button>
            </div>
          ) : null}
          <SavedList items={items} onOpen={actions.openPassage} />
        </>
      )}
    </section>
  );
}

function SavedList({
  items,
  onOpen,
}: {
  items: StorageSnapshot["items"];
  onOpen: (passageId: string) => void;
}) {
  if (items.length === 0) return <p className="settings-note">No saved positions yet.</p>;
  return (
    <ul className="saved-list" aria-label="Where you stopped">
      {items.map((item) => (
        <li key={item.passage_id} data-passage-id={item.passage_id}>
          <span>
            Passage {item.passage_id}: you stopped at word {item.last_valid_word_id}
          </span>
          <button type="button" onClick={() => onOpen(item.passage_id)}>
            Open
          </button>
        </li>
      ))}
    </ul>
  );
}

export default SettingsPanel;
