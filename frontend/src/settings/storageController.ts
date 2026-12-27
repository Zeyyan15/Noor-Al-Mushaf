// Saved progress and display preferences controller (Implementation Phase 1, A11).
//
// Policy (D-038):
//   * Nothing is sent to the server until the user presses "Turn on saving".
//     Before that, text size and contrast are kept only in this browser.
//   * Opting in gets a bearer token from the server. It is kept in local storage,
//     sent only in the Authorization header, and never shown or logged.
//   * Only the server can decide a saved position: the browser asks it to save
//     the session's own confirmed (POSITION_AVAILABLE) position (API-06).
//   * "Pause saving" keeps existing data; "Turn off and delete my data" deletes
//     it on the server and forgets the token, only once the server confirms.
//   * A saved position is "where you stopped", never a score or achievement.

import {
  deleteClient,
  deleteProgress,
  getClientState,
  getPreferences,
  listProgress,
  optIn,
  putPreferences,
  saveProgress,
  setProgressEnabled,
  type ReadingProgressItem,
} from "../api/storageClient.ts";
import type { ApiOutcome, HttpFetch } from "../api/recitationClient.ts";
import {
  DEFAULT_PREFERENCES,
  isContrast,
  isTextSize,
  loadLocalPreferences,
  saveLocalPreferences,
  type DisplayPreferences,
  type KeyValueStore,
} from "./displayPreferences.ts";

/** off: not opted in. on: saving where you stop. paused: opted in, saving turned off (data kept). */
export type SavingState = "off" | "on" | "paused";

export interface StorageSnapshot {
  saving: SavingState;
  busy: boolean;
  preferences: DisplayPreferences;
  items: readonly ReadingProgressItem[];
  retentionDays: number | null;
  /** A neutral notice (e.g. data deleted or expired). */
  message: string | null;
  /** A problem with the last request; the app keeps working. */
  error: string | null;
  /** "Turn off and delete my data" was pressed and awaits confirmation. */
  confirmingDelete: boolean;
}

export const TOKEN_KEY = "noor.anonymousToken.v1";

export const STORAGE_UNREACHABLE_MESSAGE =
  "Saved settings can't be reached right now. Your display settings still apply in this browser.";
export const DATA_GONE_MESSAGE =
  "Saved data is no longer available for this browser: it was deleted, or removed after 90 days without use. Display settings are kept in this browser only.";
export const DELETED_MESSAGE =
  "Your saved positions and settings were deleted from the server, and this browser's saving key was removed. Display settings are kept in this browser only.";
export const DELETE_FAILED_MESSAGE =
  "Your data could not be deleted because the server did not confirm it. Nothing was removed. Please try again.";

const initial: StorageSnapshot = {
  saving: "off",
  busy: false,
  preferences: DEFAULT_PREFERENCES,
  items: [],
  retentionDays: null,
  message: null,
  error: null,
  confirmingDelete: false,
};

export class StorageController {
  private snap: StorageSnapshot;
  private token: string | null;

  constructor(
    private readonly fetchImpl: HttpFetch,
    private readonly store: KeyValueStore | null,
    private readonly onChange: (snapshot: StorageSnapshot) => void,
  ) {
    this.snap = { ...initial, preferences: loadLocalPreferences(store) };
    this.token = this.readToken();
  }

  get snapshot(): StorageSnapshot {
    return this.snap;
  }

  /** The saved position for the passage on screen, if any (never for another passage). */
  savedFor(passageId: string | null): ReadingProgressItem | null {
    if (passageId === null || this.snap.saving === "off") return null;
    return this.snap.items.find((item) => item.passage_id === passageId) ?? null;
  }

  /** At start: if this browser opted in earlier, load its state from the server. */
  async init(): Promise<void> {
    const token = this.token;
    if (!token) return;
    this.update({ busy: true });
    const state = await getClientState(this.fetchImpl, token);
    if (state.kind !== "ok") return this.fail(state);
    this.update({ saving: state.body.progress_enabled ? "on" : "paused", retentionDays: state.body.retention_days });
    const prefs = await getPreferences(this.fetchImpl, token);
    if (prefs.kind === "ok" && prefs.body.stored && isTextSize(prefs.body.text_size) && isContrast(prefs.body.contrast)) {
      this.applyPreferences({ textSize: prefs.body.text_size, contrast: prefs.body.contrast });
    } else if (prefs.kind !== "ok") {
      return this.fail(prefs);
    }
    await this.refreshProgress(token);
    this.update({ busy: false });
  }

  /** Explicit opt-in (a user action). Sends the current display settings once opted in. */
  async optIn(): Promise<void> {
    if (this.snap.saving !== "off" || this.snap.busy) return;
    this.update({ busy: true, error: null, message: null });
    const created = await optIn(this.fetchImpl);
    if (created.kind !== "ok") return this.fail(created);
    this.writeToken(created.body.token);
    this.update({ saving: "on", retentionDays: created.body.retention_days, items: [] });
    const { textSize, contrast } = this.snap.preferences;
    const saved = await putPreferences(this.fetchImpl, created.body.token, textSize, contrast);
    if (saved.kind !== "ok") return this.fail(saved);
    this.update({ busy: false });
  }

  /** Change text size or contrast: applied at once; saved on the server only after opt-in. */
  async setPreferences(prefs: DisplayPreferences): Promise<void> {
    this.applyPreferences(prefs);
    const token = this.token;
    if (!token || this.snap.saving === "off") return;
    const saved = await putPreferences(this.fetchImpl, token, prefs.textSize, prefs.contrast);
    if (saved.kind !== "ok") return this.fail(saved);
    this.update({ error: null });
  }

  /** Stop saving new positions; existing data is kept (D-038 rule 9). */
  pauseSaving(): Promise<void> {
    return this.setEnabled(false);
  }

  resumeSaving(): Promise<void> {
    return this.setEnabled(true);
  }

  /** Delete saved positions only (display settings and saving stay as they are). */
  async deleteSavedPositions(): Promise<void> {
    const token = this.token;
    if (!token) return;
    this.update({ busy: true, error: null });
    const result = await deleteProgress(this.fetchImpl, token);
    if (result.kind !== "ok") return this.fail(result);
    this.update({ busy: false, items: [], message: "Your saved positions were deleted." });
  }

  requestDeleteAll(): void {
    if (this.token) this.update({ confirmingDelete: true, error: null });
  }

  cancelDeleteAll(): void {
    this.update({ confirmingDelete: false });
  }

  /** "Turn off and delete my data": only after confirmation; the token is forgotten only when the server confirms. */
  async confirmDeleteAll(): Promise<void> {
    const token = this.token;
    if (!token || !this.snap.confirmingDelete) return;
    this.update({ busy: true, error: null });
    const result = await deleteClient(this.fetchImpl, token);
    if (result.kind === "ok" || (result.kind === "error" && result.error.error_code === "ANONYMOUS_TOKEN_INVALID")) {
      this.forget(DELETED_MESSAGE);
      return;
    }
    this.update({ busy: false, confirmingDelete: false, error: DELETE_FAILED_MESSAGE });
  }

  /**
   * Ask the server to save where the user stopped in a session (after Pause or
   * Stop). Only when saving is on; the server refuses anything it did not confirm.
   */
  async saveWhereStopped(sessionId: string, passageId: string, position: number): Promise<void> {
    const token = this.token;
    if (!token || this.snap.saving !== "on") return;
    const saved = await saveProgress(this.fetchImpl, token, sessionId, passageId, position);
    if (saved.kind === "ok") {
      const others = this.snap.items.filter((item) => item.passage_id !== saved.body.passage_id);
      this.update({ items: [saved.body, ...others], error: null });
      return;
    }
    if (saved.kind === "error") {
      const code = saved.error.error_code;
      if (code === "PROGRESS_DISABLED") return this.update({ saving: "paused" });
      // Not confirmed by the server, or the session is already gone: nothing is saved.
      if (code === "POSITION_NOT_VALIDATED" || code === "SESSION_NOT_FOUND") return;
    }
    return this.fail(saved);
  }

  // -- internals -------------------------------------------------------------------------

  private async setEnabled(enabled: boolean): Promise<void> {
    const token = this.token;
    if (!token) return;
    this.update({ busy: true, error: null });
    const result = await setProgressEnabled(this.fetchImpl, token, enabled);
    if (result.kind !== "ok") return this.fail(result);
    this.update({ busy: false, saving: result.body.progress_enabled ? "on" : "paused" });
  }

  private async refreshProgress(token: string): Promise<void> {
    const list = await listProgress(this.fetchImpl, token);
    if (list.kind !== "ok") return this.fail(list);
    this.update({ items: list.body.items, saving: list.body.progress_enabled ? "on" : "paused" });
  }

  private applyPreferences(prefs: DisplayPreferences): void {
    saveLocalPreferences(this.store, prefs);
    this.update({ preferences: prefs });
  }

  private fail(outcome: ApiOutcome<unknown>): void {
    if (outcome.kind === "error" && outcome.error.error_code === "ANONYMOUS_TOKEN_INVALID") {
      this.forget(DATA_GONE_MESSAGE);
      return;
    }
    const error =
      outcome.kind === "network" || (outcome.kind === "error" && outcome.error.error_code === "STORAGE_UNAVAILABLE")
        ? STORAGE_UNREACHABLE_MESSAGE
        : "Something went wrong with saved settings. Your display settings still apply in this browser.";
    this.update({ busy: false, error });
  }

  /** Drop the local token and everything shown from the server; keep local display settings. */
  private forget(message: string): void {
    this.token = null;
    try {
      this.store?.removeItem(TOKEN_KEY);
    } catch {
      // ignore: the token is no longer usable anyway
    }
    this.update({ ...initial, preferences: this.snap.preferences, message });
  }

  private readToken(): string | null {
    try {
      const token = this.store?.getItem(TOKEN_KEY) ?? null;
      return token && /^[A-Za-z0-9_-]{43}$/.test(token) ? token : null;
    } catch {
      return null;
    }
  }

  private writeToken(token: string): void {
    this.token = token;
    try {
      this.store?.setItem(TOKEN_KEY, token);
    } catch {
      // Storage blocked: saving works for this visit only.
    }
  }

  private update(patch: Partial<StorageSnapshot>): void {
    this.snap = { ...this.snap, ...patch };
    this.onChange(this.snap);
  }
}
