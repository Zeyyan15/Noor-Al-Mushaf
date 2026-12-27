import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { PassageId } from "./api/contracts.ts";
import MicCapturePanel from "./audio/MicCapturePanel.tsx";
import "./audio/audio.css";
import QuranReader, { type OpenRequest, type SavedPosition } from "./reader/QuranReader.tsx";
import "./reader/reader.css";
import { trackingSummary } from "./recitation/liveHighlight.ts";
import RecitationPanel from "./recitation/RecitationPanel.tsx";
import { initialSnapshot, type RecitationSnapshot } from "./recitation/recitationController.ts";
import "./recitation/recitation.css";
import { browserStore, displayAttributes } from "./settings/displayPreferences.ts";
import SettingsPanel, { type SettingsActions } from "./settings/SettingsPanel.tsx";
import { StorageController, type StorageSnapshot } from "./settings/storageController.ts";
import { savePointFor } from "./settings/savePoint.ts";
import "./settings/settings.css";

const browserHttp = (input: string, init?: RequestInit) => fetch(input, init);

export default function App() {
  const [passageId, setPassageId] = useState<PassageId | null>(null);
  const [snapshot, setSnapshot] = useState<RecitationSnapshot>(initialSnapshot);
  // A passage change ends the session (RecitationPanel) and retires it here, so its
  // old highlight never reappears, even if the same passage is chosen again.
  const snapshotRef = useRef(snapshot);
  snapshotRef.current = snapshot;
  const [retiredSessionId, setRetiredSessionId] = useState<string | null>(null);
  useEffect(() => {
    setRetiredSessionId(snapshotRef.current.session?.session_id ?? null);
  }, [passageId]);
  // A8: the confirmed word of a session for the passage on screen (null otherwise).
  const tracking = useMemo(
    () => trackingSummary(snapshot, passageId, retiredSessionId),
    [snapshot, passageId, retiredSessionId],
  );

  // A11: display preferences and optional saved positions (D-038). Nothing is sent
  // to the server until the user turns saving on.
  const [storage, setStorage] = useState<StorageSnapshot | null>(null);
  const controllerRef = useRef<StorageController | null>(null);
  if (controllerRef.current === null) {
    controllerRef.current = new StorageController(browserHttp, browserStore(), setStorage);
  }
  const controller = controllerRef.current;
  useEffect(() => {
    void controller.init();
  }, [controller]);
  const storageSnap = storage ?? controller.snapshot;

  // A11: after Pause or Stop, once no chunk is waiting, ask the server to save the
  // session's own confirmed word (savePoint.ts explains the timing).
  const lastSaved = useRef<string | null>(null);
  useEffect(() => {
    const point = savePointFor(snapshot);
    if (point === null || point.key === lastSaved.current) return;
    lastSaved.current = point.key;
    void controller.saveWhereStopped(point.sessionId, point.passageId, point.position);
  }, [snapshot, controller]);

  const [openRequest, setOpenRequest] = useState<OpenRequest | null>(null);
  const nonce = useRef(0);
  const openPassage = useCallback((id: string) => {
    nonce.current += 1;
    setOpenRequest({ passageId: id, nonce: nonce.current });
  }, []);

  const saved = controller.savedFor(passageId);
  const savedPosition: SavedPosition | null = saved
    ? { passageId: saved.passage_id, position: saved.last_valid_position, wordId: saved.last_valid_word_id, savedAt: saved.saved_at }
    : null;

  const actions: SettingsActions = {
    setPreferences: (prefs) => void controller.setPreferences(prefs),
    optIn: () => void controller.optIn(),
    pauseSaving: () => void controller.pauseSaving(),
    resumeSaving: () => void controller.resumeSaving(),
    deleteSavedPositions: () => void controller.deleteSavedPositions(),
    requestDeleteAll: () => controller.requestDeleteAll(),
    cancelDeleteAll: () => controller.cancelDeleteAll(),
    confirmDeleteAll: () => void controller.confirmDeleteAll(),
    openPassage,
  };

  return (
    <div className="app-shell" {...displayAttributes(storageSnap.preferences)}>
      <header className="app-header">
        <h1>Noor-Al-Mushaf</h1>
        <p>Quran text display and recitation sessions with live highlighting of the last confirmed word.</p>
      </header>
      <main>
        <details className="settings-details">
          <summary>Display and saving settings</summary>
          <SettingsPanel snapshot={storageSnap} actions={actions} />
        </details>
        <RecitationPanel passageId={passageId} onSnapshot={setSnapshot} />
        <details className="mic-check">
          <summary>Microphone check (local only; nothing is sent)</summary>
          <MicCapturePanel />
        </details>
        <QuranReader
          onPassageChange={setPassageId}
          tracking={tracking}
          savedPosition={savedPosition}
          openRequest={openRequest}
        />
      </main>
    </div>
  );
}
