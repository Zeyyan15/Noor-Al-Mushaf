# Final testing guide

This guide is for testing Noor-Al-Mushaf on your own computer. It covers:
- the automated checks (§2);
- the manual browser checks you carry out yourself (§3 to §5);
- what remains for qualified reviewers (§6).

Leave the **Actual result** and **Pass/Fail** columns blank until you have done the test yourself. A test marked 🎤 needs a real microphone, 📱 a phone or a narrow browser window, and 🗣 a person reciting.

**What the live app does today.** The live application runs the scripted **TEST MODE** provider. It does not recognise speech: the highlight and the mistake marks follow a prepared script, and the app says so on screen. Real recognition (the C1 model) runs only offline, in the research tools, until G10 is approved. Tajweed results also need real recognition, so in the live app the Tajweed panel always says **Not assessed**. The tests below check that the app is honest about this.

## 1. Requirements

| Item | Version used here |
|---|---|
| Windows 10, PowerShell | |
| Python | 3.11 (project `.venv`) |
| Node.js | 20 or later (with `npm install` already run in `frontend/`) |
| Browser | Chrome or Edge (current), with a microphone for the 🎤 tests |
| PostgreSQL 17.6 in Docker | only for the saving tests (A11); the rest works without it |

## 2. Automated checks

Run these from the project folder in PowerShell. The results recorded at release are in `docs/PROJECT_STATE.md`.

```powershell
cd "C:\Users\Cv\Desktop\BEST FYP\noor-al-mushaf"
.\.venv\Scripts\python.exe -m pytest -q          # backend + ML (PostgreSQL tests skip without Docker)
.\.venv\Scripts\python.exe -m ruff check backend ml
cd frontend
npm test                                          # frontend unit tests
npm run lint                                      # TypeScript check
npm run build                                     # production build
```

The automated tests use synthetic fixtures. They show that the software behaves as designed. They are not evidence of recognition accuracy or Tajweed accuracy.

## 3. Start the application

**Terminal 1 (backend, TEST MODE):**

```powershell
cd "C:\Users\Cv\Desktop\BEST FYP\noor-al-mushaf"
$env:RECITATION_PROVIDER = "scripted"
$env:RECITATION_SCRIPT = "fatiha_in_order"      # or fatiha_mistake_marks, juz30_opening, juz30_mistake_marks
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Wait for `Application startup complete.`

**Terminal 2 (frontend):**

```powershell
cd "C:\Users\Cv\Desktop\BEST FYP\noor-al-mushaf\frontend"
npm run dev
```

Open **http://127.0.0.1:5173/** and press **Ctrl + Shift + R** once.

**Microphone access.** When you press **Start recitation**, the browser asks for the microphone. Choose **Allow**. To test denial, click the camera/microphone icon in the address bar, choose **Block**, then reload.

## 4. Manual checklist

| ID | Steps | Expected result | Actual result | Pass/Fail |
|---|---|---|---|---|
| FT-01 | Open the app | Al-Fatiha and the Surah list load; Uthmani text, right to left; no errors in the console (F12) | | |
| FT-02 | Choose a single Surah (for example 112) in the Surah selector | All its Ayahs load, first to last; Ayah markers separate | | |
| FT-03 | Choose Juz 30 | 564 Ayahs load; scrolling works | | |
| FT-04 🎤 | Select Al-Fatiha, press **Start recitation**, allow the microphone | Browser microphone indicator on; panel shows **Recognition mode: TEST MODE (scripted, not speech recognition)**, **Microphone: On**, the recorded time increasing | | |
| FT-05 🎤 | Keep speaking for 20 s | The highlighted word moves forward; **Current word** shows Surah, Ayah and word; it never jumps backwards except after a scripted "went back" | | |
| FT-06 🎤 | Press **Pause** | Microphone indicator off; highlight kept; the Tajweed check shows **Not assessed: TEST MODE…** or the report reason | | |
| FT-07 🎤 | Press **Resume**, then **Stop** | Microphone on again, then off; a **Session summary** appears with: passage, audio recorded, words tracked, uncertain chunks, possible text-level observations, Tajweed "not assessed", no percentages or scores | | |
| FT-08 🎤 | Restart the backend with `RECITATION_SCRIPT = "fatiha_mistake_marks"`; recite Al-Fatiha | The mistake list shows "Possible, not confirmed" entries for 1:4:1 (unclear), 1:5:2 (not heard), 1:6:3 → 1:6:1 (went back), each with a "Why?" explanation | | |
| FT-09 | While a session is running, switch passage | The session ends; the old highlight, marks and summary disappear | | |
| FT-10 🎤 | Start a new session | Recorded time, tracked words and the Tajweed panel start empty | | |
| FT-11 🎤 | Block the microphone in the browser and press Start | A clear "microphone blocked" message; no session keeps running; nothing claims recognition | | |
| FT-12 🎤 | Unplug or disable the microphone during a session | "The microphone stopped" message; captured audio is sent, then the session ends | | |
| FT-13 | Stop the backend (Ctrl + C) during a session | "Connection problem … retrying" message, then the session stops; no fake Quran text or highlight | | |
| FT-14 | Restart the backend and press **Start a new session** | Recovers and works normally | | |
| FT-15 📱 | Narrow the browser to 375 px wide (F12 → device toolbar) | Panels stack; buttons at least 44 px; no horizontal scrolling; Tajweed and summary readable | | |
| FT-16 | Start the backend **without** `RECITATION_PROVIDER` | Start answers that no recognition provider is configured; the app does not pretend to listen | | |
| FT-17 | Start the backend with `$env:RECITATION_PROVIDER = "ctc-baseline"` | The backend refuses to start: "disabled until G10 is approved … did not substitute the scripted provider" | | |
| FT-18 | (Saving, needs Docker) Turn saving on, stop after a few words, reload | The saved position is offered; deleting removes it (A11 checks in `docs/A12_MANUAL_VERIFICATION.md`) | | |

## 5. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `http proxy error … ECONNREFUSED 127.0.0.1:8000` in the Vite terminal | The backend is not running: start terminal 1 first |
| "No recognition provider is configured" | `RECITATION_PROVIDER` was not set in the backend terminal |
| Backend stops with "disabled until G10" | Expected: the real provider is not approved (FT-17). Use `scripted` |
| Microphone never asks for permission | It was blocked earlier: reset it in the address-bar icon and reload |
| Arabic shows boxes | A missing font on this machine; the text itself is unchanged (A3 font checks) |

## 6. What needs other people or approvals

- **Real recognition in the app** (G10): live microphone recognition, the real highlighting delay (`D-026`, 2.5 s target), and live Tajweed results can be tested only after G10.
- **Word-position accuracy** (85% target): needs the A-4 manual annotations (ANN-1, ANN-2, ADJ).
- **Tajweed validity**: needs qualified Tajweed teachers to review results on learner recordings (`docs/TAJWEED_ASSESSMENT.md` §6). Nothing in this guide validates Tajweed.
