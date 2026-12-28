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

**Terminal 1 (backend, real speech recognition, the default since `D-055`):**

```powershell
cd "C:\Users\Cv\Desktop\BEST FYP\noor-al-mushaf"
powershell -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1
```

Wait for `Application startup complete.` (about 30–60 s while the model loads).

**Or Terminal 1 (backend, TEST MODE, the scripted development fallback):**

```powershell
cd "C:\Users\Cv\Desktop\BEST FYP\noor-al-mushaf"
$env:RECITATION_PROVIDER = "scripted"
$env:RECITATION_SCRIPT = "fatiha_in_order"      # or fatiha_mistake_marks, juz30_opening, juz30_mistake_marks
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Wait for `Application startup complete.`

> **`$env:RECITATION_PROVIDER` stays set in that PowerShell window.** Starting
> `uvicorn` again there keeps TEST MODE. For real recognition use
> `scripts\start-backend.ps1` (it overrides the variable) or first run
> `Remove-Item Env:RECITATION_PROVIDER`. The backend log says which recogniser is
> live: `Recognition: REAL speech recognition …` or `Recognition: TEST MODE …`.

> **Issue 2 fixes (`D-062`) are on by default with real recognition:** small letters share
> و ي ن evidence (`CTC_SMALL_LETTERS=share`), pronunciation variants
> (`CTC_PRONUNCIATION_VARIANTS=1`) and the whole-Ayah omission check (`OMISSION_CHECK=1`).
> Set any of them to `floor` / `0` before starting the backend to compare with the previous
> behaviour. A missed Ayah is marked red ("not heard") only after a later word is confirmed.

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
| FT-17 🎤 | Start the backend with `scripts\start-backend.ps1` (real recognition); open Live Recitation, choose Surah 112, Start, recite it | The tag reads **Real speech recognition · not validated**; the highlight and **Last confirmed word** follow your recitation, a few seconds behind; unclear moments show **Uncertain** and keep the last word; Pause, Resume and Stop work | | |
| FT-17b | Temporarily rename the `weights` folder, start with `scripts\start-backend.ps1`, then rename it back | The backend refuses to start: "could not load its model … the scripted provider was not substituted" | | |
| FT-19 | Click each sidebar entry; then use the browser Back button | Each page opens and the address ends in `#/dashboard`, `#/reader`, `#/live`, `#/tajweed`, `#/progress` or `#/settings`; Back returns to the previous page | | |
| FT-20 🎤 | Start a session on **Live Recitation**, then open **Dashboard** | The top bar shows **Listening**; the session keeps running; clicking the pill returns to Live Recitation | | |
| FT-21 | Choose **Dark**, then **Light**, then **System** in the theme switcher; reload | The whole app changes theme, text stays readable, the choice survives the reload | | |
| FT-22 | On **Quran Reader**, click a word; use **Next word** / **Previous word**; close | The panel shows the same Arabic word and its ID (for example 1:2:2); next/previous move one word; a gold outline marks the selected word | | |
| FT-23 | Type `89:1` in **Go to Ayah** with Juz 30 open; then type `2:1` | Scrolls to 89:1 and briefly tints it; `2:1` says it is not in the passage on screen | | |
| FT-24 | Press **Focus mode**, then Esc | Only the text remains; Esc restores the layout | | |
| FT-25 📱 | At 375 px wide, open the menu button and each bottom-bar entry | Drawer opens and closes (Esc or ×); no horizontal scrolling on any page | | |
| FT-26 | With Windows "Show animations" off (or reduced motion on), start a session | The listening dot does not pulse; nothing slides or animates | | |
| FT-18 | (Saving, needs Docker) Turn saving on, stop after a few words, reload | The saved position is offered; deleting removes it (A11 checks in `docs/A12_MANUAL_VERIFICATION.md`) | | |

## 4b. Live recitation scenarios (LR-01 to LR-15)

**Read this first.** In TEST MODE the highlight follows a fixed script, whatever you say, so TEST MODE can only check the interface: buttons, microphone handling, how marks and states are shown. Checking whether the app follows *your voice* needs the real provider, which stays off until **G10** is approved, and Tajweed results also need **D-007**.

- **Mode** column: **T** = can be checked in TEST MODE (interface only); **R** = needs the real provider (G10).
- **Evidence for every run:** date, browser, microphone, passage, mode, a screen recording (or screenshots before and after), and the session summary.
- Never record or keep someone else's voice without their consent (S7).

| ID | Mode | Scenario | Expected behaviour | What to observe | Failure if | Extra evidence |
|---|---|---|---|---|---|---|
| LR-01 | R | Recite a short passage (Surah 112) | The highlight moves word by word, behind your voice | Delay between saying a word and its highlight | The highlight jumps elsewhere, runs ahead of you, or never moves | Stopwatch delay for 3 words |
| LR-02 | R | Start from the first word | The first word or the second is highlighted (L2 can confirm the first word only if enabled) | When the first highlight appears | The first highlight lands outside the passage start | Time to first highlight |
| LR-03 | R | Recite continuously without pauses | The highlight keeps up or lags steadily; it never gets further behind over time | Whether the lag grows during a long passage | The lag keeps growing (backlog) | Lag at the start and after 1 minute |
| LR-04 | R | Pause 2–3 s between words | The highlight stays on the last confirmed word; status *waiting* | Nothing moves during silence | The highlight moves during silence | Screenshot during a pause |
| LR-05 | R | Repeat one word twice | The highlight does not jump ahead; it may show *uncertain* briefly | Position after the repeat | The highlight skips forward or lands on a different identical word | Position before and after |
| LR-06 | R | Skip one word | A *Not heard* mark may appear on the skipped word, or *uncertain*; the highlight continues after it | The marks list | The highlight jumps far ahead, or a wrong word is marked | Mark shown, with its word ID |
| LR-07 | R | Say a different word in place of one | *Uncertain* or an *Unclear match* mark; never confirmed as correct | Status and marks | The substituted word is shown as a confirmed position with no mark, and tracking moves on as if read correctly | Mark shown |
| LR-08 | R | Restart the current Ayah | The highlight may move back to the Ayah start; a *Went back* mark may appear | Position after the restart | The highlight stays stuck or jumps forward | Mark shown |
| LR-09 | R | Recite very slowly | Words are confirmed later but in order | Order of highlights | Words are skipped or confirmed out of order | Delay per word |
| LR-10 | R | Recite quickly | The highlight lags more but catches up at pauses | Lag at the next pause | Positions are lost or wrong; the backend falls behind permanently | Lag at the next pause |
| LR-11 | **T** + R | Unplug or block the microphone mid-session | "The microphone stopped" message; the highlight is kept; nothing crashes | The message and recovery after reconnecting | A crash, a silent failure, or a stale session | Screenshot of the message |
| LR-12 | R | Background noise (TV or fan) while reciting | More *uncertain* results; never a confirmed wrong passage | Uncertain count in the summary | A wrong passage or a far-off word is confirmed | Summary counts |
| LR-13 | R | Low-volume recitation | *Waiting* or *uncertain*; no false positions | Status | Positions confirmed while the words are not clearly heard | Summary counts |
| LR-14 | R + D-007 | Surah 110: recite جَآءَ (`110:1:6`, madd muttasil) held for 4 counts, then again at natural length | Held: "No issue detected within this check". Natural length: "Possible issue" for that word | The Tajweed panel, the word and the evidence text | A possible issue on a clearly held madd, a count claim for a long madd, or any result without D-007 | Panel screenshot with word IDs |
| LR-15 | **T** + R | Surah 110: ghunnah in ٱلنَّاسَ (`110:2:2`) and qalqalah in يَدْخُلُونَ (`110:2:3`) | Listed as **Not assessed**, never as an issue | Not-assessed details | Any qalqalah or ghunnah result marked as an issue | Panel screenshot |

**Test-mode checks of the same interface states:** use `RECITATION_SCRIPT = "fatiha_mistake_marks"` to see *Not heard*, *Went back* and *Unclear match* marks drawn correctly (FT-08). The Tajweed panel must say it is not assessed in TEST MODE (FT-06).

**How to run the R tests later:** only after G10 is approved and the provider is enabled. The commands will be added to this guide then. Do not edit the code to bypass the registry refusal.

## 5. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `http proxy error … ECONNREFUSED 127.0.0.1:8000` in the Vite terminal | The backend is not running: start terminal 1 first |
| "No recognition provider is configured" | `RECITATION_PROVIDER` was not set in the backend terminal |
| Backend stops with "could not load its model" | The checkpoint in `weights\jonatasgrosman-xlsr53-ar\` is missing or changed (FT-17b). Restore it, or start in TEST MODE (`-TestMode`) |
| "The server is not keeping up with the audio" | The laptop is too busy: close other heavy programs, then start a new session |
| Microphone never asks for permission | It was blocked earlier: reset it in the address-bar icon and reload |
| Arabic shows boxes | A missing font on this machine; the text itself is unchanged (A3 font checks) |

## 6. What needs other people or approvals

- **Real recognition in the app** (G10): live microphone recognition, the real highlighting delay (`D-026`, 2.5 s target), and live Tajweed results can be tested only after G10.
- **Word-position accuracy** (85% target): needs the A-4 manual annotations (ANN-1, ANN-2, ADJ).
- **Tajweed validity**: needs qualified Tajweed teachers to review results on learner recordings (`docs/TAJWEED_ASSESSMENT.md` §6). Nothing in this guide validates Tajweed.
