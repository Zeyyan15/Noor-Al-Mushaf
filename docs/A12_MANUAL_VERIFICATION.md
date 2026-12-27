# A12 manual verification checklist (Implementation Phase 1)

Created 2026-12-25 for A12. **Every item is PENDING until a person performs it and records the result.** Updated 2026-12-25 with the user's first manual results (A3-7, A3-8, A5-2 to A5-4, A8-1).

Result labels: **MANUAL PASS** = performed by the user in a real browser; **EMULATION** = browser viewport emulation, not a physical phone; **AUTOMATED** = headless scripted run (evidence only, never a substitute for a manual result). Automated runs (headless Chrome and Edge, a synthetic tone instead of a microphone, scripted provider) already covered parts of several items; that is noted per item, but it does not replace these checks. The automated evidence is in `docs/A12_VERIFICATION_REPORT.md`.

The scripted provider is **TEST MODE**: it replays a prepared script and does not listen to or recognise recitation. No result here says anything about recognition accuracy.

## How to record a result

For each item, write the date, browser, `PASS` or `FAIL`, and a short note (or a screenshot file name) in the Result column. Report any `FAIL` with what you saw.

## 0. Start the app (two terminals)

**Terminal 1, backend with the scripted provider** (PowerShell, from the project folder):

```powershell
cd "C:\Users\Cv\Desktop\BEST FYP\noor-al-mushaf"
$env:RECITATION_PROVIDER = "scripted"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Wait for `Application startup complete.` (about 6–7 s: the Quran text is loaded and checksum-verified at startup).

**Terminal 2, frontend:**

```powershell
cd "C:\Users\Cv\Desktop\BEST FYP\noor-al-mushaf\frontend"
npm run dev
```

Open **http://127.0.0.1:5173/** in the browser. For the A11 items, PostgreSQL must be running: `docker compose up -d db` (from the project folder; it listens on 127.0.0.1 only).

To stop either server, press **Ctrl+C** in its terminal.

## 1. A3: reader

| ID | Check | Steps | Expected | Automated coverage | Result |
|---|---|---|---|---|---|
| A3-7 | Backend unavailable | With Al-Fatiha shown, press Ctrl+C in Terminal 1. Click **Juz 30**. Then restart the backend (Up arrow, Enter), wait for startup, click **Try again**. | A red message: "Juz 30 could not be loaded. The server is not responding…" with **Try again**. No Arabic text in the right panel. After the restart, Try again loads Juz 30 (564 Ayahs, 2456 words). | Same flow passed automatically (drill M-06) in Chrome and Edge. | **MANUAL PASS** (user, 2026-12-25): backend stopped with the frontend running; "The server is not responding" shown; no Quran text shown; no crash; after restarting the backend, Try again loaded Al-Fatiha. (The user retried with Al-Fatiha rather than Juz 30; same code path.) |
| A3-8 | Responsive layout | Press F12, then Ctrl+Shift+M (device toolbar). Choose a phone size (for example 390 × 844). Scroll the whole page. Load Al-Fatiha and Juz 30. | No sideways scrolling. Panels stack vertically. Arabic text wraps right to left, readable, Ayah circles separate. Buttons can be tapped. | No horizontal overflow at 390 px in headless Chrome and Edge; screenshots checked. | **MANUAL PASS, by EMULATION** (user, 2026-12-25): mobile width in the browser's device toolbar, including the exact 375 × 812 viewport; Arabic readable, RTL kept, Surah selector and controls fit, no horizontal overflow or clipping seen. **AUTOMATED** 375 × 812 check also passed (§1a). Not a physical phone. Touch-target finding F-M1 is open. Tapping on a real touch screen: PENDING |

### 1a. Mobile-width check at 375 × 812 CSS pixels (2026-12-25)

**This was an automated browser viewport emulation, not a physical phone.** The user separately performed a manual check at the same viewport (A3-8).

- **Setup:** headless Chrome 159.0.8154.59 driven through the DevTools protocol (no Playwright installed). `Emulation.setDeviceMetricsOverride` set **width 375, height 812 CSS px**, device scale factor 2, `mobile: true`, with touch emulation on. The page reported `innerWidth` 375 and `innerHeight` 812.
- **App:** the current production build of the frontend, with its own local backend. The user's servers were not used.
- **Screenshots and measurements:** `reports/a12/mobile_375x812_20261225T092037Z/`:
  - `01_top_initial.png` (top of the page);
  - `02_settings_open.png` (settings panel);
  - `03_reader_selector_and_fatiha.png` (Surah selector and Al-Fatiha);
  - `04_fatiha_text.png`;
  - `05_juz30_end.png` (114:6);
  - `06_juz30_middle_89_1.png` (Surah 89);
  - `results.json`.

| Check | Result | Evidence |
|---|---|---|
| No horizontal page overflow | PASS | `scrollWidth − innerWidth` = 0 px in every state (initial, settings open, Al-Fatiha, Juz 30); no element extends past the left or right edge |
| Arabic text readable | PASS | Quran text 24 px with 52.8 px line height; screenshots show joined letters, diacritics and Uthmani marks (for example ۖ in 89:17) correctly placed |
| RTL rendering | PASS | `.ayahs` has `dir="rtl"`, `lang="ar"` and computed direction `rtl`; the first word sits flush at the right edge and to the right of the second word; Ayah circles are outside the canonical text |
| Surah selector fits | PASS | 309 px wide, from x = 33 to x = 342, inside its panel (12 to 363) |
| Buttons and settings controls fit | PASS | 9–10 visible controls; none outside the viewport |
| Nothing important clipped | PASS | no element hides overflowing content; no inner scroll areas |
| Vertical scrolling | PASS | Juz 30 page is 28,908 px tall; scrolling reached 114:6 (scrollY 28,096) with that Ayah fully in view |
| Console errors | none | |

**Finding F-M1 (open; reported, not fixed): small touch targets in the A11 settings and the fold-out headings.** These controls are below the 24 × 24 CSS px minimum target size in WCAG 2.2 (criterion 2.5.8):
- the "Quran text size" and "Contrast" drop-downs (19 px tall);
- "Turn on saving where I stopped" (21 px), which uses the browser's default button style;
- the "Display and saving settings" and "Microphone check" fold-out headings (20–21 px).

The passage buttons, Surah selector and recitation buttons are larger. Everything fits and works; this is a usability issue for touch screens, not overflow. A fix would be a CSS-only change giving these controls a minimum height, like the recitation buttons. It awaits the user's decision.

Minor, not a defect: at 375 px the Contrast drop-down wraps onto a second line under its label.

## 2. A5: microphone (real device)

| ID | Check | Steps | Expected | Automated coverage | Result |
|---|---|---|---|---|---|
| A5-1 | Permission only on Start | Reload the page. Do not press anything for 10 s. | No microphone prompt and no recording indicator until you press **Start recitation**. | Unit tests only. | PENDING. The user confirmed that pressing Start asked for permission and showed the indicator; the "no prompt or indicator before Start" part was not reported. |
| A5-2 | Pause releases the microphone | Start recitation on Al-Fatiha, speak, press **Pause**. | The browser's recording indicator (tab dot / address-bar icon) turns **off**. Panel: "Paused: the microphone is off". The highlight stays (grey). | Headless runs show no audio captured after Pause; the indicator cannot be seen headless. | **MANUAL PASS** (user, 2026-12-25): indicator disappeared on Pause and the app said the microphone was off. |
| A5-3 | Resume needs a click | While paused, wait 10 s, then press **Resume**. | Nothing restarts on its own. After Resume the indicator returns and the highlight continues forward. | Headless: resume continued forward. | **MANUAL PASS** (user, 2026-12-25): Resume reacquired the microphone and the indicator reappeared. The "nothing restarts on its own during a 10 s wait" part was not separately reported. |
| A5-4 | Stop releases | Press **Stop**. | Indicator off. Highlight drawn with a dashed outline (ended). | Headless: no audio after Stop; ended look shown. | **MANUAL PASS** (user, 2026-12-25): indicator disappeared and the session ended. |
| A5-5 | Device unplugged (if you use a USB/Bluetooth microphone) | Start recitation, then unplug or disconnect the microphone. | A microphone message; recording stops; the highlight is kept; Start a new session is offered after reconnecting. | Unit tests only. | PENDING |

The user reported on 2026-12-25 (A8 manual test) that live highlighting, Pause, Resume and Stop worked with a real microphone. The indicator behaviour was confirmed in a later manual check (A5-2 to A5-4).

## 3. A8: live highlighting and selection

| ID | Check | Steps | Expected | Automated coverage | Result |
|---|---|---|---|---|---|
| A8-1 | Juz 30 scrolling | Load **Juz 30**, start recitation with `$env:RECITATION_SCRIPT = "juz30_opening"` set before starting the backend. Then scroll to the end of Juz 30 (114:6). | While recording, the highlighted word stays in view. Scrolling to 114:6 is smooth; the page does not jump back unexpectedly. | Headless: Juz 30 scrolls to 114:6. Auto-scroll during live tracking not checked automatically. | **MANUAL PASS** (user, 2026-12-25): Juz 30 with a scripted session; the highlighted word scrolled into view automatically as it advanced. Scrolling to 114:6 was covered by the AUTOMATED and emulated checks (§1a). |
| A8-2 | Narrow-width layout during a session | Device toolbar at phone width; start a session on Al-Fatiha. | The TEST MODE label, status line and highlight are readable and do not overlap the Quran text. | Layout checked at 390 px without a live session. | PENDING |
| A8-3 | Single-Surah selector | Use **Read a single Surah**: choose Surah 1, then Surah 112, then Surah 114 (by mouse, then by keyboard: Tab to the list, arrow keys, Enter). | Each loads in full (first to last Ayah). The list shows only Surah 1 and 78–114. Keyboard selection works. | Headless: Surah 112 loads in full (selected by script, not by keyboard). | PENDING |
| A8-4 | Passage switching removes the old highlight | Start a session on Al-Fatiha, wait for a highlight, then switch to Juz 30, then back to Al-Fatiha. | Switching ends the session; no highlight remains on either passage; returning to Al-Fatiha does not bring the old highlight back. | Passed automatically in Chrome and Edge. | PENDING |

## 4. A10: failure procedure (`docs/A10_FAILURE_TESTS.md`)

Follow M-01 to M-06 exactly as written in `docs/A10_FAILURE_TESTS.md` (manual table). The automated runs passed all of M-01 to M-06 in headless Chrome and Edge, with these limits: the microphone indicator cannot be seen headless (M-01, M-03), and M-05 denied the permission through the DevTools protocol rather than the browser's site settings.

| ID | Result |
|---|---|
| M-01 Backend stopped during a session | PENDING |
| M-02 Backend restarted | PENDING |
| M-03 Provider unavailable | PENDING |
| M-04 Provider timeout (note: the scripted stream restarts from word 1 after the timeout, as documented) | PENDING |
| M-05 Microphone permission denied (site settings) | PENDING |
| M-06 Passage load with the backend down | PENDING |

## 5. A11: saving and preferences (needs PostgreSQL running)

Use a normal (not private) window, so local storage persists across reloads.

| ID | Check | Steps | Expected | Automated coverage | Result |
|---|---|---|---|---|---|
| A11-1 | Enable saving | Open **Display and saving settings**. Read the explanation. Press **Turn on saving where I stopped**. | The explanation mentions no audio stored, no account, no recovery, 90 days. After pressing: "Saving is on…" with Pause saving, Delete saved positions, Turn off and delete my data. | Passed automatically (Chrome, Edge). | PENDING |
| A11-2 | Save after Pause/Stop | Load Al-Fatiha, Start recitation, wait for a few words, press **Pause**, then **Stop**. | Within a second or two the settings panel lists "Passage 1:1-1:7: you stopped at word …", equal to the last confirmed word shown in the recitation panel. | Passed automatically. | PENDING |
| A11-3 | Reload | Reload the page (F5) and open Al-Fatiha. | A "Where you stopped last time: word …" note with **Go to it**; that word has a double underline (different from the yellow live highlight). The microphone does not start. **Go to it** only scrolls. | Passed automatically (note, marker, no microphone). Go to it scrolling not checked. | PENDING |
| A11-4 | Text size and contrast | Change **Quran text size** through all four values and **Contrast** to High contrast. Reload. | The Arabic text grows and shrinks; high contrast darkens text and borders. The Quran text itself does not change. Settings survive the reload. | Size and contrast applied, text unchanged (automated). Reload persistence covered by unit tests. | PENDING |
| A11-5 | Pause saving | Press **Pause saving (keep my data)**. Run another session and Pause. | The panel says saving is paused; the saved list is unchanged; no new position is saved. **Resume saving** turns it back on. | Pause keeps data (automated). | PENDING |
| A11-6 | Delete saved positions | Press **Delete saved positions**. | "Your saved positions were deleted." The list is empty; saving stays on; settings remain. | Passed automatically. | PENDING |
| A11-7 | Turn off and delete all data | Press **Turn off and delete my data**, read the confirmation, press **Cancel** once, then repeat and press **Yes, delete everything**. Reload. | Cancel deletes nothing. After confirming: the deletion message; saving is off; after reload no saved note appears; display settings still apply locally. | Passed automatically; database confirmed empty afterwards. | PENDING |
| A11-8 | Phone width | Repeat A11-1 and A11-3 with the device toolbar at phone width. | Panel readable, buttons tappable, no sideways scrolling. | Layout at 390 px checked (after a layout fix on 2026-12-25). | PENDING |

## 5a. Mistake marks, F-04 to F-06 (`D-041`, scripted TEST MODE only)

Start the backend with `$env:RECITATION_PROVIDER = "scripted"` and `$env:RECITATION_SCRIPT = "fatiha_mistake_marks"` (or `"juz30_mistake_marks"` for MM-3), then hard-refresh the page. The marks come from a prepared script and say nothing about the user's recitation. They are not a pronunciation or Tajweed check (`D-007`).

| ID | Check | Expected | Automated coverage | Result |
|---|---|---|---|---|
| MM-1 | Al-Fatiha with `fatiha_mistake_marks` | TEST MODE shown; the list shows Unclear match 1:4:1, Not heard 1:5:2, Went back 1:6:3 → 1:6:1 | Unit, render and HTTP end-to-end tests | **MANUAL PASS** (user, 2026-12-25, F-26 Step 2) |
| MM-2 | Underline styles | 1:4:1 مَـٰلِكِ red double; 1:5:2 نَعْبُدُ orange dashed; 1:6:1 ٱهْدِنَا blue dotted; 1:6:3 not underlined | **AUTOMATED** headless Chrome render, 2026-12-25: all three correct (`reports/f26/fatiha_marks_20261225T172825Z/`) | PENDING (manual visual confirmation) |
| MM-3 | Juz 30 with `juz30_mistake_marks` | Went back 112:4:5 → 112:4:2; Not heard 113:2:3; Unclear match 114:5:2 | HTTP end-to-end test | PENDING |
| MM-4 | Passage switch clears marks | Switching to another passage, or back, shows no old marks | Controller and render tests | PENDING |
| MM-5 | New session starts clean | Start recitation again: no marks from the previous session | Controller tests | PENDING |
| MM-6 | Stop keeps marks as a record | After Stop the marks stay, with the ended highlight | Controller tests | PENDING |
| MM-7 | Desktop and phone width with marks | List and underlines readable; no sideways scrolling | None | PENDING |

## 6. Browsers

| Browser | Status |
|---|---|
| Chrome 1xx (installed) | Automated headless runs passed; manual checks PENDING |
| Edge 159 (installed) | Automated headless runs passed; manual checks PENDING |
| Firefox | **Not installed on this machine: not tested** |
| Safari | **No macOS/iOS device: not tested** |

## 7. Summary (updated 2026-12-25, Phase 1 closure review)

**Done manually:** A3-7, A3-8 (by emulation), A5-2, A5-3, A5-4, A8-1, MM-1.

**Automated evidence only (needs a person):** MM-2 (headless render correct).

**Still pending:**
- **A3:** tapping on a real touch screen (A3-8 note); the F-M1 decision.
- **A5:** A5-1 (no prompt before Start), A5-5 (microphone unplugged, only if a USB or Bluetooth microphone is available).
- **A8:** A8-2 (narrow width during a session), A8-3 (single-Surah selector, including keyboard), A8-4 (switching without stale highlights).
- **A10:** M-01 to M-06.
- **A11:** A11-1 to A11-8.
- **Mistake marks:** MM-2 to MM-7.
- **Not covered by this checklist, but A12 acceptance criteria:**
  - Firefox and Safari: not available on this machine;
  - the usability study with consented participants (≥ 80% task completion);
  - an HTTPS check, which applies only if a build is hosted.

## Sign-off

Implementation Phase 1 can be marked complete only after the items above are recorded as PASS (or any FAIL is fixed and re-checked) and the user approves.

**Closure review, 2026-12-25: Implementation Complete — Manual Verification Pending.** Not signed off. See `docs/PHASE1_APPLICATION_PLAN.md` §6.10 for the closure criteria and the shortest remaining checklist.
