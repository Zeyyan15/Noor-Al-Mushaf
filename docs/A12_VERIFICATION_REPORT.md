# A12 verification report: Implementation Phase 1 (2026-12-25)

**Status: automated verification complete; manual verification pending** (`docs/A12_MANUAL_VERIFICATION.md`). Implementation Phase 1 is not marked complete until the manual checklist is performed and the user approves.

**What this report does not claim.**
- **A9 is BLOCKED.** No real recognition model was used. Every recitation result below comes from the **scripted provider (TEST MODE)**, which replays a prepared script and ignores what is said.
- The **85% unseen-reciter accuracy target** (SRS NFR-02; see `D-033` on the numbering) has **not** been evaluated.
- The **D-026 target** (end-to-end chunk latency p95 ≤ 2.5 s with a real recogniser) has **not** been evaluated.

## 1. Environment

- **Machine:** Dell Latitude 3470, Intel Core i5-6300U (2 cores / 4 threads), 15.74 GB RAM, no NVIDIA GPU, Windows 10 Pro 10.0.19045.
- **Runtimes:** Python 3.11.9 (project `.venv`), Node with Vite 7.1.12.
- **Database:** PostgreSQL 17.6 in Docker (`noor-al-mushaf-db`, published on `127.0.0.1:5432` only; volume `noor-al-mushaf_postgres_data` kept).
- **Browsers:** Chrome 159.0.8154.59 and Edge 159.0.4402.78, both run headless through the DevTools protocol. Firefox is not installed and no Safari device is available, so **neither was tested**.
- **No new packages were installed.** The browser runs use the `websockets` package already in the environment, a throwaway browser profile, and a synthetic 440 Hz tone file as the fake microphone (no real audio).
- **Isolation:** the user's own servers on ports 8000 and 5173 were left running and untouched. A12 used its own backends on ports 8100–8102 and served the production build (`frontend/dist`) through a same-origin proxy on 5180/5181.

## 2. Automated test suites (final run, 2026-12-25)

| Check | Result |
|---|---|
| Python (`pytest`, full) | **886 passed**, 0 failed, **0 skipped**; 1 warning (third-party Starlette/anyio deprecation, as before) |
| …of which against the real PostgreSQL 17.6 server | 43 passed (`backend/tests/test_storage_postgres.py`, database `noor_test`) |
| Frontend (`npm test`) | **287 passed**, 0 failed, 0 skipped |
| TypeScript check (`tsc --noEmit`) | passed |
| Production build (`npm run build`) | passed (JS 256 kB, gzip 80 kB) |
| Ruff | passed |
| Black (`backend`, `ml/tracking`) | passed (54 files) |
| Alembic | `noor_db` at `a11_0001 (head)`; `alembic check`: no new upgrade operations (no drift). The upgrade/downgrade round trip and drift test also pass in the suite |

## 3. Quran text integrity

Read-only, using the frozen modules (`quran_parser`, `quran_words`, `quran_passages`):

| Check | Result |
|---|---|
| Tanzil SHA-256, `data/raw/quran/…` and the repository-root copy | both `aa0bf9278a177a12e6d9bef621ce37a1d24fa35168b5ae9c13ebcbe01e3686cf` (match) |
| Ayahs | 6,236, from 1:1 to 114:6 |
| Words, full corpus | 77,881; all IDs unique and `surah:ayah:word` |
| Every Ayah rebuilt exactly from its words | yes (all 6,236) |
| Al-Fatiha / Juz 30 | 29 words, 7 Ayahs / 2,456 words, 564 Ayahs; positions zero-based and contiguous |
| API passage = frozen `assemble_passage` (position, word ID, display text) | identical for both |
| API Ayah text = canonical source | identical for both |
| `mvp_words.jsonl` / `mvp_passages.jsonl` | 2,485 lines each; `mvp_passages.jsonl` SHA-256 `b71096d8…` (as recorded); both match the protected-file hashes |
| Protected files (frozen modules, adapter, split code, manifests, data outputs, frozen tests) | match their saved hashes. The only differences are the four A1 contract files changed with approval in A10/A11 (`D-037`, `D-039`); A12 changed none of them |
| Browser DOM text vs API (Chrome and Edge) | every word's ID, position and text, and every Ayah's text, equal the API exactly, for Al-Fatiha and all of Juz 30 |
| Highlighting, display preferences and the saved marker | the Quran text is byte-identical before and after (browser runs and unit tests) |
| Saved progress | stores only passage ID, position and the server's word ID; no Quran text (PostgreSQL tests) |

## 4. End-to-end browser runs (scripted provider, TEST MODE)

Tool: `backend/tools/a12_browser_check.py`. Final runs: Chrome **40/40 passed**, Edge **40/40 passed**, both with the A11 saving flow. Reports are in `reports/a12/browser_chrome_20261225T090052Z/` and `reports/a12/browser_edge_20261225T090130Z/`, with screenshots.

The runs covered:
- 38 in-scope Surahs listed;
- Al-Fatiha (7 Ayahs, 29 words);
- single-Surah selector (Surah 112 in full);
- Juz 30 (564 Ayahs, 2,456 words, ending at 114:6, scrolls to the end);
- right-to-left rendering;
- a TEST MODE label on both the reader and the panel;
- the live highlight moving forward only, with exactly one highlighted word;
- Pause keeping the word in the held look, Resume continuing forward, Stop showing the ended look;
- a passage switch removing the old highlight and status, and re-choosing the same passage not restoring it;
- text size and contrast applying without changing the text;
- nothing sent to the storage endpoints before opt-in;
- opt-in, saving on Pause, reload showing the saved note and marker without starting the microphone, Pause saving keeping data, Delete saved positions, Turn off and delete removing the server data and the browser token;
- no horizontal overflow at 390 px;
- no console errors or uncaught exceptions.

**Observation for review (behaviour as designed):** after Pause or Stop, the highlight can move **one more word**. Chunks recorded before the press are still answered in order. The runs showed that no audio was captured after the press (captured count constant), the late answer only moves forward, and the highlight then stays put.

## 5. Failure drills (A10 M-01 to M-06, automated)

Tool: `backend/tools/a12_failure_drills.py`. Chrome **16/16**, Edge **16/16** (`reports/a12/drills_*_20261225T08*`).

| Drill | Result |
|---|---|
| M-01 | Backend stopped mid-session: "Connection problem … retrying", then "connection to the server was lost" (about 8 s); highlight kept in the ended look; Quran text kept; microphone released |
| M-02 | After a restart, a new session tracks from the script's start; the old highlight is gone |
| M-03 | "Briefly unavailable", then the session ends with "Speech recognition is not responding"; highlight kept |
| M-04 | "Took too long" shown; session continues; the scripted stream restarts from word 1, as documented |
| M-05 | Permission denied (set through DevTools): "Microphone access was blocked"; no session; after allowing, a new session works |
| M-06 | Passage load with the backend down: "The server is not responding…", no Arabic text; Try again recovers |

Limits: a headless browser has no visible microphone indicator, and M-05 was not done through the browser's site settings. The manual procedure remains pending.

## 6. Microphone and audio (A5)

Verified by unit tests (frontend suite) and the browser runs:
- permission requested only on Start;
- conversion to 16 kHz mono signed 16-bit PCM, big-endian on the wire;
- 8,000-sample chunks with ordered sequence numbers and no lost or duplicated samples;
- Pause stops the tracks and closes the audio graph, Resume needs a click, Stop and errors release resources.

Browser runs: no audio was captured after Pause or Stop. No raw audio is persisted or logged: the privacy guard tests pass, and the backend logs held only paths and status codes.

**Not verified:** a real microphone's recording indicator, and device unplugging (manual items A5-2 and A5-5).

## 7. Database and privacy (A11) against PostgreSQL 17.6

Covered by the 43 PostgreSQL tests and the Chrome and Edge saving flows:
- explicit opt-in, with nothing stored before it;
- a 256-bit token stored only as its SHA-256 hash;
- preferences saved and loaded, invalid values refused with 422;
- only server-confirmed positions saved, kept per passage;
- 90-day inactivity expiry, plus the hourly purge;
- deletion in one transaction, after which the old token cannot read or recreate data;
- no audio, transcripts or Quran text in the database.

The backend log from the browser runs (293 lines) contained no `Authorization` or `Bearer` text, no 43-character token-like string and no database password. PostgreSQL publishes `127.0.0.1:5432` only. The development database was empty before and after the runs; one test row left by an aborted run was removed.

## 8. Performance (this laptop; repeatable)

Tools: `backend/tools/measure_a12.py` (`reports/a12/performance_20261225T090438Z.json`) and `backend/tools/measure_scripted_pipeline.py` (`reports/a7/scripted_pipeline_20261225T090847Z.json`).

**Backend, local HTTP:**

| Measurement | p50 | p95 | n |
|---|---|---|---|
| Process start → `/health` (the Quran text is loaded and verified at startup) | 6.6 s (single) | | 1 |
| First Surah list / Al-Fatiha / Juz 30 after startup | 4 / 17 / 115 ms (single) | | 1 |
| Surah list (warm) | 3.2 ms | 4.1 ms | 60 |
| Al-Fatiha passage (warm) | 2.9 ms | 3.6 ms | 60 |
| Juz 30 passage (warm, 513 kB) | 18.0 ms | 29.1 ms | 30 |
| Surah 112 passage (warm) | 2.7 ms | 4.3 ms | 30 |
| Scripted chunk round trip, Al-Fatiha (HTTP) | 9.2 ms | 13.1 ms | 200 |
| …server total / alignment | 6.8 / 6.0 ms | 10.6 / 9.9 ms | 200 |
| A11 opt-in / save preferences / read progress / delete all (PostgreSQL) | 12 / 17 / 16 / 21 ms | 18 / 22 / 18 / 30 ms | 30 each |
| Built frontend files (index, JS, CSS; 267 kB, local) | 10.3 ms | 33.3 ms | 30 |

- **Backend memory** (working set): 126 MB after start, 132 MB after the corpus requests, 134 MB after the scripted sessions and storage operations.
- **Browser** (headless, local, single runs; Chrome / Edge): app open to Surah list shown 0.60 / 0.85 s; Al-Fatiha click to rendered 0.13 / 0.12 s; Juz 30 click to rendered 0.16 / 0.16 s; Start to first confirmed word 2.1 / 1.8 s. The last figure includes the microphone start, about 0.5 s of buffering per chunk and the script's pause before Ayah 1. It is a scripted demo figure, not recognition latency.

**Scripted pipeline, in-process (A7 tool, rerun):**

| Scenario | Server p95 | Lateness p95 |
|---|---|---|
| Al-Fatiha, one session | 10.3 ms | none |
| Juz 30, one session | 76.5 ms | none |
| 2 real-time Juz 30 sessions | 197.5 ms | 3 ms (keeps up) |
| 4 real-time Juz 30 sessions | 469.4 ms | 39 ms (keeps up) |
| 8 real-time Juz 30 sessions | 936.6 ms | 4,157 ms (**falls behind; growing backlog**) |

This matches `D-036`: the limit stays at 8 sessions, and running more than 4 simultaneous Juz 30 sessions is a known limitation of this 2-core development laptop. Aligning against the 2,456-word passage is CPU-heavy. No resources were left open after any scenario.

**Against the targets:**
- **Interface load (SRS, 3 s):** met locally in these runs (0.6–0.85 s). That is local and headless, not a hosted or network measurement.
- **D-026 (p95 ≤ 2.5 s end to end):** **not evaluated.** These figures are backend processing with the scripted provider, plus local HTTP and a demo start time. They exclude a real recogniser.
- **85% accuracy:** **not evaluated.**

## 9. Defects found and fixed during A12

1. **A11 save timing (functional).** Saving after Pause was refused by the server (422 `POSITION_NOT_VALIDATED`), and nothing was saved, whenever a chunk recorded before the press was still in flight. The browser asked for word N while the server had already confirmed word N+1. The server's check worked; the trigger was too early.
   - **Fix:** `frontend/src/settings/savePoint.ts` now requests the save only once the session is paused or stopped **and** no chunk is waiting. A later confirmed word gets its own request.
   - Tests updated (`savePoint.test.ts`). Verified in Chrome and Edge.
   - No backend, contract or A6 change.
2. **A11 layout (cosmetic).** The settings panel ran edge to edge, unlike the other panels. `frontend/src/settings/settings.css` now gives it the same width and centring rule.

The browser tools themselves needed fixes during the work. These were tool mistakes, not app defects:
- two over-strict Pause and Stop checks (they didn't allow for answers to chunks already in flight);
- the DevTools permission name;
- running M-05 without the auto-approve flag.

## 10. Outstanding

- The manual checklist (`docs/A12_MANUAL_VERIFICATION.md`): A3, A5, A8, A10 (M-01 to M-06) and A11 items, all **pending**.
- Firefox and Safari: not tested. Touch and keyboard use: not tested (keyboard is in the manual list).
- The usability study (≥ 80% task completion with consented participants, plan §6 A12): **not performed.** It needs participants and the user's arrangement.
- HTTPS for a hosted build: not applicable; there is no hosted build.
- A9 remains blocked. D-032 (hardware) is still reserved.
