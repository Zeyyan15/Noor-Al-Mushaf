# PROJECT STATE

Last updated: 2026-12-28 (frontend redesign: app shell, six pages, light/dark theme, word inspector; interface only. `D-052`: API-19 confirmed; the rest open: G10-gated real-time provider with incremental windows, which does not keep up in real time on this laptop; Tajweed length-check MVP and offline expert-audio study; API-19; session summary and Tajweed panel; nothing activated in the live app.)

## Roadmap (`D-031`, approved 2026-12-18)

**E0 status (2026-12-27): validation diagnostics and provisional tuning done; headline pending (A-4); E0 NOT complete.** G1–G9 done (`D-044`, `D-042`, `D-045`, `D-046`, `D-047`, `D-048`). Smoke test passed. Validation diagnostics on 1,750 Juz 30 clips (dataset reference, `D-049`): `D-027` 0 violations, T3 false confirmations 1.3%, clip-end exact 42.2% at 60.3% coverage, misses all behind the last word (lag). Provisional tuning (`D-050`, 24 configurations): no configuration meets ε = 5%; defaults stay active; `min_score` 1.5 is a candidate only. The labelling defect in the tuning record's `selected` field is fixed (2026-12-27; future runs write `selected: null` and a separate fallback field; old records unchanged). Nothing compared with the 85% target or `D-026`. **Next:** the user arranges A-4 (`docs/E0_ANNOTATION_WORKFLOW.md` §7); the three A-4 tools are written and synthetic-tested (2026-12-27): `ml/acoustic/annotation_export.py`, `annotation_finalise.py`, `e0_headline.py` (40 tests); none has been run on real audio or annotations.

**A-4 setup (2026-12-27, `D-051`):** qualified Quran reciters or teachers as ANN-1, ANN-2 and ADJ (roles only); Praat on the annotators' own computer; WAVs handed over only on an encrypted USB drive, with recorded transfer and recorded deletion of every external copy (`annotation_export handover` / `external-deletion`, 3 new tests); export tolerance 0.01 s. **The three people are not yet arranged, so nothing has been exported.**

**Frontend redesign (2026-12-28; interface only, no contract or behaviour change).**
- **Shell:** collapsible sidebar, sticky top bar with the live session state and a theme switcher, and on phones a drawer plus a bottom bar. Hash routes: Dashboard, Quran Reader, Live Recitation, Tajweed Practice, Learning Progress, Settings (`frontend/src/shell/`).
- **Unchanged parts:** every existing component (reader, recitation panel, settings, microphone check) is reused and stays mounted, so changing page never ends a session.
- **Theme:** emerald, ivory and gold tokens with light, dark and system themes. The theme choice is stored only in this browser (`noor.theme.v1`). A11 high contrast still wins, and reduced motion is respected (`frontend/src/theme/theme.css`).
- **New interactions:**
  - word inspector: click a word to see its ID, its marks and its Tajweed results, with next and previous;
  - Go to Ayah, focus mode, and text-size buttons;
  - toasts for a session that ended or failed;
  - Tajweed page with rule and outcome filters and navigation between observations.
- **Honesty rules kept:**
  - every figure comes from the recitation snapshot, the saved positions (after opt-in) or this visit's ended sessions (memory only);
  - no waveforms, simulated activity, percentages or invented results;
  - TEST MODE is still labelled everywhere;
  - the per-session recitation-style setting is shown as **Unavailable**, because no API accepts it.
- **Tajweed report scope:** the report's `rules_assessed` now follows the session's settings (`rule_scope`). Munfasil is listed as assessed only when a style is set, and ghunnah only when it is turned on.
- **Checks:**
  - frontend 345/345 tests pass (16 new in `src/shell/shell.test.tsx`); TypeScript and the production build pass;
  - headless-Chrome screenshots of every page, desktop, dark, focus, tablet and 375 × 812, in `reports/ui/` (gitignored). No horizontal overflow and no console errors.
- **Not yet verified:** on a physical phone, and by you in the browser (FT-19 to FT-26 in `docs/FINAL_TESTING_GUIDE.md`).

**Real-time and Tajweed candidates (2026-12-28, `D-052`: API-19 confirmed, the rest Open; nothing active in the live app).** (1) `ctc-baseline` provider with incremental sliding-window inference: implemented and synthetic-tested; the registry refuses it until **G10**. Offline benchmark (`docs/RECITATION_ANALYSIS_DESIGN.md` §8.3): about 1.1 s compute per 0.5 s chunk, so it **does not keep up in real time** on this laptop. No live-microphone recognition has been tested; no `D-026` measurement exists. (2) Tajweed MVP (`docs/TAJWEED_ASSESSMENT.md`): length checks for madd muttasil, lazim, munfasil (style-dependent) and ghunnah, against the reciter's own natural-madd tempo. On 1,328 analysed expert clips the false alarms were muttasil 4.1%, ghunnah 5.7%, munfasil 1.4%. Munfasil separates the 4-count from the 2-count style (AUC 0.98). Long madds are not measured as true counts. It is **not validated (`D-007`)**, and no learner-mistake detection has been measured. (3) API-19 `GET …/sessions/{id}/tajweed` is an additive contract change, **confirmed by the user on 2026-12-28**; in the live app it always reports the assessment unavailable. (4) Frontend: live details, Tajweed panel (unavailable state in TEST MODE) and a session summary (counts only). (5) L3 approved (`D-053`) and run, 48 configurations (`e0-tuning-20261228T075351Z`): no configuration meets ε = 5%; 0 `D-027` violations; 250 ms gives only a marginal gain (+0.4 exact on check set B); defaults unchanged. L1 and L2 approved (`D-054`) and implemented as opt-in settings of S3 and A4 (off by default; 39 synthetic tests including all six `D-027` pairs); their 24-configuration grid run is in progress. Tests 2026-12-28 (after `D-054`): Python 1,669 passed, 44 skipped (43 PostgreSQL, Docker off; 1 local-fixture module); frontend 328/328; `tsc` clean; build OK; Ruff clean; Black flags only the 4 frozen files. Manual checklist FT-01 to FT-18 in `docs/FINAL_TESTING_GUIDE.md`, **not yet performed**.

**Recitation analysis (2026-12-27; research prototypes, not in the live app; `docs/RECITATION_ANALYSIS_DESIGN.md`).** Lag investigated from the saved validation timelines (`ml/analysis/lag.py`): 31% of ordinary clips never confirm (all one-word clips; 64% of two-word clips), the first confirmation lands on a clip's second word, and the last word often stays unconfirmed. Causes in the code: `min_score` 2.0 against about 1.0 credit per word (A4), and S3's word-completion rule (next word or 400 ms quiet). Proposed fixes L1–L5 need approval (S3 and A4 are frozen; G10; E4). New offline modules with 18 synthetic tests: CTC forced alignment (`ml/analysis/forced_alignment.py`), mistake observations with evidence levels (`ml/analysis/mistakes.py`: tracker events and letter-posterior evidence; everything `POSSIBLE`, nothing confirmed without a validation record; pronunciation and Tajweed never emitted), and a gated Qari comparison (`ml/analysis/reference_comparison.py`: posteriorgram DTW and tempo-normalised timing; the reference registry is empty). Frontend: the marked-words list now shows each mark's evidence level, a "Why?" explanation, session counts and a "not assessed yet" line (no contract change; no Qari selector, since no reference is approved). No mistake-detection accuracy exists: there are no annotated mistakes.

**Implementation Phase 1 closure review (2026-12-25): Implementation Complete — Manual Verification Pending.** Phase 1 is **not** formally closed, and Phase 2 has not started.
- **Automated checks, rerun:**
  - Python 1,211 passed, 0 skipped, including the PostgreSQL 17.6 tests;
  - frontend 311 passed;
  - TypeScript, build and Ruff clean;
  - Black clean apart from the 4 known frozen files;
  - Alembic at head with no drift;
  - Tanzil, the manifests and the frozen modules unchanged.
- **A10 and A11** are recorded as approved, from the user's statements. **A3–A8 and F-04 to F-06** are implemented, but their formal approval is not recorded. **A9** stays BLOCKED, so Phase 1 runs in scripted TEST MODE only.
- **Still pending:**
  - manual A5-1, A5-5, A8-2 to A8-4, M-01 to M-06, A11-1 to A11-8 and mistake marks MM-2 to MM-7 (MM-1 passed manually);
  - the F-M1 decision;
  - Firefox and Safari, and the usability study, which need a decision.

  The shortest remaining checklist is in the plan's §6.10; the open findings are classified in `docs/PROJECT_REVIEW_FINDINGS.md` §9.

**Implementation Phase 1, milestone A1 (architecture and contracts): COMPLETE (2026-12-18; approved with corrections, `D-033`).** Contracts: `docs/PHASE1_ARCHITECTURE.md`. **Milestone A2 (Quran content API): COMPLETE (2026-12-18).** **Milestone A3 (text display and passage selection): IMPLEMENTED (2026-12-18), awaiting the user's review.** Usability walk-through: checks 1–6 (page load, Surah list, Al-Fatiha, Juz 30, Arabic rendering, passage switching) passed, as reported by the user; checks 7 (error handling) and 8 (responsive layout) not yet reported. **Milestone A4 (aligner and tracker logic): IMPLEMENTED (2026-12-22); acceptance criteria met on scripted token streams, all checks pass; awaiting the user's review.** **Milestone A5 (microphone capture): IMPLEMENTED (2026-12-22); automated acceptance checks pass; awaiting the user's review and a real-microphone walk-through.** **Milestone A6 (session and audio API): IMPLEMENTED (2026-12-24); automated acceptance checks pass; awaiting the user's review.** **Milestone A7 (scripted provider and end-to-end tests): IMPLEMENTED (2026-12-24); automated acceptance checks pass; awaiting the user's review.** **Milestone A8 (live highlighting UI): IMPLEMENTED (2026-12-24); automated checks pass; the user reported on 2026-12-25 that live highlighting, Pause, Resume and Stop work in the browser; a single-Surah selector was added on 2026-12-25 at the user's request; awaiting the user's review of that change.** **A9 (temporary recognition provider): BLOCKED (2026-12-25) at the licensing gate; no code written.** The application keeps running with the scripted provider in TEST MODE only. **Milestone A10 (error handling and recovery): IMPLEMENTED (2026-12-25) with the scripted provider; automated acceptance checks pass; awaiting the user's review and the manual failure procedure (M-01 to M-06 in `docs/A10_FAILURE_TESTS.md`, not yet performed).** **Milestone A11 (progress and preferences): IMPLEMENTED (2026-12-25), awaiting the user's review.** Policy `D-038`, API `D-039`; details, data collected and not collected, and results in `docs/PHASE1_APPLICATION_PLAN.md` §6.7. Opt-in only; a random 256-bit server token (only its SHA-256 hash stored), text size and contrast, at most one server-confirmed "where you stopped" position per passage; deleted after 90 days without use. No reading-history screen. Verified against the real PostgreSQL 17.6 container (`noor-al-mushaf-db`, bound to 127.0.0.1 only): Python 880 passed (43 of them against PostgreSQL, none skipped), frontend 285 passed, TypeScript check, build, Ruff and Black clean; Alembic `a11_0001` applied to `noor_test` and the empty development database `noor_db`. Manual browser checks for A11 not yet performed. **Milestone A12 (final verification): automated verification COMPLETE (2026-12-25); manual verification PENDING.** Report: `docs/A12_VERIFICATION_REPORT.md`; checklist: `docs/A12_MANUAL_VERIFICATION.md` (manual passes so far, 2026-12-25: A3-7, A3-8 by emulation, A5-2 to A5-4, A8-1; everything else pending). Final suites: Python 886 passed (0 skipped; 43 against PostgreSQL 17.6), frontend 287 passed, TypeScript check, build, Ruff, Black, Alembic drift check clean. Quran integrity confirmed (Tanzil SHA-256 matches; API and browser text equal the frozen data). Headless Chrome 159 and Edge 159 (synthetic tone, scripted provider): walk-through 40/40 each, A10 drills 16/16 each; Firefox and Safari not tested. A12 fixed two A11 defects: the save-after-Pause timing, and the settings panel width. The 85% accuracy and `D-026` latency targets are not evaluated (A9 blocked). **Implementation Phase 1 is not complete until the manual checklist is performed and the user approves.**

**A9 licensing gate (2026-12-25): BLOCKED.** Checked against the repository's own records only (`docs/DATASETS.md`, `docs/DECISIONS.md` `D-025`/`D-029`/`D-030`, `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §0 and §3.5); nothing was downloaded, installed, loaded, run or contacted, and no hosted inference was used.

- **Muaalem (`obadx/muaalem-annotated-v3`), dataset:** licence conflicting (`mit` card tag vs "All rights reserved" on the project page); recording rights not documented (sources IslamWay: no terms readable; MP3Quran: site-level statement only; `zekr.online`: personal non-commercial use only). Research inference, training, redistribution and commercial deployment: **not established**; `D-025` forbids training on it. Status **INVESTIGATE — NOT APPROVED**. No model trained on it is registered.
- **AQQD, dataset:** CC0 claimed in the paper but conflicting "Waqf … for educational and research use" statement; Dataverse terms unverified; recording rights not established (public sites, YouTube channels, Taibah subset). All four levels **not established**. Status **INVESTIGATE — NOT APPROVED**. Mostly non-Hafs; no transcripts. No model trained on it is registered.
- **Both are datasets, not recognisers.** A provider needs a trained model. Using either would mean training or fine-tuning, which is not authorised (`D-025`, `D-029`).
- **Models in the register:** XLS-R-300M (weight licence UNRESOLVED) and Wav2Vec2-BERT 2.0 (MIT tag) are pretrained encoders with no recognition head, so they cannot recognise speech without fine-tuning (blocked as above). Quran-Lab Zipformer is excluded (`D-030`). Not yet registered: any off-the-shelf Arabic/Quran CTC checkpoint, any Whisper checkpoint (e.g. a Quran fine-tune), any Muaalem-derived model.
- **Evidence still required before A9 can start:** (1) a specific model checkpoint (repository and revision) with its weight licence read from a licence file or official release, recorded with the `D-029` six-use table; (2) the provenance of that model's training audio and evidence that its use for academic research inference is permitted (a model licence alone does not clear the recordings); (3) for any dataset route, written research-use and training permission plus recording rights (for Muaalem, answers to the drafted, unsent author inquiry and the upstream rights holders; for AQQD, the Dataverse terms and how CC0 reconciles with the Waqf statement and the upstream sources); (4) confirmation that it runs locally on CPU with no third-party audio transmission; (5) the user's explicit approval of the selected provider.
- Meanwhile, as planned (§6 "About A9"), Implementation Phase 1 runs with the scripted provider in TEST MODE only.

**Next:** the user decides how to proceed (supply the permission evidence above, or continue with milestones that do not need a real provider). Plan: `docs/PHASE1_APPLICATION_PLAN.md` (A6 details: §6.1; A7: §6.2; A8: §6.3; single-Surah selector: §6.4).

**A8 result (live highlight of the server-confirmed word; frontend only):**

- The reader highlights the word whose passage position and word ID equal the controller's confirmed position, which moves only on `POSITION_AVAILABLE` (D-006). Modes: `live` right after a confirmation; `held` (last confirmed word kept) for `WAITING`, `UNCERTAIN`, `OFF_PASSAGE`, `INVALID_AUDIO`, `PROCESSING_ERROR`, pause and resume; `ended` after Stop, a failure or a lost connection. A compact status line above the text shows the state, the word ID and TEST MODE for scripted sessions. The old session's word is never shown on another passage; a new session starts with none. Late, repeated or out-of-order answers cannot replace a newer confirmed position (new guard in `nextConfirmed`).
- New files: `frontend/src/recitation/liveHighlight.ts`, `frontend/src/recitation/liveHighlight.test.ts`, `frontend/src/reader/readerHighlight.test.tsx`. Changed: `frontend/src/App.tsx` (passes the tracking summary to the reader; header text), `frontend/src/reader/QuranReader.tsx` (highlight class and attributes on the matching word, status line, memoised Ayahs, scroll into view in live mode), `frontend/src/reader/reader.css`, `frontend/src/recitation/RecitationPanel.tsx` (`onSnapshot`; note text), `frontend/src/recitation/recitationController.ts` (stale-answer guard). No backend, API contract, A4, A6 or canonical-data change.
- Verification (2026-12-24): `npm test` 223 passed (202 + 21), 0 failed; `tsc --noEmit` and `npm run build` passed; `pytest` 779 passed (1 third-party warning); Ruff and Black passed. Frozen Quran files, both Tanzil copies (`aa0bf927…`), A1 contracts and schemas, A4 logic and `backend/`, `ml/`, `config/` are unchanged (hash and timestamp checks).
- **Manual browser check (user, 2026-12-25):** live word highlighting, Pause, Resume and Stop work. Later confirmed manually (2026-12-25): Juz 30 auto-scroll and mobile width by emulation (`docs/A12_MANUAL_VERIFICATION.md`).

**Single-Surah selector (2026-12-25, follow-up from the user's manual test):**

- A "Read a single Surah" selector above the text offers the 38 Surahs that API-10 flags in scope (Al-Fatiha and 78–114), each as `N:1-N:<ayah_count>` from the API's verified counts, loaded through the existing passage API; no Surah names (no approved source), no hard-coded counts or text, out-of-scope Surahs never offered. Al-Fatiha and Juz 30 presets unchanged.
- Changing the passage still ends the session (A6, unchanged); `App` now also retires that session so its highlight never reappears, even when the same passage is chosen again. A new session tracks only the new passage; only `POSITION_AVAILABLE` moves the highlight.
- New files: `frontend/src/reader/surahSelection.test.tsx`, `backend/tests/test_surah_passages.py`. Changed: `frontend/src/reader/passageModel.ts` (`buildSurahPresets`, wider `PresetKey`), `frontend/src/reader/QuranReader.tsx` (`SurahSelector`; empty-state text), `frontend/src/reader/reader.css`, `frontend/src/recitation/liveHighlight.ts` (retired-session rule), `frontend/src/App.tsx` (retires the session on a passage change), `frontend/src/reader/QuranReader.test.tsx` (two A3 assertions narrowed: the empty-state wording changed, and the preset-ID check now reads only the preset buttons). No backend application, API contract, A4, A6 session or canonical-data change.
- Verification (2026-12-25): `npm test` 234 passed (223 + 11), 0 failed; `tsc --noEmit` and `npm run build` passed; `pytest` 781 passed (779 + 2), 1 third-party warning; Ruff and Black passed. The backend test loads all 38 whole Surahs through the real A2 API (every Ayah from 1 to the last) and checks out-of-scope Surahs get 422 `OUT_OF_MVP_SCOPE`. Frozen Quran files, both Tanzil copies (`aa0bf927…`), A1 contracts and schemas, A4 logic, `backend/app`, `ml/` and `config/` are unchanged.
- Manual check still needed: choose single Surahs in the browser (desktop and phone width), start and stop a session, switch Surah ↔ Surah and Surah ↔ Juz 30, and confirm no old highlight remains.
- Limitations: with the scripted provider the highlight follows a prepared script, not the user's recitation; no real recogniser exists yet (A9).

**A7 result (scripted provider, development and tests only; it is NOT speech recognition):**

- `backend/app/services/scripted_provider.py`: replays a script of word tokens, one step per audio chunk, through the real A6 pipeline and the real A4 `TextTokenAligner` and `PassageWordTracker`. Scripts name word IDs or Ayah ranges; token text comes read-only from the frozen corpus. Steps can also be wrong (non-Quran) tokens, pauses, processing errors, unusable audio or provider unavailability, with controlled confidence and delays. It never picks a position. Scripts: `config/scripted/fatiha_in_order.json`, `fatiha_with_mistakes.json`, `juz30_opening.json`.
- Selection is explicit: default no provider; `RECITATION_PROVIDER=scripted` (and optional `RECITATION_SCRIPT`) in development or test. Refused in staging, production and unknown environments by the config check, by the provider constructor and at application startup (the service is now built in the FastAPI lifespan). Unknown selections, unregistered IDs, kind mismatches and missing scripts raise; no fallback. A live production Uvicorn start with the scripted provider exited with `ScriptedProviderForbiddenError`; a development start served sessions labelled "TEST MODE: scripted input, not speech recognition".
- Frontend: the recitation controller keeps the last **server-confirmed** word (moves only on `POSITION_AVAILABLE`) and the latest status; the panel shows a TEST MODE banner for scripted sessions, the confirmed word and a status explanation. No reader highlighting (A8).
- New files: `backend/app/services/scripted_provider.py`, `config/scripted/*.json` (3), `backend/tools/__init__.py`, `backend/tools/measure_scripted_pipeline.py`, `backend/tests/test_scripted_provider.py`, `backend/tests/test_scripted_e2e.py`, `frontend/src/recitation/confirmedPosition.test.ts`. Changed: `backend/app/services/provider_registry.py` (scripted registered; factories take a context; no fallback), `backend/app/core/recitation_config.py` (explicit selection), `backend/app/api/v1/recitation.py` (`build_recitation_service`), `backend/app/main.py` (startup validation), `backend/app/services/quran_content.py` (`segmentations()`, read-only), `config/default.yaml` (comment and `scripted.script`), `backend/tests/test_recitation_api.py` (registry test updated for A7), `backend/tests/test_recitation_privacy.py` (scripted provider added to the scan; no-audio-held test), `frontend/src/recitation/recitationController.ts`, `RecitationPanel.tsx`, `recitation.css`, `RecitationPanel.test.tsx`, `frontend/src/test-support/fakeRecitationServer.ts`.
- Verification (2026-12-24): `pytest` 779 passed (592 + 187 A7), 1 third-party deprecation warning; `npm test` 202 passed (191 + 11); `tsc --noEmit` and `npm run build` passed; Ruff and Black passed. End-to-end tests cover normal progression across Ayah and Surah boundaries, incremental tokens, repeated, skipped, wrong and extra words, restarts, low confidence, off-passage speech, all six `D-027` pairs (isolated copy, following-Ayah resolution, same-breath, pause cancelling a lead-in, repeat margin, resumed position, chained 83:22, passages ending on a copy), pause/resume, end, expiry, unknown sessions, duplicates, gaps, backend restart, provider failures and timeouts, unforeseen failure (`D-034`) and 8 concurrent sessions with the 9th refused as busy (`D-035`). Frozen Quran files, both Tanzil copies (`aa0bf927…`), datasets, manifests, A1 contracts and schemas and A4 logic are hash-verified unchanged; no dependency added.
- Measured backend timings (scripted provider, in-process, this laptop; `reports/a7/scripted_pipeline_20261224T170958Z.json`; table in plan §6.2): server total p95 9.2 ms (Al-Fatiha) and 65.6 ms (Juz 30) for one session; with Juz 30 in real time, 4 sessions keep up (p95 439 ms) and **8 fall behind (backlog grows)**. These exclude capture, buffering, network and UI, so they do not test the final `D-026` p95 ≤ 2.5 s target. **`D-036` (user, 2026-12-24):** the A6 limit stays 8 and A4 is not optimised; this is a known temporary performance limitation of the current development laptop, reassessed after real-provider integration and representative-hardware benchmarking.
- Limitations: scripted tokens are clean, so this proves the pipeline and safety rules only, not recognition; not yet tried with a real microphone in a browser; after a provider timeout the fresh stream's script restarts from its first step.

**A6 result (sessions and audio transport; no recognition, no highlighting):**
- Backend endpoints, mounted in `backend/app/main.py`: API-02 create, API-03 audio chunk, API-04 read, API-05 end, API-11 pause, API-12 resume (`backend/app/api/v1/recitation.py`). The session store and the chunk pipeline are in `backend/app/services/recitation_sessions.py`, in memory only: no PostgreSQL, no disk.
- *(As of A6; A7 now registers the scripted provider for development and tests only, still off by default.)* **No recognition provider is configured or registered** (`provider_registry.py` is empty; `config/default.yaml` `recitation.provider` is null). As the A1 contract requires, the real app answers API-02 with 503 `PROVIDER_UNAVAILABLE` and the frontend says so without opening the microphone. The processing path is tested with **test-only provider doubles** inside `backend/tests/test_recitation_api.py`; they are not the A7 provider, are never registered, and show only that validation, sequencing, error mapping and the pipeline work, not that speech is recognised.
- Check order exactly as architecture §4, plus one A6 check after step 6 (stream time must not overlap the previous chunk: 400 `INVALID_HEADER`, not consumed). Big-endian L16 is converted to little-endian exactly once (`audio_wire.py`). The provider runs with a 2,000 ms timeout; a timed-out call is abandoned, its stream closed when it finishes, and the next chunk gets a fresh stream.
- Limits set in A6 (`config/default.yaml`; reasons in plan §6.1): chunk ≤ 16,000 samples (32,000-byte body), 7,200 chunks per session, 7,200 s session age, 600 s inactivity, 8 concurrent live sessions; ended/expired sessions remembered (without audio) for 600 s, at most 256.
- Privacy: sessions hold no audio bytes; nothing written to disk or a database; no network use; logs carry only error-code and exception-class names; error messages are fixed strings. End, expiry, failure and server shutdown close the provider stream and drop the aligner and tracker.
- Frontend: `src/api/recitationClient.ts` (explicit outcomes: ok / error / bad-response / network) and `src/recitation/` (`RecitationController`, `RecitationPanel`, styles). One ordered queue carries chunks, pause, resume and end, so the partial chunk precedes API-11, API-12 precedes new audio, and the final chunk precedes API-05. Counts shown: captured, confirmed by server (200 for exactly that chunk, or a retry answered `DUPLICATE_SEQUENCE`), rejected by server (consumed with an error), waiting, not confirmed. Retries only for requests with no answer (250 ms, 1 s). Lasting connection loss, expired or unknown session, out-of-order or unreadable answers, or a backlog over 20 chunks stop sending and release the microphone. `QuranReader` gained an additive `onPassageChange` prop; changing the passage ends the session. The A5 microphone check stays available, collapsed and local-only.
- Changed existing files (additive): `backend/app/api/v1/errors.py` (recitation errors; required nulls inside `recitation` are now kept, A2 bodies unchanged), `backend/app/main.py`, `backend/app/services/quran_content.py` (`get_assembled_passage()`, same checks as A2), `backend/tests/test_api_contract.py` (A6 paths added to the mounted-endpoint list, as that test asks), `config/default.yaml`, `frontend/src/App.tsx`, `frontend/src/reader/QuranReader.tsx`, `frontend/tsconfig.test.json`.
- Tests: backend `test_recitation_api.py` (83), `test_recitation_privacy.py` (3), `test_frontend_recitation_privacy.py` (4); frontend `recitationClient.test.ts`, `recitationController.test.ts`, `RecitationPanel.test.tsx`, `reader/displayedPassage.test.ts` (46).
- Verification after `D-034`/`D-035` (2026-12-24): backend 180 passed, `npm test` 191 passed, `tsc` clean, Ruff and Black clean (see the report). Earlier A6 verification (2026-12-24): `pytest` 591 passed (501 + 90), 1 third-party deprecation warning; `npm test` 187 passed (141 + 46); `tsc --noEmit` and `npm run build` passed; Ruff and Black passed. A live Uvicorn run answered API-02 with 503 and an unknown session with 404, and its log held only paths and status codes. Frozen Quran files, both Tanzil copies (`aa0bf927…`), datasets, manifests and A4 logic are hash-verified unchanged; no dependency added.
- Limitations and items for review:
  - Not exercised with a real provider or a real microphone end to end (no provider exists before A7).
  - Contract decisions (user, 2026-12-24; plan §6.1): **`D-034`**: an unforeseen chunk failure returns 500 `INTERNAL_ERROR` under the existing schema (no `recitation`), closes the session and releases its resources; the frontend counts the chunk as not confirmed and asks for a new session. Temporary limitation: architecture step 10 still says "+ `recitation`", which the schema does not allow; this case loses the retained-highlight context. **`D-035`**: a full server answers API-02 with 503 `PROVIDER_UNAVAILABLE`, `details.reason` `SESSION_CAPACITY` and a fixed "server busy, try again in a few minutes" message; the frontend shows it as busy, never as missing recognition. Temporary limitation: the error code alone cannot distinguish capacity from a provider fault. A malformed `passage_id` in API-02 is 422 `VALIDATION_ERROR`.
  - Expiry is checked whenever any session request arrives; an abandoned session's provider stream stays open until then or until server shutdown. There is no background timer.
  - A pause longer than 10 minutes expires the session; Resume then reports that a new session is needed.
  - Limits are initial prototype values, not tuned against load.

**A5 result (browser microphone capture only; nothing is sent, recognised, tracked or highlighted):**
- New frontend module `frontend/src/audio/`:
  - `pcm.ts`: downmix to mono (channel average); `StreamingResampler`, a windowed-sinc (Blackman) band-limited resampler from the device's native rate to 16 kHz, with an anti-aliasing cut-off at 0.9 × the output Nyquist frequency, exact sample positions from integer arithmetic (no drift), DC gain 1 and exact pass-through at 16 kHz; float → signed 16-bit with clamping (never wrapping); big-endian L16 encoding with `DataView.setInt16(…, false)` (`D-033`).
  - `chunker.ts`: `ChunkAssembler` cuts 16 kHz samples into 8,000-sample (0.5 s) chunks; a shorter final chunk only when a segment ends (pause, stop, disconnection, error); never an empty chunk. Each `CapturedChunk` carries `index`, `streamStartSample`/`streamStartMs` (captured audio only, paused time excluded), `sampleCount`, `durationMs`, `captureStartTs` (client `performance.now()`, `t_c0` for `D-026`) and the L16 `body`.
  - `micCapture.ts`: `MicCapture` controller (idle → requesting → recording → paused → resuming → recording; stop → idle; failures → error) over an injectable `AudioEnvironment`. The microphone is requested only by `start()` and `resume()`, each from an explicit user action; concurrent calls share one request; stop during a permission prompt closes the stream when it arrives; a generation counter ignores frames from old graphs; pause, stop, dispose, errors and disconnection release tracks, graph and buffers, and repeating them is safe.
  - **Pause releases the microphone completely (user decision, 2026-12-22):** it emits the non-empty partial chunk, stops every track (the browser's recording indicator turns off) and closes the AudioContext and the worklet or ScriptProcessor. Nothing is captured while paused. Resume asks for the microphone again and builds a fresh graph (and resampler, so a different device rate works); chunk numbering and the stream position continue. If the microphone cannot be reopened on resume (permission denied, no device, busy, graph failure, device lost), the session stays `paused` with the error shown, so the user can retry Resume or Stop.
  - `micErrors.ts`: client-local error codes (architecture §4, not application statuses): `PERMISSION_DENIED`, `NO_MICROPHONE`, `MICROPHONE_UNAVAILABLE`, `UNSUPPORTED`, `DEVICE_DISCONNECTED`, `PROCESSING_FAILED`, `INVALID_AUDIO`, each with a user message.
  - `browserAudio.ts`: getUserMedia (echo cancellation, noise suppression and automatic gain control off; no video) → `MediaStreamAudioSourceNode` → AudioWorklet tap (module from an in-memory Blob URL, revoked at once; 512-frame batches) or the `ScriptProcessorNode` fallback → zero-gain node → destination, so the microphone is never played back.
  - `MicCapturePanel.tsx` and `audio.css`: a "Microphone check" panel above the reader (Start, Pause, Resume, Stop, Try again, Try resuming again; chunk count, seconds captured, device rate). Chunks are counted and dropped: A5 sends nothing. The controller is created on the first Start click and disposed on unmount.
- Changed files: `frontend/src/App.tsx` (mounts the panel; reader unchanged); `frontend/tsconfig.test.json` (adds `src/audio`). New test support `frontend/src/test-support/fakeAudio.ts`. New backend guard `backend/tests/test_frontend_audio_privacy.py`: the audio module has no console output, storage, cookies, network calls, `MediaRecorder`, file-system access or browser speech recognition; object URLs only for the worklet source; `getUserMedia` called only in `browserAudio.ts`.
- Tests (mocked browser APIs; no physical microphone): `pcm.test.ts`, `chunker.test.ts`, `micCapture.test.ts`, `browserAudio.test.ts` (including the worklet source run in a fake worklet scope), `MicCapturePanel.test.tsx`: 107 frontend tests (92 at first, plus 15 after the releasing-pause change: pause releases everything, no empty chunk at a boundary, no capture while paused, resume continues numbering and position, several cycles, a changed device rate, permission denied / no microphone / busy / graph failure / device lost during resume, stop during the resume prompt, shared concurrent calls, repeated pause/stop/dispose, unmount while paused, and the panel's resuming and failed-resume views).
- Verification (2026-12-22, after the releasing-pause change): `npm test` 141 passed (34 earlier + 107 A5); `npm run lint` (`tsc --noEmit`) and `npm run build` passed; `pytest` 501 passed (1 third-party deprecation warning); Ruff and Black passed. Frozen Quran files, both Tanzil copies (`aa0bf927…`), datasets and manifests are hash-verified unchanged; no A1–A4 contract or logic changed; no dependency added.
- Limitations:
  - Not yet tried with a real microphone in a real browser: needs the user's walk-through (permission prompt, recording, pause/resume, stop, unplugging, a denied permission).
  - `captureStartTs` is anchored at the first frame of each segment and advanced by sample count, so it is approximate (it ignores the audio clock's drift against `performance.now()` and the few milliseconds of worklet batching).
  - Resume needs the microphone again; browsers that do not remember the permission will show the prompt again on each resume. That the recording indicator really turns off on pause needs the real-browser walk-through.
  - The microphone processing constraints (echo cancellation, noise suppression and gain control off) are an assumption, untested with recitation.
  - Chunk duration and byte limits remain an A6 setting; A5 uses 8,000 samples per chunk.

**A4 result (logic only, on scripted token streams; no audio, no recognition model, no API or UI change):**
- New modules in `ml/tracking/` (model-independent; import allowlist enforced by `ml/tests/test_tracking_contracts.py`):
  - `text_matching.py`: matching text via the frozen `normalize_arabic_text` (display text never changed), edit-distance similarity, and `TokenStream`, which turns word, character or subword tokens into complete recognised words (revisions via `replaces_from_ms`, pauses from `NO_SPEECH`, resume or timing gaps). Phoneme tokens are refused (the text aligner cannot use them).
  - `identical_ayahs.py`: finds Ayahs in the passage whose matching text is identical, and how many following or preceding words tell each copy apart.
  - `text_aligner.py` (`TextTokenAligner`, implements `PassageAligner`): constrained dynamic-programming alignment of the newest recognised words over the whole passage, with continue, skip (≤ `max_skip_words` per arc), restart (back ≤ `max_back_words`, or to an Ayah start ≤ `max_restart_words` back), insertion and substitution moves. It returns ranked `AlignmentCandidate`s with covered, skipped and restart positions and evidence (`CONTINUOUS_PATH`, `SKIP`, `RESTART`, `FOLLOWING_AYAH`, `SAME_BREATH_PRECEDING`). For identical Ayahs it always adds the best path through every other copy as a rival. The anchor is never used as evidence.
  - `word_tracker.py` (`PassageWordTracker`, implements `WordTracker`): thresholds (score, margin, stricter skip and jump values, resync after a substituted word, sustained off-passage speech), `D-027` (no copy confirmed without following-Ayah or same-breath evidence and the stricter `min_repeat_margin`), `D-006` (every non-`POSITION_AVAILABLE` decision keeps the last valid position and word ID), `PAUSED` only from `pause()`, failures through `record_failure()`, events `RESTART`, `SKIP_DETECTED`, `LOW_MATCH_WORD`, `AMBIGUITY_RESOLVED`. Scores are uncalibrated and are not a proficiency judgement (`D-007`).
- Tests (scripted tokens only): `test_tracking_text_matching.py` (11), `test_tracking_identical_ayahs.py` (12), `test_text_aligner.py` (38), `test_word_tracker.py` (49), `test_tracking_d027.py` (152); helper `ml/tests/tracking_script.py`. The `D-027` file covers T1, T2, T2-skip, T2-restart, U6, the rule-2 conditions and the resumed-position case for **all six pairs** (since the 2026-12-22 `D-027` extension), the chained case 83:22 → 83:23 → 83:24, and the safety metric: zero confirmations of a copy before its evidence, and the wrong copy never confirmed.
- Changed files: `ml/tests/test_tracking_contracts.py` (allowlist extended for the A4 modules, `time` and the frozen normaliser, per architecture §6; model, web and backend imports stay forbidden); `ml/tracking/__init__.py` (docstring).
- Verification (2026-12-22): `pytest` 458 passed (1 third-party deprecation warning from Starlette's test client); Ruff passed; Black passed on all A4 files; `npm test` 34 passed and `tsc --noEmit` passed (frontend unchanged). The frozen Quran modules, both Tanzil copies (`aa0bf927…`), datasets, manifests, the adapter and split are hash-verified unchanged; only `ml/tracking/` and `ml/tests/` files changed during A4.
- Limitations:
  - Every threshold is an untuned placeholder (design §4.4); scripted tests prove logic, not recognition accuracy or latency.
  - With the default thresholds, same-breath rule 2 confirms some copies (e.g. 109:3, 84:2, 83:23, 83:35, 79:33, 80:32, 82:13, 83:22) but stays `UNCERTAIN` for others (e.g. 109:5, 84:5, 83:9, 83:20), because a restart into the other copy scores within `min_repeat_margin`. This is the safe direction; following-Ayah rule 1 resolves all of them.
  - Near-identical words (e.g. وَإِيَّاكَ after إِيَّاكَ in 1:5) can briefly give `LOW_MARGIN` until the next word.
  - Text-token alignment only; the frame-level posterior aligner is Implementation Phase 2. No dedicated Basmala-skip move: a reciter omitting the Basmala inside Ayah 1 (`D-022`) is not specially handled and is untested.

**A3 result (display only; no microphone, audio, recognition, alignment, tracking or highlighting):**
- New frontend code:
  - `frontend/src/api/client.ts`: fetch client for API-10 and API-01, with `ErrorBody` parsing and an injectable `fetch`;
  - `frontend/src/reader/passageModel.ts`: builds the Al-Fatiha (`1:1-1:7`) and Juz 30 (`78:1-114:6`) choices from the API's Ayah counts, checks each passage response for consistency, and cuts each Ayah's verbatim `display_text` into word spans by the API's offsets;
  - `frontend/src/reader/readerState.ts`: reducer for loading, error and ready states, which ignores responses to an earlier selection;
  - `frontend/src/reader/QuranReader.tsx` and `reader.css`: passage buttons, the list of in-scope Surahs (number and Ayah count; no names), and the passage view with retry on errors.
- Display rules:
  - Arabic text comes only from the API and is never normalised or rebuilt. Every word is a `<span class="word">` with `data-word-id` and `data-passage-word-index` from the API, ready for A8.
  - Ayahs are `<li data-ayah-id>` elements in a `dir="rtl" lang="ar"` list, grouped by Surah. The Ayah number marker is a separate element outside the canonical text.
  - Pause marks that the frozen tokeniser does not count as words (for example `ۖ`, `ۚ`, `۞`) stay as plain text between word spans.
  - A response that fails the consistency checks is not displayed; an error is shown instead.
- Changed files: `frontend/src/App.tsx` (renders the reader); `frontend/vite.config.ts` (development proxy `/api` → `127.0.0.1:8000`); `frontend/package.json` (`test` script); `.gitignore` (`frontend/.test-build/`).
- Tests (no new dependencies): TypeScript compiled with the installed `tsc` (`frontend/tsconfig.test.json`) and run with Node's built-in test runner; components rendered with `react-dom/server`. A small type shim (`src/test-support/node-test.d.ts`) stands in for `@types/node`. Fixtures (`src/test-support/fixtures.ts`) use synthetic Arabic letter names, not Quran text. `backend/tests/test_frontend_no_quran_text.py` fails if Arabic text appears in frontend application source.
- Verification (2026-12-18):
  - `npm test` 34 passed; `npm run lint` and `npm run build` passed;
  - `pytest` 231 passed (229 + 2); Ruff and Black passed;
  - the real API responses for Al-Fatiha (29 words, 7 Ayahs) and Juz 30 (2,456 words, 564 Ayahs) were rendered through the reader: every word ID, position and Ayah text matched the API exactly;
  - the development proxy served the page, the Surah list, Al-Fatiha and a 422 `OUT_OF_MVP_SCOPE` error from a live backend;
  - frozen Quran files, the Tanzil source, datasets and manifests are hash-verified unchanged; A2 backend code was not changed.
- Not tested: interaction in a real browser DOM (clicks, effects). That needs a DOM test library, which would need install approval.

**A2 result:**
- Endpoints: `GET /api/v1/surahs` (API-10) and `GET /api/v1/passages/{passage_id}` (API-01) are mounted in `backend/app/main.py`, with error handlers that return the single `ErrorBody` shape and HTTP statuses from the A1 mapping.
- New code: `backend/app/services/quran_content.py`, `backend/app/api/v1/content.py`, `backend/app/api/v1/errors.py`.
- The service is a read-only layer over the frozen modules (`parse_quran_file` with checksum verification, `validate_ayah_records`, `build_quran_word_corpus`, `assemble_passage`, `is_mvp_surah`). There is no second parser, no word-ID reconstruction and no text normalisation in responses, and no Surah names.
- Any contiguous range inside Al-Fatiha or Juz 30 is served, including sub-ranges and cross-Surah ranges under `D-016`.
- Errors:
  - malformed ID: 422 `INVALID_PASSAGE_ID`;
  - end before start: 422 `INVALID_PASSAGE_RANGE`;
  - nonexistent Ayah: 404 `PASSAGE_NOT_FOUND`;
  - outside Al-Fatiha + Juz 30: 422 `OUT_OF_MVP_SCOPE`;
  - source missing or checksum failure: 500 `INTERNAL_ERROR`, with no path or details exposed.
- Verification (2026-12-18):
  - `pytest` 229 passed (193 + 36 A2 tests, none skipped);
  - the API output was compared word for word with `assemble_passage`, with the canonical Tanzil Ayah text, and with the 2026-12-13 export `mvp_passages.jsonl` (SHA-256 `b71096d8…` re-verified);
  - Ruff and Black passed;
  - frozen Quran files, the Tanzil source, datasets and manifests are hash-verified unchanged.

**A1 result (contracts only; no endpoint, capture, recognition, alignment or tracking logic implemented):**
- New code:
  - `ml/tracking/` (`vocabulary.py`, `contracts.py`);
  - `backend/app/api/v1/` (`schemas.py`, `contract.py`: an OpenAPI stub router, not mounted in the app);
  - `backend/app/core/recognition_config.py`;
  - `frontend/src/api/contracts.ts`;
  - the generated `docs/api/openapi-v1-draft.json`.
- Approved corrections (`D-033`):
  - `WAITING` means waiting for audio or an operation; `PAUSED` means a deliberate user pause (API-11/12);
  - HTTP 200 only for a processed chunk; invalid audio 400/415/422; provider unavailable 503; unexpected failure 500;
  - audio format declared by `Content-Type: audio/L16;rate=16000;channels=1`, with no extra header.
- Verification (2026-12-18):
  - `pytest` 193 passed (112 existing + 81 contract tests);
  - `ruff` and Black (new files) passed; frontend `tsc --noEmit` passed;
  - backend and frontend vocabularies are identical (tested);
  - frozen and protected files are hash-verified unchanged.
  - No Python type checker is installed.

*Naming.* "Implementation Phase 1" and "Implementation Phase 2" are the delivery phases of `D-031`. The historical foundation phases keep their names in this file and elsewhere:
- "Phase 0": scaffold;
- "Phase 1": Quran text foundation, completed and frozen;
- "Phase 2": audio sourcing.

**Implementation Phase 1: functional live Quran highlighting application.** Milestones in dependency order:
- A1: architecture and contracts (`RecognitionProvider` / `RecognitionResult`, status vocabulary, REST contract): **done 2026-12-18 (`D-033`)**;
- A2: Quran content API: **done 2026-12-18**;
- A3: text display and passage selection: **implemented 2026-12-18, awaiting review** (walk-through checks 7–8 not yet reported);
- A4: aligner and tracker logic (scripted token streams; `D-006`, `D-027`): **implemented 2026-12-22, awaiting review**;
- A5: microphone capture: **implemented 2026-12-22, awaiting review** (real-microphone walk-through outstanding);
- A6: session and audio API: **implemented 2026-12-24, awaiting review** (no provider is configured until A7, so the real app answers session creation with 503);
- A7: scripted provider (tests and development only) and end-to-end test path: **implemented 2026-12-24, awaiting review**;
- A8: live highlighting UI: **implemented 2026-12-24, awaiting review and a manual browser check**;
- A9: temporary recognition provider (licence recorded and approved first): **BLOCKED 2026-12-25** (no candidate has permission evidence or approval);
- A10: error handling and recovery: **implemented 2026-12-25, awaiting review** (failure-test set `docs/A10_FAILURE_TESTS.md`; plan §6.6; manual procedure not yet performed);
- A11: progress, history, preferences (PostgreSQL, anonymous sessions);
- A12: verification.

The temporary provider makes **no accuracy claim**. The 85% accuracy target and the p95 ≤ 2.5 s latency target (`D-026`) are final targets. REST only; no WebSockets without a separate decision.

**Deferred** (kept in the SRS, outside the current implementation scope):
- FR-09/10/13: Quran audio playback and memorisation;
- FR-14/15: Quranic and Hadith retrieval;
- FR-17: Urdu voice commands;
- FR-07/08: Tajweed feedback (`D-007`).

**E0 readiness (2026-12-25, research only: `docs/E0_MODEL_READINESS_REVIEW.md`): BLOCKED.** Nothing was downloaded, installed or run. Phase 1 status is unchanged: Implementation Complete — Manual Verification Pending.
- **Candidates:** eight checkpoints were reviewed from their public cards (displayed licences, not a legal review).
  - **Recommended, pending approval:** `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` at revision `af46c2d8…`. It has an Apache-2.0 tag, Common Voice and Arabic Speech Corpus training audio, and a character vocabulary that maps onto `ar-letters-v1`. It runs on this laptop's CPU, with an estimated 2.5–3 GB of the 8.1 GB free.
  - **Domain-matched alternative, NOT APPROVED:** the Quran fine-tune `rabah2026/…-quran-v_final` (CC BY-NC 4.0). Its training audio comes from Quran-Ayah-Corpus, which is not approved.
  - **Rejected:** `mostafanewir70` ONNX (licence conflict) and `Nuwaisir` (no licence).
  - **Not suitable now:** the NVIDIA FastConformer models (subword units; EveryAyah audio rights; NeMo) and MMS-1B (NC; ≈ 3.9 GB).
- **Missing before E0:**
  - evaluation audio with P-R (none);
  - manual word references for the D-040 headline;
  - a vocabulary-to-`ar-letters-v1` mapping;
  - an offline E0 runner;
  - the S6 §14 metric code and the open S6 parameters;
  - the ML runtime install;
  - a register entry, including the base XLSR-53 licence question;
  - the storage plan (proposed D-042).
- **Questions for the user:** nine, in the review's §6.

**E0 preparation (2026-12-25, audio-independent only: `docs/E0_MODEL_READINESS_REVIEW.md` §8–§11): E0 inference and evaluation remain BLOCKED.** No weights, datasets or audio were downloaded, opened or loaded; nothing was installed, inferred or trained.
- *Implemented and tested synthetically:* `ml/acoustic/ctc_vocab.py` (model-vocabulary → `ar-letters-v1` mapping; the CTC blank column is copied unchanged and keeps its decoding meaning; diacritic, special and unmapped columns are excluded from the letter posteriors without renormalisation and reported as diagnostics, never merged into the blank; model-space greedy decoding keeps diacritics and unreadable tokens visible), `ml/acoustic/protocol_stats.py` (S6/D-040 statistics: letter error rate, nearest-rank percentiles, micro/macro/worst grouping, seeded bootstrap that refuses synthetic data, frozen-config hash, one-test-run log) and `ml/acoustic/e0_runner.py` (offline runner behind a replaceable `CtcAcousticModel` interface). 61 new tests; full pytest 1,272 passed.
- *Awaiting audio:* no validation-reciter audio is held locally (moshaf_4.0, 12.0, 27.0 have 0 shards); retained shards are one Juz 30 shard per Mushaf, including all four test reciters, which must not be used for tuning.
- *Awaiting licensing:* the base `facebook/wav2vec2-large-xlsr-53` weight licence (Apache-2.0 tag only, no licence file) and the fine-tuned checkpoint licence remain unresolved.
- *Awaiting user approval (as of 2026-12-25; superseded by the 2026-12-26 update below):* a recorded Muaalem P-R (non-commercial academic research) decision — no such confirmation was found in the project record, so Muaalem stays INVESTIGATE — NOT APPROVED (proposed D-043 if granted); plus the other decisions in §11 of the E0 review.

**E0 update (2026-12-26): E0 inference and evaluation remain BLOCKED.** Documentation only; no download (only small public metadata pages were read), no install, no inference, no code change.
- *Approved (`D-043`):* Muaalem non-commercial academic research use (P-R), recorded as user-reported confirmation from the dataset owners; P-T, P-D and P-C not granted (`D-025` no-training stands). Training-reciter audio approved for labelled smoke tests only (test reciters excluded; never compared with 85%; never used for tuning). Re-download of validation Mushafs 4.0, 12.0, 27.0 approved to prepare, download waiting for storage approval. Small letters keep the fixed floor score; the Uthmani spelling mismatch is an accepted, separately reported E0 limitation.
- *Licensing review (§13):* no source read gives an explicit licence for the XLSR-53 weights (HF Apache-2.0 tag only, no LICENSE file; fairseq repo MIT). The LDC Babel agreement read limits the data to non-commercial research and forbids redistributing the data, and says nothing about trained models. The safetensors file on `refs/pr/1` (commit `ae71c69…`, sha256 `cd27beae…`) was added by Hugging Face's conversion bot on top of the current main commit, with no other file changed; it is the preferred loading route. Weights stay not approved.
- *Proposed, awaiting approval:* `docs/E0_MANUAL_ANNOTATION_PROTOCOL.md` (120 validation clips, 40 per reciter, second annotator on 36); S6 values Q1a 0.5-s audio-time grid, Q1b latency-free, Q2 ε = 5% and ε₃ = 2%, Q15 k = 1 (§14); storage in `data/raw/muaalem/muaalem-annotated-v3/` on C: (§15; not cloud-synced, not backed up, BitLocker status unconfirmed).
- *Awaiting audio:* the validation shards. *Awaiting licensing:* the weight licences. Full approval list: E0 review §16.

**E0 approvals (2026-12-26).** The user approved G1, G2, G3 and G6 as recommended:
- `D-042`: S7 storage and privacy plan (D-S7-1 to D-S7-9) and destination `data/raw/muaalem/muaalem-annotated-v3/`;
- `D-044`: C1 (`jonatasgrosman/wav2vec2-large-xlsr-53-arabic`) for non-commercial research inference only, licence gaps recorded; `model.safetensors` at `ae71c69…` only, no pickle;
- `D-045`: S6 values Q1a, Q1b, Q2, Q15; A-7 settled.

Remaining before real E0: G4 (validation download), G8 (runtime install), G9 (model download), A-1 to A-6 (A-4 annotators). G5 is optional. E0 is **not** complete.

**Annotation and storage decisions (2026-12-26, `D-046`, `D-047`).**
- **Approved:** A-1, A-2 (Praat), A-3, A-5, A-6, R-1 and S-1.
- **Applied:**
  - `.gitignore` now covers `data/annotations/`;
  - 120-clip selection and clip sheets in `data/annotations/muaalem/8e3fe50e/` (metadata only);
  - storage manifest with 13 entries, from published hashes, with all sizes matched and no shard opened.
- **Remaining for E0:** G4, G8, G9; A-4 for the headline.

**Final-deliverable batch (2026-12-26).** No new approvals were given, so no audio, model or install work was possible. Done:
- **Page load (SRS < 3 s in ≥ 95% of 30 runs):** met locally. Chrome and Edge 30/30 each; p95 352 ms and 323 ms (`backend/tools/measure_page_load.py`).
- **Backend logic coverage (≥ 80%):** met. 95.0% line coverage of `backend/app` and `ml/tracking`, with the PostgreSQL tests skipped (`backend/tools/measure_coverage.py`).
- **Docs:** `README.md` rewritten (it still described the empty scaffold); new `docs/DEVELOPER_GUIDE.md`, `docs/USER_MANUAL.md` and `docs/FINAL_ACCEPTANCE_EVIDENCE.md`, the target-by-target evidence.

**E0 preparation (2026-12-26, after the approvals).**
- Annotation workflow: `docs/E0_ANNOTATION_WORKFLOW.md`, `ml/acoustic/annotation_workflow.py`.
- `D-045` values and the S6 §11.2 selection rule: `ml/acoustic/e0_parameters.py`.
- `D-042` download and storage helper: `ml/data/audio_storage.py`.

All are tested on synthetic data only. New decisions proposed: R-1 (validation-shard retention) and S-1 (storage-manifest entries for the 11 existing shards). Order of remaining work: `docs/E0_EXECUTION_AND_ROADMAP.md` §7.4.

**E0 readiness audit (2026-12-26, `docs/E0_EXECUTION_AND_ROADMAP.md`).**
- **Blockers:** G1/G2 (weight licence, safe loading), G3/G4 (`D-042` storage, then the validation download), G6 with A-7 (S6 values), A-1 to A-6 (annotation, including naming annotators), G8/G9 (runtime, model). G5 is optional cleanup.
- **New code:** `ml/acoustic/e0_evaluation.py` (15 tests): T1 dataset-reference clip-end scoring, T3, the `D-027` per-pair table, distances, corpus-level CER/LER/WER, and the S6 §12 report. `scoring_points.py` gained `classify_decision` and `identical_index`, with no behaviour change.
- **E0 code status:** everything audio-independent is built. The audio-loading clip source waits for G4.
- **Real E0 evaluation:** not performed.
- **Local shards:** test-reciter shards 1.0, 5.0, 8.0 and 24.0 are on disk and must not be opened before a registered frozen test run. The training shards (0.0, 2.1, 6.0, 7.0, 11.0, 19.0, 25.0) serve the `D-043` smoke test.

**A-8 approved (2026-12-26).** `MERGED` boundaries are stored as `"merged_with_next": true` on the earlier word: the earlier word is merged with the following word. Recorded in `docs/DECISIONS.md` and the annotation protocol (§9.1, §11). Scope: annotation format and interpretation only; no change to the canonical text or word IDs. **E0:** audio-independent implementation complete; A-8 approved; real evaluation **BLOCKED** on G1–G9, with G7 still needing A-1 to A-7. Nothing here authorises audio access, downloads, installs or inference.

**E0 readiness fixes (2026-12-26, `docs/E0_MODEL_READINESS_REVIEW.md` §21–§25): done; E0 still BLOCKED.**
- **Training smoke tests:**
  - the runner accepts `TRAINING_RECITER_DIAGNOSTIC` only with `data_kind=None`, for training reciters only. Results go to the new `ml/acoustic/training_smoke.py` report, which has no accuracy figures;
  - S4, scoring summaries and S6 statistics refuse these records by type;
  - `require_tuning_inputs` accepts validation records only, and `require_headline_input` accepts frozen test records with manual references only;
  - S4 `metrics.py` is unchanged. The open item from the previous batch is closed.
- **Test-run authorization:**
  - new `ml/acoustic/file_lock.py` (atomic exclusive create, standard library only);
  - opening a frozen test run writes a permanent `<log>.consumed/<hash>.json` marker. One process wins; all others are refused;
  - `TestRunLog.register` is locked and written atomically (`protocol_stats.py` changed for this only);
  - stale locks are never auto-broken. Only local disks are supported.
- **`MERGED` format:** not confirmed at the time (since approved as A-8, see above). The protocol says "the word pair is flagged `MERGED`" but §9.1 defines no field for it. Decision A-8 is proposed (recommended: keep the `merged_with_next` interval field). The code is unchanged.
- **Kept as limitations:** display-time scoring (needs display timestamps) and incomplete abstention (needs tracker candidates).
- **Tests:** 23 new, plus 1 changed guard test. Full Python suite: 1,398 passed, 43 skipped (PostgreSQL integration tests; database not running). Frontend: 311 passed. Ruff, Black and `tsc` clean. Protected hashes unchanged.

**E0 audio-independent tasks (2026-12-26, user-approved batch; `docs/E0_MODEL_READINESS_REVIEW.md` §17–§20): implemented and tested synthetically; E0 still BLOCKED.**
- **New modules** in `ml/acoustic/`:
  - `scoring_points.py` (E0-1): the S6 outcome classes and D-040 rates. Schedule, prediction timing and near tolerance are required arguments; with k undefined, non-exact confirmations are counted as one `CONFIRMED_NOT_EXACT` class;
  - `run_guard.py` (E0-2): run purposes, and a guard that refuses test-reciter clips except in a registered, single-use `FROZEN_TEST` run;
  - `annotation.py` (E0-3): label validator, reference loader, agreement measures, seeded selection. All protocol values are required arguments;
  - `experiment_record.py` (E0-4): digest-checked JSON run records that can't carry target claims from synthetic or diagnostic runs;
  - `model_loader.py` (E0-5 interface): pinned C1 entry marked PENDING; safetensors-only, checksum and vocabulary checks; stand-in loader for tests.
- **Changed:** `e0_runner.py` checks each clip with the guard before reading samples, and records carry a `purpose`. Two runner tests now use synthetic reciter labels. The S1–S6 code, `ctc_vocab.py`, `protocol_stats.py`, the A4 tracker and the live app are unchanged.
- **Docs:** C1 register entry drafted (E0 review §18; not yet in the design doc's §3.5 register); `docs/MLFLOW_TRACKING_DESIGN.md` (proposal; `D-009` open).
- **Tests:** 146 new tests and the 8 runner tests pass. Full Python suite: 1,375 passed, 43 skipped (all A11 PostgreSQL integration tests: the database wasn't running). Frontend: 311 passed. `tsc`, Ruff and Black are clean on all new code. Protected hashes unchanged.
- **Open item for the user:** S4's `DataKind` has no kind for training-reciter diagnostics, so the runner refuses them for now. Needed before E0-7.

**Phase 2 readiness (2026-12-26, `docs/PHASE2_MASTER_EXECUTION_PLAN.md`): plan written; no experiment can run yet.** Documentation only: no download, install, audio processing, inference or training. Phase 1 status unchanged (Implementation Complete — Manual Verification Pending).
- *E0:* harness parts implemented and tested synthetically; blocked on G1 (weight-licence acceptance), G2 (safetensors route), G3/G4 (storage plan `D-042` and validation download), G6 (S6 values), G7 (annotation), G8/G9 (CPU runtime and model download).
- *E1, E1-abl, E2, E4:* blocked on G12 (hardware/cloud, `D-032`), G13 (P-T training data; `D-025` stands), G14 (encoder licence), G11 (tracker, `D-009`), G15 (training storage); E2 also G16; E4 also G18 (design doc: only after E1 meets targets).
- *E3:* blocked on G17 (Whisper licence, and a scope discrepancy: design doc says clip identification only).
- *Research tracks:* reference-Qari comparison (Q) and pronunciation/Tajweed (T): proposals only; not implemented (`D-007`, F-07).
- *Can proceed now (audio-independent):* E0-1 scoring-point classifier (explicit parameters), E0-2 test-reciter guard, E0-3 annotation tooling, E0-4 run records and model register draft, E0-5 model adapter code, public licence research for E1–E3.

**Implementation Phase 2: acoustic model research, training and integration.** Begins after A12. **Readiness review (2026-12-25, documentation only): `docs/PHASE2_READINESS_REVIEW.md`. No experiment can start yet: every one of E0–E4 lacks an approved model, approved data or approved compute. Implementation Phase 1 is not formally closed (A12 manual checks pending).**

**Phase 2 foundations S1–S4 (2026-12-25): IMPLEMENTED, awaiting review.** New package `ml/acoustic/` only; no A1–A12 file changed; no download, audio, model or training. S1 letter units (`ar-letters-v1`, 36 letters from the frozen normaliser; `ar-letters-diacritics-v1`, plus 11 marks), S2 CTC targets with exact unit-to-word-ID maps, S3 frame-posterior aligner implementing the existing `PassageAligner` contract (decisions still made by the unchanged A4 tracker; not connected to the live session service), S4 metrics keeping transcript quality separate from position tracking (uncertainty never counted as correct). Tests: 211 new, all passed, including 84 `D-027` regression tests over all six pairs on Juz 30 (wrong copy never confirmed). Full Python suite 1,097 passed, 0 skipped, 1 known third-party warning; Ruff and Black clean on the new files. Synthetic frame probabilities only: **no result is a measure of real model accuracy.** Details, limitations and open questions: `docs/PHASE2_READINESS_REVIEW.md` §7. No new decision record was needed.

**Phase 2 foundation S5 (2026-12-25): APPROVED.** Evaluation input builders in `ml/acoustic/eval_inputs.py`, reading manifest metadata only (no audio, no download, no model; the manifest, adapter, split code and S1–S4 files are unchanged). They build T1 clip records (positions, stable word IDs and the S2 CTC target per clip; unvoiced-Basmala and identical-Ayah flags), T2 streams with seeded skip, substitute and restart variants, and T3 off-passage pairs, with 18 explicit exclusion reasons and split-integrity checks. On the real manifest all 282,448 rows became records with 0 exclusions, and the split counts and reciter sets match the frozen split exactly. Tests: 71 new, all passed (synthetic metadata only). Full Python suite 1,168 passed, 1 known warning; Ruff and Black clean. Muaalem stays `INVESTIGATE — NOT APPROVED`; these are inputs, **not accuracy results**. Details: `docs/S5_EVALUATION_INPUTS.md`.

**Phase 2 foundation S6 (2026-12-25): ADOPTED under `D-040`.** `docs/S6_EVALUATION_PROTOCOL.md`, documentation only. No code changed, and no evaluation was run. It defines:
- the diagnostic recognition metrics (CER, LER, WER), kept separate from the position metrics;
- the position metrics, with segment alignment accuracy as the headline against the preserved 85% target, coverage kept separate from accuracy, false-confirmation rate, uncertain rate and position error;
- separate identical-Ayah reporting (violations must be 0), Basmala and unscored rules, T2 pause, skip, restart and substitute scoring;
- latency under the unchanged `D-026` definition, with backend and end-to-end figures distinguished;
- grouping, bootstrap intervals, validation-only tuning and a single frozen test run.

**`D-040`** approved D-S6-1 to D-S6-9, but the false-confirmation limits for the tuning rule stay open. It also answered Q1:
- the headline is now **chunk-level word-position accuracy**: the single predicted word against a manually verified reference word at predefined scoring timestamps, with an exact match only;
- `UNCERTAIN` is not correct and is reported separately;
- confirmed-only accuracy is shown with coverage;
- range IoU is out of the headline.

The 85% target is preserved. A headline result needs a manual word-reference annotation set, which doesn't exist yet. Still open: the scoring-timestamp schedule (must be fixed before evaluation code), latency-free or displayed prediction, the false-confirmation limits, the near tolerance k (to be set by the user; no default), the annotation size, method and audio permission (prerequisites for any 85% claim), tuning before validation annotation, and the SRS wording (Q14; must be settled before the requirement is presented as aligned with the SRS). `NEAR` and `UNCERTAIN` stay separate categories. Dataset-reference metrics are diagnostics only. **S6 does not authorise evaluation or model experiments.**

**Phase 2 foundation S7 (2026-12-25): WRITTEN, awaiting review.** `docs/S7_AUDIO_STORAGE_AND_PRIVACY_PLAN.md`, documentation only. No audio was downloaded, recorded, opened or deleted. It covers:
- the five kinds of audio and derived data;
- the unchanged Phase 1 live-audio rules;
- the dataset permission gate, storage manifest, shard-by-shard processing and cloud transfer;
- participant consent, as separate unticked choices per purpose;
- retention and deletion, access and encryption, logging, temp files and failure cleanup.

Finding: about 3.65 GB of retained Muaalem audio (11 Juz 30 shards, including all four test reciters) is still on disk from the verification. The readiness review's "shards were deleted" wording was corrected. Nine proposed defaults (D-S7-1 to D-S7-9, recordable as D-042; D-041 is now the tracking-event contract) and eight open questions await the user, including keep or delete the retained subset, cloud sync and disk encryption checks, and where permitted audio would be stored. S8 not started.

**Mistake marks, F-04 to F-06 (2026-12-25, D-041): implemented, awaiting review.** Tracking events now name the skipped, poorly matched and restart words; the reader marks them and shows each word's correct canonical text. Details: `docs/PHASE1_APPLICATION_PLAN.md` §6.9. Status of the four areas:
- **Scripted TEST MODE:** mistake marks work end to end with two new scripts; always labelled TEST MODE.
- **Real AI recognition:** pending (A9 blocked); no real mistake has been detected.
- **Reference-Qari comparison:** not implemented.
- **Pronunciation and Tajweed assessment:** not implemented (`D-007`).
Results: Python 1,211 passed, D-027 152 passed, frontend 311 passed, TypeScript, build, Ruff and Black clean. Manual browser check pending.

**Project review (2026-12-25).** `docs/PROJECT_REVIEW_FINDINGS.md`. Documentation only. Confirms from the code that only the scripted provider exists, the `ml/acoustic` foundations are not connected, tracker events carry no word IDs and aren't shown, and no reference-Qari comparison or pronunciation detection exists. Findings F-01 to F-17. A later check the same day found mistake highlighting (F-04 to F-06) **not implemented**: it awaits approval of the A1 contract change. Current state: mistake display none; real AI recognition pending (A9 blocked); reference-Qari comparison not implemented; pronunciation and Tajweed assessment not implemented (D-007). Baseline: Python 1,168 passed, frontend 287 passed, TypeScript clean.

**Muaalem metadata-only preparation (2026-12-25).** `docs/MUALEM_METADATA_INVENTORY.md`. Prepared from the dataset card, the cached file listing, the adapter outputs, the split manifest and summary, and the S5 report. **No audio bytes were accessed**: the audio shard Parquet files were not opened, not even their footers. It lists 211 shards (97.34 GB) over 27 Mushafs, of which 11 (3.65 GB) are retained locally and match the listing sizes. Every documented count matches: 286,537 clips, 285,902 accepted plus 635 quarantined, a manifest of 282,448 rows split 208,573 / 31,730 / 42,145, the hours, and the reciter and Mushaf sets. Tests: 125 passed (the adapter, split and S5 tests). The S5 rerun gave the same digest. Problems found:
- a stale 73.4 MB partial download (`.incomplete`, contains audio bytes) in the dataset cache, not opened or deleted;
- no shard/row locator in the manifest;
- no word timing;
- the retained audio includes all four test reciters.

Licensing stays INVESTIGATE — NOT APPROVED. Every audio step waits for permission. No defect was found in S1–S5. S7–S8 not started. Plan: `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`. It covers:
- licensing;
- cloud GPU access;
- E0 → E1 → E1-abl → E2 → E3 → E4, **order unchanged**;
- unseen-reciter evaluation;
- replacing the temporary provider with the trained model;
- full accuracy, latency and reliability validation.

`D-025`–`D-030` remain in force; the Zipformer is excluded (`D-030`); no dataset is approved for training.

**In parallel:** documentation-only licensing work may continue. Nothing is downloaded, run or trained without the required permissions and explicit approval.

## Current phase

**Issue 2 fixes, 2026-12-29 (`D-062`).**
- P1 (small letters share و ي ن evidence), P2 (pronunciation variants in the posterior aligner)
  and P3 (whole-Ayah omission check) are on by default on the real recognition path; P4
  (fine-tuning) is a separate decision. Switches: `CTC_SMALL_LETTERS`,
  `CTC_PRONUNCIATION_VARIANTS`, `OMISSION_CHECK`.
- Validation (provisional dataset reference): exact 43.0% → 56.7% (set A), 46.3% → 61.0%
  (set B); FCR 32.5% → 18.7% and 23.6% → 14.5%; wrong-passage 1.7%; D-027 violations 0.
  Results in `docs/ISSUE2_ROOT_CAUSES.md`.
- Live Tajweed stays off (`D-061`). Physical-microphone test by the project owner pending.

**Demo build, 2026-12-28 (`D-056` to `D-060`).**
- Library availability per Surah and reciter: `docs/RECITATION_LIBRARY_AVAILABILITY.md` (58 Surahs, 54–114 except 73, 74, 109; Surahs 1–53 not on this computer).
- `D-060`: words the tracker flags (not heard / unclear match) are red, with the expected word, its location and the raw letters the model heard; browser-tested with real recognition on Surah 93. Omissions of a whole Ayah were not detected; since `D-062` the omission check reports them when a later word is confirmed.
- Real recognition: start with `scripts/start-backend.ps1` (the log line `Recognition: REAL speech recognition …` confirms it). `D-059` fixed a 500 after provider timeouts and added catch-up so a busy laptop no longer ends the session; browser-tested with a simulated microphone (Surahs 112, 93). Physical-microphone test pending.
- Reader: all 114 Surahs with names (checked Tanzil metadata) and search; live recitation stays Al-Fatiha + Juz 30.
- Recitation Library: real expert recordings from the locally kept Muaalem shards (test reciters never opened); play, pause, seek, stop; current Ayah shown; a recording can be the practice reference on the Live page. Browser-tested on Surahs 81 and 82.
- Live Recitation: real microphone level, captured → processed → heard → confirmed stages, and a recognition activity log of server answers.
- Fixed: sessions ended after about a minute in the browser because the 2-core laptop fell behind; adaptive pacing (`D-058`) keeps up. Browser test with real recitation (fake microphone): Surah 93 tracked to its last Ayah, Pause/Stop worked, no console errors. **Not yet tested with a physical microphone.**
- Live Tajweed: still off. No `D-007` approval is recorded; the panel now says so plainly.

**Real speech recognition is live (G10, `D-055`, 2026-12-28).**
- The backend start script (`scripts/start-backend.ps1`) runs the real CTC model C1 by default; `-TestMode` runs the scripted provider, which is labelled TEST MODE.
- Default aligner and tracker settings; L1, L2 and L3 off; `D-027` and `D-045` unchanged; live Tajweed off (`D-007`).
- Streaming: 2.0 s context, one model run per 2.5 s of audio. Validation recitation streamed at real-time pace keeps up (at most 2.3–2.8 s behind) and confirms a few correct words per Surah (E0 readiness review, update 12).
- Tested: API streaming and the real UI in headless Chrome with a fake microphone. **Not yet tested with a physical microphone or a live reciter.** The 85% target is not measured.
- L1/L2 tuning finished: none selected; L2 is unsafe (wrong-passage FCR 20–36%); defaults kept (`D-054` outcome).

**Project scope (`D-029`, 2026-12-17):**
- The FYP is an **academic research prototype**.
- Commercial deployment is outside the current FYP scope.
- Future commercialisation remains possible but is neither promised nor authorised.
- Datasets and models licensed for academic research and training may be investigated, even if they prohibit commercial use.
- Nothing is approved automatically. Licence and underlying rights must be verified, per permission level (research use, training/fine-tuning, redistribution, commercial deployment), before any download, training or fine-tuning.
- The earlier commercial-use requirement (`docs/DATASETS.md`, 2026-12-13) is kept as the requirement for any future commercial use.
- **No dataset or model is approved for any use.**

Phase 1 — Quran source verification and text representation (Step 4: Passage Assembly and Position Indexing — COMPLETED AND FROZEN).

**Previous task (historical; superseded as the current task by `D-031` on 2026-12-18) — Phase 2, Step 1: Dataset schema inspection and integration design (IN PROGRESS, awaiting review).** Primary technical candidate `obadx/muaalem-annotated-v3`, backup AQQD (not used yet); neither is approved for commercial training, nor (since `D-029`) for research use or training. Schema analysis and proposed adapter design are in `docs/MUALEM_SCHEMA_ANALYSIS.md` (metadata only; no audio downloaded or loaded; no model trained; no adapter or loader implemented — as of that analysis; the later verification pass, adapter and split are recorded below). Key open item: the frozen Tanzil text puts the Basmala inside Ayah 1 of 112 Surahs, but the dataset's word offsets exclude it, so the mapping convention needs approval.

**Phase 2 dataset verification (2026-12-13 to 2026-12-16, at the user's request; technical only, no licensing change).** Results are in `docs/MUALEM_SCHEMA_ANALYSIS.md` §11.
- **Text metadata, via the Dataset Viewer API:** COMPLETE for all 27 Mushafs and 286,537 clips, with no audio retrieved.
  - 99.86% of single-Ayah clips match the frozen Tanzil text exactly (with the +4 Basmala offset).
  - 31 real mismatches and 80 out-of-range offsets, all tied to يَـٰٓأَيُّهَا or to Basmala text.
  - 109:1 has no usable clip in any Mushaf.
- **Audio, process-then-delete shard pass** (`reports/eda/muaalem/full_pass.py`): COMPLETE on 2026-12-16. All 211 shards (97.34 GB, 286,537 clips) were verified against SHA-256 and analysed.
  - Every clip is WAV PCM_16, 16 kHz, mono, and header durations match the metadata (847.994 h).
  - API and shard results agree exactly for all 27 Mushafs.
- **Retained subset:** 11 shards (3.65 GB, last shard of 11 Mushafs, holding Juz 30) plus the metadata tables, in `data/raw/muaalem/` (gitignored).
- No model trained; no adapter or loader implemented.

Phase 2 — Audio Sourcing: **IN PROGRESS (research only)**, started 2026-12-13. Dataset licensing register created in `docs/DATASETS.md` with 5 candidates (AQQD, EveryAyah WAV mirror, Tadabur, Quran-Ayah-Corpus, QUA). **No dataset is approved for commercial training**, and since `D-029` none is approved for research use or training either; underlying recording rights are unestablished for every candidate. During the research stage no audio was downloaded; audio was later downloaded for technical verification at the user's request (see the dataset verification entry above). No preprocessing or training has started. Four research papers reviewed on 2026-12-13 and recorded in `docs/DATASETS.md` (848-hour expert-recitation corpus, arXiv:2509.00094, added as a high-priority licensing lead; Iqra'Eval and the Applied Sciences phoneme paper as research references; the H-QRF framework as an architectural reference). None is approved as an audio source. Licensing inquiry for the 848-hour corpus recorded in `docs/AUDIO_DATASET_INQUIRY.md` (2026-12-13): published as `obadx/muaalem-annotated-v3`, with audio from IslamWay/MP3Quran/Zekr; audio rights unestablished; author email drafted, **not sent**. Upstream source licensing checked 2026-12-13 (`docs/DATASETS.md`): MP3Quran has a site-level commercial-use statement but recording rights are unverified; `zekr.online` (distinct from the GPL Zekr software) limits reuse to personal non-commercial use; IslamWay terms could not be verified. No audio approved.

## Completed
- [x] User-approved MVP passage scope: Al-Fatiha + Juz 30 (Surah 1 and Surahs 78–114).
- [x] User-approved Hafs 'an 'Asim and Uthmani script.
- [x] User-approved anonymous sessions.
- [x] User confirmed Windows 11, 16 GB RAM, Kaggle available if needed.
- [x] Repository scaffold authored.
- [x] Phase 1 Step 1: Tanzil Uthmani v1.1 source parser, SHA-256 checksum verification (`aa0bf9278a177a12e6d9bef621ce37a1d24fa35168b5ae9c13ebcbe01e3686cf`), and `docs/SOURCE_METADATA.md` verified.
- [x] Phase 1 Step 2: Conservative Arabic text normalization v1 (`ml/preprocessing/arabic_text.py`) completed and formally frozen as a separate derived matching representation (canonical Tanzil display text remains immutable), verified by the Unicode audit at `reports/eda/unicode_normalization_audit.md` (explicit `QURANIC_ANNOTATION_MARKS_TO_REMOVE` set preserving `U+06E5`–`U+06E8`).
- [x] Phase 1 Step 3 (COMPLETED and FROZEN): Word-Level Quran Representation (`ml/data/quran_words.py`, `ml/tests/test_quran_words.py`):
  - Full Quran segmentation: `6,236` Ayahs; total extracted word records: `77,881`.
  - MVP scope: Al-Fatiha (Surah 1) and Surahs 78–114 (`571` MVP Ayahs; `2,485` MVP word records; deterministic export at `data/processed/quran/mvp_words.jsonl`).
  - Unclassified tokens: `0`.
  - Stable word ID format: `surah:ayah:word` (1-based `word_index` within each Ayah).
  - Canonical `display_text` remains exactly as supplied by Tanzil; normalized matching text (`text_norm`) is stored separately.
  - Offsets (`start_offset`, `end_offset`) use Python Unicode character positions.
  - Exact Ayah reconstruction, full character coverage, and `unclassified_tokens` consistency are validated across all `6,236` Ayahs.
  - Verification results: `14` focused tests passed (`ml/tests/test_quran_words.py`), `36` total project tests passed (`pytest -v`), with one non-blocking Starlette/AnyIO deprecation warning (`starlette/testclient.py:51` regarding `anyio.abc.BlockingPortal`).
- [x] Phase 1 Step 4 (COMPLETED AND FROZEN): Passage Assembly and Position Indexing (`ml/data/quran_passages.py`, `ml/tests/test_quran_passages.py`):
  - **Architecture:** `assemble_passage(start_surah, start_ayah, end_surah, end_ayah)` selects a contiguous canonical Ayah range from the Step 3 `AyahWordSegmentation` corpus and builds an `AssembledPassage` (`passage_id` formatted `start_surah:start_ayah-end_surah:end_ayah`, bounds, `total_ayahs`, `total_words`), an ordered tuple of `PassageWord` records, and the `position_to_word_id` / `word_id_to_position` maps. `validate_passage()` re-checks all invariants after assembly. Step 1–3 records are read, never modified.
  - **Zero-based indexing:** `passage_word_index` runs `0..total_words-1` sequentially across Ayah and Surah boundaries (per `D-005`).
  - **Global word ID mapping:** each `PassageWord` keeps the unchanged global `word_id` (`surah:ayah:word`), 1-based Ayah `word_index`, canonical `display_text`, separate `text_norm`, and Unicode offsets. Lookups: `get_word_by_position`, `get_word_id_by_position` (`IndexError`/`TypeError` on bad positions), `get_position_by_word_id` (`KeyError` for IDs outside the passage). Repeated normalized words remain separate occurrences.
  - **Surah continuity validation (`D-016`):** within a Surah, Ayahs must be consecutive. A transition from Surah N to Surah N+1 is accepted only if the passage has reached Surah N's actual final Ayah and Surah N+1 starts at Ayah 1. Skipped Surahs are rejected. Final-Ayah counts come from `get_surah_final_ayahs()`, which runs the Step 1 `validate_ayah_records()` on the checksum-verified Tanzil source, is cached once per process, and is only loaded when a transition occurs. Passages may start or end mid-Surah.
  - **MVP passage boundaries:** `1:1-1:7` (Al-Fatiha: 7 Ayahs, 29 words, positions 0–28, `1:1:1` → `1:7:9`) and `78:1-114:6` (Juz 30: 564 Ayahs, 2,456 words, positions 0–2455, `78:1:1` → `114:6:3`).
  - **Export:** `data/processed/quran/mvp_passages.jsonl` via `.venv\Scripts\python.exe -m ml.data.quran_passages --export-mvp-passages` (Step 3's `mvp_words.jsonl` is not touched). Verified on 2026-12-13: 2,485 records (29 + 2,456), strict UTF-8, LF line endings, no BOM, every line valid JSON, positions sequential from 0 with unique word IDs per passage; two consecutive exports had identical SHA-256 (`b71096d868823dddc2c1b2fb76baa1eba6ab531d8ede4080a71af9f49feac294`).
  - **Test results (2026-12-13):** `22` focused tests passed (`ml/tests/test_quran_passages.py`, including 5 continuity regression tests), `58` total project tests passed (`pytest -v`), one non-blocking external Starlette/AnyIO deprecation warning (`starlette/testclient.py:51`). `ruff check .` passed; `black --check` passed on both Step 4 files.
  - **Warnings and limitations:** full-project `black --check .` reports 4 frozen Step 1–3 files that would be reformatted (`ml/data/quran_parser.py`, `ml/data/quran_words.py`, `ml/tests/test_arabic_text.py`, `ml/tests/test_quran_words.py`). They are left unchanged because those steps are frozen. The repository has no commits yet, so there is no Git baseline to diff frozen files against. Continuity validation always uses canonical Quran Surah lengths, so custom segmentations that cross a Surah boundary must match real Surah lengths. No ASR, audio ingestion, speech alignment, confidence scoring, or repeated-word ambiguity resolution is implemented yet; full-Quran spoken-variant aliases (`2:245`, `7:69`, `52:37`) remain deferred.
- [ ] Local setup gate verified on user's machine.
- [ ] PostgreSQL startup verified on user's machine.
- [ ] GitHub Actions green on remote repository.

## Next
*Grouping under `D-031` (2026-12-18).*
- Items 1–2c record foundation-Phase 2 work and stay as written.
- Items 3–9 are tagged with where they now belong.
- The current task is in the Roadmap section above.

1. Phase 2 Step 1 review done: the adapter decisions were approved by the user on 2026-12-16 and recorded as `D-017`–`D-020` in `docs/DECISIONS.md`:
   - +4 Basmala offset;
   - strip surrounding whitespace in the dataset text before comparing;
   - quarantine with saved reasons, no auto-correction;
   - single-Ayah clips only at first, two-Ayah clips after separate validation, 3–7-Ayah clips excluded.

   Done (2026-12-16): `ml/data/mualem_adapter.py` and `ml/tests/test_mualem_adapter.py` (35 tests on 17 verbatim dataset rows).
   - Full run over all 286,537 rows: 282,448 Quran clips and 3,454 non-Quran clips accepted; 635 quarantined with reasons (467 two-Ayah pending, 80 out of range, 58 spanning 3–7 Ayahs, 30 text mismatches).
   - Output in `data/processed/muaalem/` (gitignored).
   - Verification: 93 tests passed in the full suite; `ruff check .` passed; Black passed on the new files. The 20 existing `.py` files are unchanged.
   - Details: `docs/MUALEM_SCHEMA_ANALYSIS.md` §11.9.

   Licensing still blocks training.
2. **Reciter-disjoint split: APPROVED AND IMPLEMENTED (2026-12-17; `D-021`–`D-024`).**
   - Manifest: `data/processed/muaalem/mualem_split_v1.jsonl` (gitignored; 282,448 entries; SHA-256 `1578140a…`) plus `mualem_split_v1.summary.json`, generated by `ml/data/mualem_split.py`.
   - Derived counts match the expectations exactly: train 208,573 (15 reciters), validation 31,730 (4, 12, 27), test 42,145 (1, 5, 8, 24).
   - 3,454 non-Quran and 635 quarantined records are excluded.
   - Validation checks reciter and Mushaf disjointness, source lines, Phase 1 word IDs, no Basmala mapping, and the dataset revision.
   - Generation is deterministic (byte-identical on rerun).
   - Tests: 19 in `ml/tests/test_mualem_split.py`; full suite 112 passed; Ruff and Black pass.
   - Limitations: Basmala words `S:1:1`–`S:1:4` are not covered; 109:1 is unavailable for MVP evaluation.
   - Licensing still NOT APPROVED. Model training is a separate task and is not authorised.
   - Every test and validation reciter fully covers Al-Fatiha and 563 of 564 Juz 30 Ayahs (all but 109:1), excluding the Basmala words.
   - Details, including the original proposal: `docs/MUALEM_SPLIT_DESIGN.md` §10.
2a. **Acoustic model experiment design: REVISION 3 WRITTEN, awaiting review (2026-12-17; planning only).**
   - Revision 3 applies the review decisions `D-025`–`D-028` (`docs/DECISIONS.md`):
     - `D-025`: no research-only or commercial training on Muaalem; it stays NOT APPROVED. The project waits for licensing clarification and investigates alternative datasets with explicit commercial ML-training rights. No additional dataset or audio is downloaded or processed.
       - **Revisited by `D-029`:** research-only training on Muaalem may be considered, but only after its research-training permission and underlying audio rights are verified. Until then there is no training, and Muaalem stays INVESTIGATE — NOT APPROVED.
       - The alternative-dataset search now looks for verified research-training rights.
     - `D-026`: the latency acceptance criterion is end-to-end chunk latency p95 ≤ 2.5 s (buffering + inference + alignment + interface update), with real-time playback and no growing backlog. Clip-end delay is reported separately, with no threshold yet.
     - `D-027`: strict identical-Ayah policy. No confirmation from continuity alone, and no display-then-correct.
     - `D-028`: letter-based CTC direction. Encoders remain unverified candidates.
   - Revision 2 follows review comments:
     - permission levels P-R (research use) / P-T (training) / P-C (commercial deployment), with Muaalem NOT APPROVED at all three (its `mit` tag is not evidence of audio rights);
     - the full process from CTC output to word ID, covering repeats, skips, substitutions, restarts and uncertain matches;
     - transcript quality evaluated separately from tracking quality;
     - latency components, and how the 2.5 s target is evaluated;
     - context and `UNCERTAIN` rules for the identical Ayahs 83:9/83:20, 83:23/83:35, 84:2/84:5 and 109:3/109:5 (since 2026-12-22 also 79:33/80:32 and 82:13/83:22, `D-027` extension);
     - limits of the four-reciter test set, and a future evaluation plan for learners, women, children and phone audio (not started; no data exists);
     - encoders listed as unverified candidates only.
   - `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`: problem formulation, comparison of approaches, recommended initial experiment (letter-based CTC model on a candidate pretrained encoder, plus constrained passage alignment with abstention), evaluation protocol on the approved split, hardware notes, risks, and prerequisites before training.
   - Nothing was trained, fine-tuned, downloaded or run, and no audio was loaded. The split manifest, adapter and application code are unchanged.
   - Muaalem remains INVESTIGATE — NOT APPROVED. No training is authorised (`D-025`, revisited by `D-029`). Training needs a dataset with documented research-use and training rights, separate authorisation and the prerequisites in §8 of that document.
2b. **Scope revision `D-029` recorded (2026-12-17; documentation only).**
   - Updated: `docs/DECISIONS.md`, `docs/DATASETS.md`, `docs/AUDIO_DATASET_INQUIRY.md`, `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` (revision 4) and this file.
   - Historical commercial-scope text is retained and labelled.
   - Technical decisions, the split (`D-021`–`D-024`), test-set protections and the uncertainty rules (`D-006`, `D-026`, `D-027`) are unchanged.
   - Nothing was downloaded, trained or processed.
2c. **Model-licence register (2026-12-17; revised 2026-12-18 after review; documentation only):** `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §3.5 (revision 6).
   - Licences as displayed in the official repositories, recorded separately for six uses. These are displayed licences only, with no legal review:
     - **XLS-R-300M:** the preferred technical candidate for the first letter-based CTC experiment. Its **weight licence is UNRESOLVED**: the Hugging Face repository has an `apache-2.0` metadata tag but no licence file, and the original fairseq repository is MIT. Apache 2.0 is not treated as conclusive, and the licence must be resolved before download.
     - **Wav2Vec2-BERT 2.0:** `mit` metadata tag; the comparison candidate. Language-count discrepancy recorded, not resolved: 96 language codes in the Hugging Face metadata vs "more than 143 languages" in the card text.
     - **Quran-Lab Zipformer (NPL-1.3, gated):** **excluded from all Noor-Al-Mushaf experiments** (2026-12-18). No access request, download, inference, comparison or use of its outputs, because NPL-1.3 §15 could impose obligations on our own model. Kept only as a documented research reference.
   - No model is selected or approved (`D-028`).
   - Encoder licences do not cover our training data or project; no training data is approved (`D-025`/`D-029`).
   - No weights were downloaded, no access was requested, and nothing was installed or run.
3. **[Implementation Phase 2; documentation-only work may continue in parallel]** Phase 2 audio sourcing (in progress): establish the terms of use and rights holders at the shared upstream audio sources (EveryAyah, MP3Quran, QuranicAudio, Midad) and with reciters/publishers, then verify the AQQD Harvard Dataverse terms and send (after user review) the drafted author inquiry in `docs/AUDIO_DATASET_INQUIRY.md` while checking IslamWay/MP3Quran/Zekr terms of use; see `docs/DATASETS.md`. Do not download or train on any candidate until approved. Per `D-025` as revisited by `D-029`, also investigate alternative datasets whose licences and recording rights permit academic research use and training. Commercial rights are needed only for any future commercial use. This is documentation research only: no dataset or audio download or processing. AQQD and every other candidate remain subject to their own licence and recording-rights checks.
4. **[Implementation Phase 1, A2/A11]** PostgreSQL/backend persistence for the frozen Phase 1 Quran passage/word schema (`docs/DECISIONS.md`) remains available as parallel work.
5. **[Future, after the MVP; unchanged]** Future work (full-Quran scope): implement pronunciation-variant handling for `2:245`, `7:69`, and `52:37` (documented in `reports/eda/unicode_normalization_audit.md` and `docs/DECISIONS.md` `D-013`; not created yet).
6. **[Implementation Phase 2]** Evaluate normalization effects experimentally once ASR/matching evaluation datasets and baselines are established (no recognition accuracy claims yet).
7. ~~**[Implementation Phase 1, A11]** Start PostgreSQL with Docker Compose and verify health~~: **done 2026-12-25** (postgres:17.6, published on 127.0.0.1:5432 only; existing volume `noor-al-mushaf_postgres_data` kept).
8. **[Unscheduled; needs explicit approval, no commit or push without it]** Push repository to GitHub and confirm CI.
9. **[Implementation Phase 2: cloud GPU access; experiment tracking `D-009`]** Resolve GPU VRAM and experiment-tracking choice.

## Open questions
- RTX 4060 VRAM: 8 GB or 16 GB? *(Superseded 2026-12-18: the confirmed development machine, a Dell Latitude 3470 with an i5-6300U, 15.74 GB RAM and no NVIDIA GPU, has no RTX 4060. The hardware decision record and design-doc corrections are proposed but not yet approved.)*
- Implementation Phase 1, A9: which temporary recognition model, if any, can have its licence cleared? None is registered yet.
- ~~A7 finding for the user's decision (8 concurrent real-time Juz 30 sessions fall behind on this laptop).~~ **Decided 2026-12-24 (user): `D-036`.** The limit stays 8 and the A4 aligner is not changed; known temporary performance limitation of the development hardware, to be reassessed after real-provider integration and representative-hardware benchmarking.
- `D-032` is **reserved** for the pending development-hardware decision (Dell Latitude 3470, no NVIDIA GPU); not yet approved.
- SRS numbering inconsistency (recorded in `D-033`, unresolved): the 85% accuracy target is NFR-02 in the SRS requirements table, while the SRS test table labels NFR-07 "AI Tracking Quality". The metric and target are unchanged.
- Surah names: they need an approved, sourced metadata file (the canonical Tanzil text has none). A2 returns Surah numbers, Ayah counts and the MVP flag only, and A3 shows Surah numbers only.
- ~~First content request takes about 3.4 s on this laptop~~: **superseded (A12 measurement, 2026-12-25).** Since A6/A7 the corpus is loaded and checksum-verified at startup (the recitation service builds it), so process start to `/health` takes about 6.6 s and the first content requests take 4–115 ms; later requests are fast. Startup already loads it, so it is outside the user-facing load time; the open question is closed.
- ~~Unknown routes and wrong methods return the framework's default body.~~ **Decided 2026-12-25 (user): `D-037`.** Unknown routes give 404 `ROUTE_NOT_FOUND` and unsupported methods give 405 `METHOD_NOT_ALLOWED` with the `Allow` header, both as `ErrorBody`. Existing codes are unchanged. A10 stays implemented, awaiting final review.
- A3 selection granularity: A3 offers the two MVP passages (Al-Fatiha, Juz 30) as requested. The plan's wider "Surah/Ayah selection in MVP scope" (single Surahs or Ayah ranges, which the A2 API already serves) is not built yet.
- Quran font: no font is bundled or downloaded. The reader uses locally installed fonts (Uthmanic, Amiri Quran, Scheherazade New, Noto Naskh Arabic, then system Arabic fonts). Without an Uthmanic font, some Uthmani marks may render imperfectly. A licensed, bundled font needs approval.
- Production hosting of the frontend and API on one origin (the development proxy covers development only): TBD.
- ~~Values deferred to A6: provider timeout, chunk duration and byte limits, session inactivity expiry.~~ **Set in A6 (2026-12-24):** see the A6 result above and plan §6.1.
- ~~A6 contract notes for the user's review.~~ **Decided 2026-12-24 (user): `D-034`** (500 `INTERNAL_ERROR` without `recitation`, session closed) **and `D-035`** (503 with `details.reason` `SESSION_CAPACITY` and a "server busy" message). Both keep the A1 contract unchanged; their temporary limitations are recorded in `DECISIONS.md`. A later explicit contract revision could add `recitation` to `INTERNAL_ERROR` and a dedicated busy code.
- ~~A5: should Pause release the microphone?~~ **Decided 2026-12-22 (user): yes.** Pause releases the microphone and all audio resources; Resume reacquires it and continues the session. Implemented and tested.
- A5: microphone processing constraints (echo cancellation, noise suppression and automatic gain control are off) are untested with recitation; revisit when real recognition is available (A9).
- Python type checker (mypy/pyright): needs approval to install.
- ~~A4: extend `D-027` to 79:33/80:32 and 82:13/83:22~~ — **decided 2026-12-22** (`D-027` extension, six pairs); A4 needed no algorithm change.
- ~~Design doc §1.4 "words between copies" for 83:9/83:20 and 83:23/83:35~~: **corrected 2026-12-22** from 58 and 57 to 56 (words strictly between, from the frozen data). Figures only; the policy and tests were unaffected.
- A4, needs the user's decision:
  - A4 tracker and aligner thresholds are untuned placeholders; tuning needs real recognition output (A9 or Implementation Phase 2).
  - The text aligner searches the whole passage with no preference for the last valid position (`D-027`: continuity is never evidence); whether a soft search window is wanted later is open.
- ~~Implementation Phase 1, A11: the storage and retention policy for anonymous progress records (SRS: "TBD")~~: **decided 2026-12-25** (`D-038`: opt-in, 90 days without use, user deletion).
- A11 known limitations: opt-in client creation is not rate-limited (revisit before any hosted deployment); the token is a bearer credential with no recovery after browser data is cleared; expired data is purged hourly or when its token is next used; resume opens the saved passage and marks the word but does not seed a new session.
- Experiment tracking: MLflow or Weights & Biases?
- Hosted deployment provider and budget: TBD.

## Evidence policy
No performance metrics are recorded until produced by an actual run and saved with configuration and Git commit metadata under reports/.
