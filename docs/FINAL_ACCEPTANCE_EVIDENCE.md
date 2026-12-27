# Final Acceptance Evidence (status 2026-12-26)

One row per acceptance target, with the evidence that exists and what is still missing. **A target is "met" only where a real measurement supports it.** Targets that need a real recogniser, real audio or people are marked as not evaluated. Nothing here is estimated or carried over without its source.

Machine for all local measurements: Dell Latitude 3470, i5-6300U (2 cores, 4 threads), 15.74 GB RAM, no NVIDIA GPU, Windows 10 Pro. Raw outputs are in `reports/` (gitignored).

## 1. Targets

| Target | Status | Evidence | Missing |
|---|---|---|---|
| **Position accuracy ≥ 85%** on unseen reciters (SRS; `D-040` chunk-level word-position accuracy) | **Not evaluated** | None. No recogniser has been run. The scoring code is implemented and tested on synthetic data (`ml/acoustic/scoring_points.py`, `e0_parameters.py`) | manual references (A-4 annotators); a frozen test run with its own annotation (G19); E1 for any realistic chance of the target. E0 validation diagnostics have run (2026-12-27, dataset reference only, not comparable with 85%: clip-end exact 42.2% at 60.3% coverage; E0 review §28) |
| **End-to-end chunk latency p95 ≤ 2.5 s** (`D-026`) | **Not evaluated** | Scripted pipeline only (TEST MODE): Al-Fatiha chunk round trip p95 13.1 ms over HTTP (n = 200); one Juz 30 session server p95 76.5 ms (`docs/A12_VERIFICATION_REPORT.md` §8). These exclude recognition, browser buffering and the interface update | a real recogniser in the live pipeline (G10), measured end to end under `D-026`'s definition |
| **Quran text integrity 100%** | **Met** (automated) | Tanzil SHA-256 `aa0bf927…` checked at every backend start, and re-checked today (both copies). All 6,236 Ayahs rebuild exactly from their words. API passages equal the frozen assembly. Browser DOM text equals the API for Al-Fatiha and all of Juz 30 in Chrome and Edge. Highlighting and settings leave the text byte-identical (A12 §3) | — |
| **Failure handling ≥ 95%** of defined invalid-input and recoverable-failure tests without a crash | **Met in automated tests; manual check pending** | B-01 to B-23 and F-01 to F-22: all pass (100%, synthetic inputs; `docs/A10_FAILURE_TESTS.md` §4). Browser drills M-01 to M-06: Chrome 16/16, Edge 16/16 (A12 §5) | manual drills M-01 to M-06 (`docs/A12_MANUAL_VERIFICATION.md`) |
| **Recovery ≥ 9/10** simulated recoverable failures show a clear message and allow retry | **Met in automated tests; manual check pending** | 11/11 in the automated tests (A10 §4); confirmed in the headless browser drills | the same manual drills |
| **Backend logic test coverage ≥ 80%** | **Met** (95.0% line coverage) | §2 | a `coverage.py` cross-check, if that package is ever approved for installation |
| **Page load < 3 s in ≥ 95% of 30 runs** | **Met locally** | 2026-12-26, `backend/tools/measure_page_load.py`, production build. Each run used a fresh browser context with an empty cache. Measured from navigation start until the Surah selector lists all 38 Surahs. **Chrome:** 30/30 under 3 s (p50 271 ms, p95 352 ms, max 1,054 ms). **Edge:** 30/30 under 3 s (p50 245 ms, p95 323 ms, max 490 ms). The 95% Wilson interval for the share under 3 s is 0.886–1.0 in each browser (`reports/final/page_load_20261226T155004Z.json`) | measured on loopback only: not on a hosted server, a real network or a phone |
| **Usability ≥ 80% task completion** with consented participants | **Not performed** | — | participants, consent, and the study itself |

## 2. Backend logic coverage

Measured 2026-12-26 with `backend/tools/measure_coverage.py`. It is a standard-library line tracer; no coverage package is installed. The run covered the full Python suite: 1,475 passed and 43 skipped. The 43 skips are the PostgreSQL tests, because Docker Desktop wasn't running. Report: `reports/final/coverage_20261226T160406Z.json`.

**Scope:** `backend/app` and `ml/tracking`, 31 files.

**Result: 3,657 of 3,848 executable lines, 95.0%.** The target is 80%.

| Lowest files | Line coverage | Why |
|---|---|---|
| `backend/app/services/user_storage.py` | 62.8% | its database paths run only in the skipped PostgreSQL tests |
| `backend/app/api/v1/storage.py` | 76.3% | the same reason |
| `backend/app/services/recitation_sessions.py` | 93.7% | rare expiry and race branches |
| all other files | 95.5% or more | — |

The figure is a **lower bound** for the storage code. With the database running, the 43 PostgreSQL tests also execute those paths; they passed on 2026-12-25. The method counts lines much like `coverage.py` line mode, but the numbers won't be identical, for example for multi-line statements.

## 3. Functional requirements in scope (`D-031`)

| Function | Status | Evidence |
|---|---|---|
| Quran text display (Tanzil Uthmani) | Implemented, tested | A2, A3; A12 browser runs |
| Surah, preset and single-Surah selection | Implemented, tested | A3, A8 single-Surah selector; 38 Surahs |
| Microphone capture (16 kHz mono PCM, 0.5-s chunks) | Implemented, tested; manual microphone checks partly done | A5 tests; A5-2 to A5-4 (Pause, Resume and Stop with a real microphone) passed manually by the user on 2026-12-25; A5-1 and A5-5 pending (`docs/A12_MANUAL_VERIFICATION.md`) |
| Session and chunk API | Implemented, tested | A6; structured errors `D-034`, `D-035`, `D-037` |
| Arabic normalization (matching only) | Implemented, frozen | `ml/preprocessing/arabic_text.py` |
| Constrained alignment and word tracking | Implemented, tested | A4; the six `D-027` identical-Ayah pairs have regression tests |
| Live highlighting, uncertainty handling | Implemented, tested | A8; only `POSITION_AVAILABLE` moves the highlight |
| Mistake marks (position-based) | Implemented, tested; browser verification partly done | `D-041`; MM-1 (Al-Fatiha marks) passed manually; the other F-26 checks are pending |
| Error handling and recovery | Implemented, tested | A10; §1 above |
| Progress and preferences (opt-in) | Implemented, tested against PostgreSQL 17.6 | A11; 43 database tests (A12, 2026-12-25) |
| **Arabic speech recognition** | **Not integrated** | only the scripted provider (TEST MODE) in the app. The C1 model runs offline in E0 (validation diagnostics done 2026-12-27); live integration needs G10 |
| Qari-reference comparison; Tajweed assessment | Not in scope | need separate approval (G21, G22; `D-007`) |

## 4. Research stages

| Stage | Status |
|---|---|
| S1–S7 foundations | Implemented; tested synthetically. S7 adopted as `D-042` |
| E0 (off-the-shelf CTC) | Code that needs no audio is complete, tested synthetically. Annotation method approved (`D-046`); 120 clips selected; storage manifest written (`D-047`). G4, G8, G9 done (`D-048`); smoke test passed; validation diagnostics run (E0 review §26–§29). **Awaiting people:** A-4 annotators for the headline |
| E1, E1-abl, E2, E3 | Not started. E1 needs training permission (G13; `D-025`), compute (G12), an encoder licence (G14) and training storage (G15). E2 needs G16; E3 needs G17 |
| E4 (streaming) | Not started: needs E1 to meet its targets, plus G18 |

## 5. Overall status

**Not complete.** The application is implemented and verified with the scripted provider, and three measurable targets are met: text integrity, page load, and failure handling and recovery, the last two in automated runs. The accuracy and latency targets can't be evaluated until a real recogniser runs, and that needs the approvals in §4. Manual verification and the usability study are still pending.
