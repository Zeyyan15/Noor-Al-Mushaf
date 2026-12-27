# Noor-Al-Mushaf

A Quran recitation assistant, built as an academic research prototype (FYP; `D-029`). The user picks a passage and recites it; the application follows along and highlights the current word, keeping the last confirmed word when it is unsure.

## Status (2026-12-26)

| Part | Status |
|---|---|
| Implementation Phase 1, the application (A1–A12) | **Implemented and tested.** Manual verification is still pending (`docs/A12_MANUAL_VERIFICATION.md`) |
| Speech recognition in the application | **Not connected.** The only provider is the scripted one, labelled **TEST MODE** on screen; it replays a prepared script and ignores what is said. A9 is blocked, and G10 (live wiring) is deferred until the E0 report |
| Implementation Phase 2, acoustic research (E0–E4) | Foundations (S1–S7) done. E0 model (C1) downloaded and verified; offline smoke test and validation diagnostics run on 1,750 Juz 30 clips (2026-12-27; dataset reference only, never compared with the 85% target; `docs/E0_MODEL_READINESS_REVIEW.md` §26–§29). The headline needs the annotators (A-4); E1–E4 not started |
| Targets | 85% position accuracy and D-026 latency (p95 ≤ 2.5 s end to end): **not evaluated**. Measured evidence: `docs/FINAL_ACCEPTANCE_EVIDENCE.md` |

Scope (`D-031`): passage selection, live highlighting, uncertainty handling, error recovery, mistake marks from the tracker (`D-041`), and opt-in progress and preferences. Not in scope now: Quran audio playback, memorisation, retrieval, Urdu voice commands, Tajweed feedback (`D-007`), and reference-Qari comparison.

## Quick start (Windows, PowerShell)

Prerequisites: Python 3.11, Node.js 22 or later, Git. Docker Desktop is needed only for saved progress and preferences (PostgreSQL).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env          # local development values; never commit .env
cd frontend; npm install; cd ..
```

Run it (two terminals):

```powershell
# terminal 1: backend, with the scripted provider (TEST MODE)
$env:RECITATION_PROVIDER = "scripted"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# terminal 2: frontend
cd frontend; npm run dev             # then open http://127.0.0.1:5173/
```

Without `RECITATION_PROVIDER`, there is no provider: the reader works and starting a recitation is refused with a clear message.

Optional, for saved progress and preferences:

```powershell
docker compose up -d db
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
```

Full instructions, configuration, tests and tools: **`docs/DEVELOPER_GUIDE.md`**. How to use the app: **`docs/USER_MANUAL.md`**.

## Documentation map

| Topic | Document |
|---|---|
| Where the project stands | `docs/PROJECT_STATE.md` |
| Decisions | `docs/DECISIONS.md` |
| Architecture and contracts | `docs/PHASE1_ARCHITECTURE.md`, `docs/api/openapi-v1-draft.json` |
| Application plan and milestones | `docs/PHASE1_APPLICATION_PLAN.md` |
| Verification evidence | `docs/A12_VERIFICATION_REPORT.md`, `docs/FINAL_ACCEPTANCE_EVIDENCE.md` |
| Research design and evaluation | `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`, `docs/S6_EVALUATION_PROTOCOL.md` |
| E0 | `docs/E0_MODEL_READINESS_REVIEW.md`, `docs/E0_EXECUTION_AND_ROADMAP.md`, `docs/E0_ANNOTATION_WORKFLOW.md` |
| Datasets, storage and privacy | `docs/DATASETS.md`, `docs/S7_AUDIO_STORAGE_AND_PRIVACY_PLAN.md` |

## Rules that hold throughout

- The Tanzil Uthmani display text is never modified (SHA-256 `aa0bf927…`, verified at startup). Matching uses a separate normalized string. Word IDs are `surah:ayah:word`; positions are zero-based within the passage.
- Only a confirmed position moves the highlight. An uncertain result keeps the last confirmed word.
- Microphone audio is processed in memory and never stored or logged. Saving progress is opt-in and stores no audio or Quran text.
- Do not commit datasets, model weights, recordings, annotation files, `reports/` output or `.env`.

## Quran text

Tanzil Quran Text (Uthmani, Version 1.1), Copyright (C) 2007-2026 Tanzil Project (http://tanzil.net), licensed under Creative Commons Attribution 3.0. The text is reproduced verbatim, with its copyright block kept in the source file. Full notice: `docs/SOURCE_METADATA.md`.
