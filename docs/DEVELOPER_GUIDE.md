# Developer Guide

How to set up, run, test and measure Noor-Al-Mushaf on a fresh clone. Written 2026-12-26 for Windows 10/11 and PowerShell. Commands run from the repository root unless a step says otherwise.

## 1. Requirements

| Tool | Version used | Needed for |
|---|---|---|
| Python | 3.11 (`pyproject.toml` requires `>=3.11,<3.12`) | backend, tracking, research code, tests |
| Node.js | 22 or later (tested with 26.15) | frontend |
| Docker Desktop | with Compose | PostgreSQL 17.6, only for saved progress and preferences (A11) and their tests |
| Chrome or Edge | any current | optional browser checks (`backend/tools/`) |

Not needed for the application: PyTorch, Transformers or any model. The `ml` extra in `pyproject.toml` is for Phase 2 and is **not installed** in this project (gate G8).

## 2. Install

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
cd frontend; npm install; cd ..
```

`.env` holds local development values only (database URL with a development password). Never commit it.

## 3. Configuration

| Setting | Where | Meaning |
|---|---|---|
| `APP_ENV` | environment, or `.env` | `development` (default), `test`, or a production-like name. Unknown names are treated as production-like. The scripted provider is **refused** outside `development` and `test` |
| `RECITATION_PROVIDER` | environment | `scripted` (TEST MODE), or `none`. Default: no provider, so starting a recitation returns 503 with a clear message. An unknown ID is an error, never a silent fallback |
| `RECITATION_SCRIPT` | environment | scripted provider script, from `config/scripted/`: `fatiha_in_order` (default), `fatiha_with_mistakes`, `fatiha_mistake_marks`, `juz30_opening`, `juz30_mistake_marks`, and the drills `drill_provider_timeout`, `drill_provider_unavailable` |
| `DATABASE_URL` | environment, or `.env` | PostgreSQL URL (A11). Without a reachable database the reader and recitation still work; saving is unavailable |
| `TEST_DATABASE_URL` | environment | database for the PostgreSQL tests; default `noor_test` on `127.0.0.1:5432`. They never touch `noor_db` |
| `LOG_LEVEL`, `RANDOM_SEED` | environment, or `.env` | as named |
| Session limits, timeouts, chunk size | `config/default.yaml` (`recitation` section) | documented there and in `docs/PHASE1_APPLICATION_PLAN.md` (A6) |

## 4. Run

```powershell
# backend (terminal 1)
$env:RECITATION_PROVIDER = "scripted"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# frontend (terminal 2); Vite forwards /api to 127.0.0.1:8000
cd frontend; npm run dev
```

Open http://127.0.0.1:5173/. At startup the backend loads the Tanzil text and checks its SHA-256; a changed file stops it.

**Database (optional):**

```powershell
docker compose up -d db                                   # PostgreSQL 17.6 on 127.0.0.1:5432 only
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
```

The compose file binds PostgreSQL to `127.0.0.1` only; keep it that way. `docker compose down` keeps the data volume; don't delete the volume unless you mean to erase local data.

**Production build:** `cd frontend; npm run build` writes `frontend/dist/`. It expects `/api` on the same origin.

## 5. Tests and checks

| Check | Command | Last result (2026-12-26) |
|---|---|---|
| Python, all | `.\.venv\Scripts\python.exe -m pytest` | 1,475 passed, 43 skipped (the PostgreSQL tests, with Docker not running) |
| PostgreSQL tests | start the database, then `.\.venv\Scripts\python.exe -m pytest backend/tests/test_storage_postgres.py` | 43 passed against PostgreSQL 17.6 (A12, 2026-12-25) |
| Frontend | `cd frontend; npm test` | 311 passed |
| Type check | `cd frontend; npx tsc --noEmit` | clean |
| Build | `cd frontend; npm run build` | passes |
| Lint | `.\.venv\Scripts\python.exe -m ruff check backend ml` | clean |
| Format | `.\.venv\Scripts\python.exe -m black --check backend ml` | clean except 4 frozen foundation files, which are deliberately left unchanged (`ml/data/quran_parser.py`, `ml/data/quran_words.py`, `ml/tests/test_arabic_text.py`, `ml/tests/test_quran_words.py`) |

The frontend tests use Node's built-in test runner (`node --test`), not Vitest or Jest.

**Research-code tests are synthetic.** Everything under `ml/tests/test_acoustic_*` uses made-up probabilities, labels and bytes. A passing test there says the logic is right; it says nothing about any model's accuracy.

## 6. Measurement and browser tools

Each tool starts **its own** backend on a separate port, so a running development server is not disturbed. Output goes to `reports/`, which is gitignored.

| Tool | What it does |
|---|---|
| `python -m backend.tools.a12_browser_check --browser chrome [--with-storage]` | headless walk-through (40 checks), with a synthetic tone as the microphone; needs the backend and frontend running |
| `python -m backend.tools.a12_failure_drills --browser chrome` | the A10 failure drills M-01 to M-06, automated; it starts and stops backends itself, and its prerequisites are in the module docstring |
| `python -m backend.tools.measure_a12` | backend timings and memory |
| `python -m backend.tools.measure_scripted_pipeline` | scripted pipeline load test (concurrent sessions) |
| `python -m backend.tools.measure_page_load --runs 30 --browser chrome --browser edge` | the SRS page-load target: fresh browser context per run, production build; run `npm run build` first |
| `python -m backend.tools.measure_coverage backend/tests ml/tests` | line coverage of `backend/app` and `ml/tracking` with a standard-library tracer (no coverage package installed) |

Prefix each with `.\.venv\Scripts\python.exe -m` in place of `python -m`.

## 7. Code map

| Path | Contents |
|---|---|
| `backend/app/api/v1/` | REST endpoints (`content.py`, `recitation.py`, `storage.py`), schemas, the A1 contract, structured errors (A2, A6, A10, A11) |
| `backend/app/services/` | Quran content, recitation sessions, audio wire format, provider registry, scripted provider, user storage |
| `backend/app/core/` | configuration, recitation limits, recognition-provider policy |
| `ml/tracking/` | A1 contracts, A4 text aligner, identical-Ayah rules (`D-027`), word tracker |
| `ml/data/` | **frozen** Quran foundation (`quran_parser`, `quran_words`, `quran_passages`), Muaalem adapter and split, D-042 storage helper |
| `ml/preprocessing/arabic_text.py` | **frozen** matching normalization |
| `ml/acoustic/` | Phase 2: letter units (S1), CTC targets (S2), posterior aligner (S3), metrics (S4), evaluation inputs (S5), E0 runner, scoring, annotation, run records, model loader |
| `frontend/src/` | React reader, passage selection, microphone capture, recitation controller, highlighting, settings |
| `frontend/src/shell/` | app shell (sidebar, top bar, mobile drawer and bottom bar, theme switcher), hash routes `#/dashboard`, `#/reader`, `#/live`, `#/tajweed`, `#/progress`, `#/settings`, the pages and the word inspector. `shellModel.ts` derives everything shown from real state |
| `frontend/src/theme/theme.css` | emerald/ivory/gold design tokens, light and dark themes, high contrast; loaded last and maps the existing `--reader-*` variables |
| `config/` | defaults and scripted-provider scripts |

**Frozen files:** don't edit the four foundation modules, the Muaalem adapter and split code, the manifests in `data/processed/`, or the Tanzil source. Their checksums are recorded in `docs/PROJECT_STATE.md`.

## 8. Rules for contributors

- Canonical display text is never generated, normalized or rewritten for display.
- Only `POSITION_AVAILABLE` moves the highlight; every other status keeps the last confirmed word.
- No audio in logs, errors, responses or the database. Microphone audio stays in memory.
- The scripted provider stays labelled TEST MODE, and it is refused in production-like environments.
- Test-reciter data (reciters 1, 5, 8, 24) is never used for development or tuning (`ml/acoustic/run_guard.py` enforces it).
- New decisions go in `docs/DECISIONS.md`; state changes go in `docs/PROJECT_STATE.md`.
- Don't commit datasets, weights, recordings, annotations, `reports/` output or secrets.
