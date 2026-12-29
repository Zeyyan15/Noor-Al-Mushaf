# Noor-Al-Mushaf

Noor-Al-Mushaf follows a selected passage during recitation and provides a Quran reader, listening, revision and reference search. The implementation brief is in [MASTER_PROMPT.md](docs/MASTER_PROMPT.md). The older research plans and evidence below describe earlier development stages.

## On the configured Windows desktop

Double-click **Start-Noor.cmd** in the repository root. Leave the window open while practising. The launcher loads the local Arabic speech model and serves the app and API together on [127.0.0.1:5173](http://127.0.0.1:5173/). Cold startup can take a minute. Press Ctrl+C in the server window to stop. Use the same browser profile and address to retrieve saved work.

- **Live Recitation** supports Al-Fatiha and Juz 30. Select a passage and start reciting. Allow microphone access when prompted. Interim letters are the recognizer's latest estimate. Only confirmed positions move the highlight. Pause or stop to finish processing the last audio. The Arabic checkpoint is a general speech model. It can insert, miss or misread words, especially at boundaries.
- **Quran Reader and Recitation Library** cover 114 Surahs. Play Alafasy or Husary by ayah via EveryAyah, adjust speed, repeat, and choose an end ayah. The reciter is also used for the reference on the live screen. An optional local Muaalem archive is separate from this player and the speech checkpoint.
- **Memorization** lets you hide and reveal the text. Enable saving in Settings to save a revision card. Self-rated recall schedules reviews after 1, 3, 7, 14 and 30 days. Practise again resets the interval. Use Settings to manage storage. Session history is in memory for the visit. Confirmed reading positions, revision and display preferences use the database.
- **Quran & Hadith** searches local Tanzil Uthmani text by Arabic phrase or reference. English translations use [Quran JSON](https://github.com/risan/quran-json). English Hadith number and keyword searches use [Hadith API](https://github.com/fawazahmed0/hadith-api) with edition-specific numbering. Check the source link for context.
- **Urdu voice controls** in the practice player listen for one command using browser speech recognition (ur-PK). This can send audio to the browser provider. Typed commands are available without microphone access. Voice recognition depends on the browser, network and locale support.
- **Tajweed Feedback** offers reference listening, temporary record-and-compare and self-review. Automatic grading is disabled pending qualified validation. The take clears on discard, passage change or leaving the page.

Arabic reading, Arabic search, local ASR and SQLite work offline after setup. EveryAyah playback, English searches and optional online Surah labels require network access. Without optional labels the reader can navigate by number. Live microphone audio goes only to the loopback server and is not saved by the app. The anonymous token stays in the browser. Clearing browser storage can disconnect it from saved data. SQLite defaults to `data/local/noor.sqlite3` with 90 days of inactivity retention. Set DATABASE_URL for an alternate database and apply Alembic migrations before using PostgreSQL.

## Fresh Windows setup

The repository specifies Python 3.11 and Node.js 22 or later. The existing desktop environment uses a local Python 3.12 runtime and locally available compatible libraries. For a fresh checkout use the project versions.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"
Set-Location frontend
npm install
npm run build
Set-Location ..
.\.venv\Scripts\python.exe -m scripts.model_setup
```

Open [the local installer](http://127.0.0.1:5188/) and choose Install missing files. The model is [jonatasgrosman/wav2vec2-large-xlsr-53-arabic](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-arabic) at revision `ae71c69fe9d7915f59ead525811e2e2b27e925b7`. Setup verifies the 1.26 GB safetensors weight against the registered digest. The Alafasy 1:1 diagnostic sample and Tanzil name metadata are optional. Stop the installer with Ctrl+C, then run Start-Noor.cmd. The launcher uses venv if present, otherwise .venv. The app refuses scripted recognition. Keep weights and audio out of Git.

## Checks

From the root, with the Python environment activated and server running, run `python -m scripts.check_recitation --repeat 4` to replay the reference sample at its original pace. This measures first nonempty interim output and response delay from chunk readiness, excluding browser paint and microphone hardware. Repetitions of one recording cannot establish the SRS 85% held-out accuracy or 2.5 s end-to-end p95 requirements. For storage, search and stream boundaries run `python -m unittest backend.tests.test_study_local`. For frontend tests run `npm test` inside frontend. The broader backend suite uses pytest.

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
