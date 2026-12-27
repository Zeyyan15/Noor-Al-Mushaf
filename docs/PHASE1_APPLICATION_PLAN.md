# Implementation Phase 1: Functional Live Quran Highlighting Application

Status: **PLAN, approved 2026-12-18 (`D-031`).** **A1 (architecture and contracts) is COMPLETE**, approved 2026-12-18 with corrections (`D-033`). The binding contracts are in `docs/PHASE1_ARCHITECTURE.md`. **A2 (Quran content API) is COMPLETE** (2026-12-18): API-10 and API-01 are implemented over the frozen foundation. **A3 (text display and passage selection) is IMPLEMENTED** (2026-12-18) and awaiting review: the reader loads the Surah list and the Al-Fatiha or Juz 30 passage from the A2 API and renders the canonical text verbatim, with word spans keyed by `word_id` and `passage_word_index`. **A4 (aligner and tracker logic) is IMPLEMENTED** (2026-12-22) and awaiting review: `TextTokenAligner` and `PassageWordTracker` in `ml/tracking/`, tested on scripted token streams only. **A5 (microphone capture) is IMPLEMENTED** (2026-12-22) and awaiting review: `frontend/src/audio/` captures the microphone after an explicit Start, converts to 16 kHz mono signed 16-bit big-endian L16 and cuts 0.5 s chunks, which are counted and dropped (nothing is sent until A6). Pause releases the microphone completely, and Resume reacquires it and continues the same session (user decision, 2026-12-22). A real-microphone walk-through is still needed. **A6 (session and audio API) is IMPLEMENTED** (2026-12-24) and awaiting review: API-02/03/04/05/11/12 run in memory with documented limits, and the frontend sends A5 chunks to them in one ordered queue. No recognition provider is configured, so the real app answers session creation with 503 `PROVIDER_UNAVAILABLE` until A7; the processing path is tested with test-only provider doubles (§6.1). **A7 (scripted provider and end-to-end tests) is IMPLEMENTED** (2026-12-24) and awaiting review: a development/test-only `ScriptedProvider` replays prepared word tokens through the real A6 pipeline and the real A4 aligner and tracker; it is selected only explicitly (`RECITATION_PROVIDER=scripted`) and refused at startup in staging and production (§6.2). It is not speech recognition. **A8 (live highlighting UI) is IMPLEMENTED** (2026-12-24) and awaiting review: the reader highlights the server-confirmed word by passage position and word ID, keeps it for every non-`POSITION_AVAILABLE` status and deactivates it when the session ends (§6.3). The user reported on 2026-12-25 that live highlighting, Pause, Resume and Stop work in the browser. A single-Surah selector was then added (§6.4). **A9 (temporary recognition provider) is BLOCKED** (2026-12-25): no candidate has the required permission evidence or the user's approval (§6.5).

**Naming.** "Implementation Phase 1" and "Implementation Phase 2" are the two delivery phases defined by `D-031`. They are **not** the historical foundation phases:
- "Phase 0": infrastructure scaffold;
- "Phase 1": Quran text foundation, frozen;
- "Phase 2": audio sourcing.

Those names are kept unchanged in older documents and in `DECISIONS.md`.

---

## 1. Goal and scope

**Goal:** a working web application in which a user:
1. selects a Quran passage;
2. grants microphone access;
3. recites the passage;
4. sees the current word highlighted live.

When the system is not sure, it says so (`UNCERTAIN`) and keeps the last valid highlight (`D-006`).

**Recognition in this phase is temporary.** It sits behind a replaceable `RecognitionProvider` interface (§3). The trained acoustic model comes in Implementation Phase 2, which is planned in `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`.

### 1.1 In scope (SRS requirements)

| SRS | Requirement | Milestones |
|---|---|---|
| FR-01 | Capture recitation audio | A5 |
| FR-02 | Process recitation audio | A5, A6 |
| FR-03 | Identify recitation position | A4, A9 |
| FR-04 | Display Quranic text | A2, A3 |
| FR-05 | Highlight recited text | A8 |
| FR-06 | Update highlighting during recitation | A8 |
| FR-11 | Save reading position | A11 |
| FR-12 | Resume previous session | A11 |
| FR-16 | Adjust text size and contrast | A11 |
| FR-18 | Manage user preferences | A11 |
| FR-19 | View reading history and progress | A11 |
| FR-20 | Load and execute AI models / inference components | A1, A7, A9 |
| FR-21 | Maintain Quranic content resources | A2 |
| FR-22 | Record evaluation metrics | A12 |
| Non-functional | latency (p95 ≤ 2.5 s), reliability, availability and recovery, usability, interface load time, HTTPS security, privacy, browser compatibility, maintainability, data integrity | A5–A12 |

### 1.2 Deferred: outside the current implementation scope (`D-031`)

These requirements are **kept unchanged in the SRS**. They are not implemented in Implementation Phase 1:

| SRS | Requirement | Reason |
|---|---|---|
| FR-09, FR-10, FR-13 | Quran audio playback, playback control, memorisation practice | need recitation audio with documented rights |
| FR-14, FR-15 | Quranic and Hadith information retrieval | need approved, sourced knowledge bases |
| FR-17 | Urdu voice commands | optional supplementary scope |
| FR-07, FR-08 | Pronunciation and Tajweed feedback | gated by `D-007` (qualified validation required) |

### 1.3 Fixed constraints carried into this phase

- **Quran text integrity.** Canonical Tanzil Uthmani v1.1 stays immutable (checksum-verified). Display text is never rebuilt from normalised text (`D-011`). Passages are built only through the frozen `ml.data.quran_passages.assemble_passage`.
- **Positions and scope.** Word IDs are stable (`surah:ayah:word`) and passage positions are zero-based (`D-005`, `D-015`, `D-016`). The MVP passage scope is Al-Fatiha + Juz 30 (`D-003`). Sessions are anonymous (`D-004`).
- **Uncertainty.** An uncertain position keeps the last valid highlight (`D-006`). The strict identical-Ayah policy applies (`D-027`, with its 2026-12-17 clarification).
- **No Tajweed claims** (`D-007`).
- **Audio privacy** (SRS privacy requirement and §4.6):
  - the microphone needs permission;
  - audio is processed in memory for tracking only;
  - it is never written to disk, the database or logs, and never sent to a third party;
  - buffers are discarded when the session ends.

  Any other retention needs explicit consent and a defined retention policy. **Browser speech recognition that sends audio to a third party is not used** unless the privacy requirements are explicitly resolved by a separate decision.
- **Final targets, not Phase 1 claims:**
  - ≥ 85% of test segments aligned to the correct reference segment (the SRS recognition-accuracy requirement);
  - p95 end-to-end chunk latency ≤ 2.5 s (`D-026`).

  Implementation Phase 1 measures pipeline latency with whatever provider is active, labelled with that provider. It makes **no accuracy claim**.
- **API style.** REST is the initial API approach (SRS §5.3). WebSockets are not introduced without a separate decision.
- **Licences.** No dataset or model is downloaded or used without documented permission (`D-029`). The Quran-Lab Zipformer is excluded (`D-030`).

---

## 2. Architecture

The modular monolith (`D-001`): one FastAPI backend that imports the `ml` package, one React frontend, and PostgreSQL.

```
Browser (React)                                   Backend (FastAPI)
───────────────                                   ─────────────────
Passage selection ──GET /api/v1/passages──────►  ContentService ──► ml.data (frozen Tanzil, passages)
Mic capture → resample 16 kHz mono → chunk ───POST …/audio──►  AudioValidator
                                                     │
                                                     ▼
                                           RecognitionProvider   (replaceable: scripted | temporary | trained)
                                                     │ RecognitionResult
                                                     ▼
                                           PassageAligner         (text-token aligner now; posterior aligner in Impl. Phase 2)
                                                     │ AlignmentHypotheses
                                                     ▼
                                           WordTracker            (uncertainty policy, D-006, D-027)
                                                     │ TrackingUpdate
Highlight / status UI ◄──────── JSON ────────────────┘
Progress, preferences ──REST──► ProgressService ──► PostgreSQL (no audio stored)
```

**Dependency rules:**
- `PassageAligner` and `WordTracker` depend only on `RecognitionResult` and the passage, never on a specific model, library or unit set.
- The frontend depends only on the REST contract (§5) and the status vocabulary (§4). It never sees model internals.
- Providers are chosen by configuration. Swapping one is a configuration change plus that provider's conformance tests (§8.2).

---

## 3. Interface contracts

**Binding definitions:** `docs/PHASE1_ARCHITECTURE.md` and the A1 code it lists (approved, `D-033`). This section is a summary; where they differ, the architecture document governs.

### 3.1 `AudioChunk` (validated input to a provider)

| Field | Type | Notes |
|---|---|---|
| `session_id` | UUID | |
| `sequence_number` | int ≥ 0 | strictly increasing per session; gaps and duplicates are rejected |
| `sample_rate_hz` | int | must be 16000 |
| `channels` | int | must be 1 |
| `samples` | PCM 16-bit little-endian, mono, in memory | sent on the wire as `Content-Type: audio/L16;rate=16000;channels=1` (RFC 2586, big-endian) and converted once by the backend (`D-033`); duration limits set in A6 (initial target around 0.5 s per chunk, per the working budget in `D-026`; A6 limits: §6.1) |
| `stream_start_ms` | int | offset of the first sample within the session's audio stream |
| `capture_start_ts` | client timestamp | `t_c0` for the `D-026` latency metric |

### 3.2 `RecognitionProvider`

| Member | Contract |
|---|---|
| `provider_id`, `version` | stable identifiers, logged with every result |
| `provider_kind` | `SCRIPTED`, `TEMPORARY_BASELINE` or `TRAINED_ACOUSTIC` (§3.5) |
| `licence_ref` | for a real model: reference to its entry in the model-licence register (`ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §3.5); `null` only for `SCRIPTED` |
| `capabilities` | `emits_tokens`, `emits_token_timing`, `emits_confidence`, `emits_frame_posteriors`, `unit_type` (`char`, `word`, `phoneme` or `subword`), `unit_inventory_id` |
| `load()` | loads resources. On failure it raises `ProviderUnavailable`, which is never swallowed (SRS BR-20) |
| `health()` | reports ready or unavailable |
| `open_stream(session_id)` → handle | per-session state, if the provider needs it |
| `process(handle, AudioChunk)` → `RecognitionResult` | must not block beyond a configured timeout; a timeout gives a `RecognitionResult` with `status = ERROR` |
| `close_stream(handle)` | releases state **and discards all audio held** |

A provider receives **no reference text**. Constraining the output to the selected passage is the aligner's job, and that keeps providers model-agnostic and interchangeable.

### 3.3 `RecognitionResult`

| Field | Type | Required | Notes |
|---|---|---|---|
| `provider_id`, `provider_kind`, `version` | — | yes | |
| `sequence_number` | int | yes | the chunk this result answers |
| `status` | `OK`, `NO_SPEECH`, `INVALID_AUDIO` or `ERROR` | yes | `ERROR` and `INVALID_AUDIO` carry `error_code` and a safe `message` |
| `tokens` | list of `Token` | yes (may be empty) | text or token output |
| `Token.text` | string | yes | raw provider output; normalised only by the aligner, with frozen `normalize_arabic_text` (`D-011`) |
| `Token.unit_type` | `char`, `word`, `phoneme` or `subword` | yes | |
| `Token.start_ms`, `Token.end_ms` | int | optional | stream-relative timing |
| `Token.confidence` | float in [0, 1] | optional | provider-native, **not calibrated** |
| `stable_until_ms` | int | optional | tokens ending before this time will not be revised |
| `frame_posteriors` | object | optional | for CTC integration in Implementation Phase 2 (below) |
| `timings` | `{inference_ms}` | yes | used in the `D-026` latency breakdown |

`frame_posteriors` fields:
- `frame_shift_ms`;
- `start_ms`;
- `unit_inventory` (ordered labels);
- `blank_index`;
- `log_probs`: a T × V array of float32.

When present, the posterior aligner (design §4.3–4.4) can use it. When absent, the text-token aligner is used. Both paths are kept.

### 3.4 `PassageAligner` and `WordTracker`

- **`PassageAligner.update(passage, RecognitionResult)` → `AlignmentHypotheses`.**
  - Each candidate carries: `end_position` (zero-based passage position; also `start_position`, `skipped_positions`, `restart_from_position`), `score`, `margin_to_runner_up`, `evidence` (`following_ayah`, `same_breath_preceding`, `continuous`, …), and `covered_word_indices`.
  - The aligner uses a search window and the candidate rules of design §4.3–4.4 and §1.4.
  - Two implementations are planned:
    - `TextTokenAligner` (Implementation Phase 1): local edit-distance alignment over normalised letters, the approach-E/E1-abl family;
    - `PosteriorAligner` (Implementation Phase 2): constrained CTC alignment.
- **`WordTracker.update(AlignmentHypotheses, audio_activity)` → `TrackingUpdate`.** It applies:
  - the confidence threshold and margin;
  - `D-006` (keep the last valid highlight);
  - `D-027` (identical Ayahs: never confirmed from continuity alone; `UNCERTAIN` until the following Ayah, or independently matched same-breath preceding words, give sufficient evidence; never shown and then corrected);
  - restart and skip handling;
  - waiting (no speech) and off-passage detection;
  - the deliberate user pause (`pause()`/`resume()`, API-11/12), after which the aligner gets a pause boundary so no same-breath evidence crosses it.

`TrackingUpdate` fields:
- `status` (§4);
- `uncertainty_reason` (required with `UNCERTAIN`);
- `position` (zero-based index, or `null`) and `word_id` (from the frozen passage map, or `null`);
- `last_valid_position`, `last_valid_word_id`;
- `score` (uncalibrated in Implementation Phase 1, labelled so);
- `events` (`restart`, `skip_detected`, `late_resolution`, …);
- `provider_kind`;
- `timings` (§5.4).

### 3.5 The three kinds of recognition (strict distinction)

| Kind | `provider_kind` | Purpose | Allowed where | Shown to users as | Claims allowed |
|---|---|---|---|---|---|
| **Scripted** | `SCRIPTED` | replays predefined token streams (e.g. from a test fixture) to drive the pipeline deterministically | **automated tests and local development only.** The backend refuses to start with it when `APP_ENV` is `production` or `staging` | never as recognition. In development the UI shows a persistent "TEST MODE: scripted input, not speech recognition" banner | none about recognition |
| **Temporary baseline** | `TEMPORARY_BASELINE` | a real model used so the application works end to end before the trained model exists | development and demonstrations, once its licence entry is recorded and approved (A9) | "Temporary recognition baseline: not validated; positions may be wrong" | pipeline functionality and measured latency for that provider; **no accuracy claim**, and no claim of meeting the 85% or 2.5 s final targets |
| **Final trained acoustic model** | `TRAINED_ACOUSTIC` | the model selected through E0–E4 in Implementation Phase 2 | after Implementation Phase 2 validation | the normal tracking experience | only claims backed by the Implementation Phase 2 evaluation protocol |

---

## 4. Shared status vocabulary

One application status vocabulary is used by the tracker, the API and the UI (`D-033`; details in `docs/PHASE1_ARCHITECTURE.md` §4). Only `POSITION_AVAILABLE` may advance the confirmed highlight; every other status retains the last valid highlight (`D-006`).

| Status | Meaning | Position field | UI behaviour | Reported with |
|---|---|---|---|---|
| `WAITING` | waiting for audio or for an operation to proceed (session start, after resume, no recitation speech in the newest audio) | `null` | keep highlight; "waiting for recitation" indicator | API-03 200; session `latest_status` |
| `POSITION_AVAILABLE` | a confirmed position that passed confidence, margin and all `D-027` checks | set | highlight moves to `position` | API-03 200 |
| `UNCERTAIN` | evidence insufficient, or an identical-Ayah ambiguity is unresolved | `null` | **keep last valid highlight**; neutral "uncertain" indicator | API-03 200 |
| `OFF_PASSAGE` | sustained speech that does not match the selected passage | `null` | keep highlight; "not matching the selected passage" message | API-03 200 |
| `PAUSED` | the user deliberately paused recitation (API-11); never inferred from silence | `null` | keep highlight; "paused" indicator with resume | session `latest_status` |
| `INVALID_AUDIO` | chunk content or format unusable | `null` | keep highlight; retry guidance | API-03 HTTP 400/415/422, `ErrorBody.recitation` |
| `PROCESSING_ERROR` | preprocessing, provider, alignment or tracker failure, including `PROVIDER_UNAVAILABLE` (BR-20) | `null` | keep highlight; clear error with retry or return option | API-03 HTTP 500/503, `ErrorBody.recitation` |

HTTP 200 is used only for a successfully processed chunk. A failed chunk is an HTTP error whose body carries the application status, so success is never reported when processing failed.

`UNPROCESSED` (SRS) is the local initial value of one processing call and is never returned.

The session state is separate: `CREATED`, `ACTIVE`, `ENDED`, `EXPIRED`.

---

## 5. REST API contracts (initial; REST only)

These reconcile SRS §5.3 with this plan. The paths are binding (A1 approved, `D-033`; full contract and HTTP mapping in `docs/PHASE1_ARCHITECTURE.md` §4–§5; OpenAPI draft `docs/api/openapi-v1-draft.json`). All bodies are JSON unless stated. Errors use one shape: `{error_code, message, details?, recitation?}`, and messages never include raw audio or personal data.

| ID | Method and path | Purpose | Request | Success | Errors |
|---|---|---|---|---|---|
| API-00 | `GET /health` | liveness (exists) | — | 200 | — |
| API-10 | `GET /api/v1/surahs` | Surah list with an MVP-scope flag | — | 200 | 500 |
| API-01 | `GET /api/v1/passages/{passage_id}` | assembled passage; `passage_id` = `S:A-S:A` (e.g. `1:1-1:7`) | path | 200: canonical display text, words with `passage_word_index`, `word_id`, Ayah boundaries | 404, 422 (invalid range / continuity, `D-016`), 500 |
| API-02 | `POST /api/v1/recitation/sessions` | create a session | `{passage_id}` | 201: `{session_id, passage_id, provider:{id, kind, label}, state}` | 404, 422, 503 (provider unavailable) |
| API-03 | `POST /api/v1/recitation/sessions/{session_id}/audio` | submit one chunk | body: raw samples with `Content-Type: audio/L16;rate=16000;channels=1`; headers `X-Sequence-Number`, `X-Stream-Start-Ms`, optional `X-Capture-Start-Ts` | 200: `TrackingUpdate`, only for a processed chunk | 400 (headers, malformed audio), 404, 409 (inactive or paused session, out-of-order or duplicate sequence), 413, 415 (unsupported audio format), 422 (empty or unusable audio), 500 (unexpected processing failure), 503 (provider unavailable or timed out) |
| API-04 | `GET /api/v1/recitation/sessions/{session_id}` | session state and last valid position | — | 200 | 404 |
| API-05 | `POST /api/v1/recitation/sessions/{session_id}/end` | end the session and discard audio state | — | 200 | 404 |
| API-11 | `POST /api/v1/recitation/sessions/{session_id}/pause` | deliberate user pause (status `PAUSED`) | — | 200 | 404, 409 |
| API-12 | `POST /api/v1/recitation/sessions/{session_id}/resume` | resume after a pause (status `WAITING`) | — | 200 | 404, 409 |
| API-06 | `POST /api/v1/recitation/sessions/{session_id}/progress` | save the session's own server-confirmed position (A11) | `{passage_id, last_valid_position}` + bearer token | 200 | 401, 404, 409, 422, 503 |
| API-07 | `GET /api/v1/reading-progress` | saved positions for this anonymous client (A11) | bearer token | 200 (may be empty) | 401, 503 |
| API-08 | `GET /api/v1/reading-history` | history entries | pagination | **not built** (`D-038` (11)) | |
| API-09 | `GET /api/v1/preferences` | text size and contrast (FR-16, FR-18; A11) | bearer token | 200 | 401, 503 |
| API-13 | `PUT /api/v1/preferences` | save text size and contrast (A11) | `{text_size, contrast}` | 200 | 401, 422, 503 |
| API-14 | `DELETE /api/v1/reading-progress` | delete saved positions only (A11) | bearer token | 200 | 401, 503 |
| API-15 | `POST /api/v1/anonymous-clients` | opt in; returns the token once (A11) | none | 201 | 503 |
| API-16 | `GET /api/v1/anonymous-clients/me` | saving state and retention (A11) | bearer token | 200 | 401, 503 |
| API-17 | `PATCH /api/v1/anonymous-clients/me` | pause or resume saving; data kept (A11) | `{progress_enabled}` | 200 | 401, 422, 503 |
| API-18 | `DELETE /api/v1/anonymous-clients/me` | turn off and delete everything; token invalidated (A11) | bearer token | 200 | 401, 503 |

Rules:
- The backend never stores the audio body. It is decoded into memory, processed and discarded.
- `/api/v1/audio/{passage_id}` (SRS, FR-09) is **deferred** with playback.
- Anonymous identity (`D-004`): **decided in A11 by `D-038`**. A random 256-bit token is created by the server only after explicit opt-in, kept in the browser's local storage, sent only as `Authorization: Bearer`, and stored on the server only as its SHA-256 hash. Data is deleted after 90 days without use.
- HTTPS is required for any hosted deployment. Plain HTTP is allowed only in local development.

### 5.4 Latency instrumentation (`D-026`)

Every `TrackingUpdate` carries:
- server-clock durations measured from receipt `t_r`: `inference_ms` (`t_m − t_r`), `alignment_ms` (`t_al − t_m`), `server_total_ms` (`t_s − t_r`);
- the echoed `t_c0` (client capture start, client clock).

The frontend records `t_send`, `t_resp` and `t_ui` on its own monotonic clock, so `D-026`'s end-to-end figure `t_ui − t_c0` is computed on one clock. Client and server timestamps are never subtracted from each other (`D-033`). Metrics are computed by the evaluation tools (FR-22) and **always tagged with `provider_kind` and `provider_id`**.

---

## 6. Milestones A1–A12 (dependency order)

| # | Milestone | Depends on | Deliverables | Acceptance criteria | SRS |
|---|---|---|---|---|---|
| **A1** ✅ done 2026-12-18 (`D-033`) | Architecture and contracts | — | Python types and protocols for §3; the status enum (§4); an OpenAPI draft for §5; a configuration schema for provider selection; an architecture note | Contracts reviewed and approved; type-checks pass; no model dependency in aligner or tracker types; the scripted provider cannot be configured for production (test) | FR-20, maintainability |
| **A2** ✅ done 2026-12-18 | Quran content API | A1 | API-10, API-01 backed by frozen `ml.data` | Every MVP passage returned by the API matches Tanzil text and order exactly (data-integrity test); invalid ranges give 422 under `D-016`; frozen files unchanged | FR-04, FR-21, data integrity |
| **A3** 🟡 implemented 2026-12-18, awaiting review | Text display and passage selection | A2 | Surah/Ayah selection in MVP scope, passage view with stable word spans keyed by `passage_word_index` | Rendered text equals the API text (no client-side text changes): **met**, tested on fixtures and on the real Al-Fatiha and Juz 30 responses. Selection works without assistance in a usability walk-through: **done by the user** (checks 1–8 passed, check 8 by viewport emulation; recorded as A3-7 and A3-8 in `docs/A12_MANUAL_VERIFICATION.md`). Physical touch-screen check and the F-M1 decision: pending. Scope as built: the two MVP passages plus single-Surah selection (§6.4, added 2026-12-25); Ayah-range selection is not built | FR-04, usability |
| **A4** 🟡 implemented 2026-12-22, awaiting review | Aligner and tracker logic | A1 | `TextTokenAligner`, `WordTracker` with configurable thresholds | Unit tests on scripted token streams cover: normal progress, restarts, skips, substitutions, pauses, off-passage speech, `D-006`, and **all four identical-Ayah pairs** (83:9/83:20, 83:23/83:35, 84:2/84:5, 109:3/109:5) with the `D-027` test cases; zero premature confirmations: **met** (262 A4 tests; thresholds untuned; scripted input only, no recognition claim). Since 2026-12-22 the `D-027` tests cover all **six** pairs, adding 79:33/80:32 and 82:13/83:22 (`D-027` extension) | FR-03, FR-05, BR-06 |
| **A5** 🟡 implemented 2026-12-22, awaiting review | Microphone capture | A1, A3 | Permission flow, capture, resample to 16 kHz mono, chunking at about 0.5 s, client buffering | Denied or unavailable mic gives a clear message and retry (FR-01): **met** (tested with mocked browser APIs); no audio persisted client-side: **met** (in-memory only; backend guard test scans the audio module); chunk format matches §3.1: **met** (8,000-sample big-endian L16 chunks, stream offsets, client capture timestamps). Pause releases the microphone, AudioContext and processing node; Resume reacquires the microphone with a fresh graph and keeps chunk numbering and position; a failed resume stays paused with a clear error: **met** (tested). Real-browser, real-microphone check: **not yet done**, needs a person | FR-01, FR-02, privacy, compatibility |
| **A6** 🟡 implemented 2026-12-24, awaiting review | Session and audio API | A1, A4 | API-02 to API-05, API-11/12; validation; in-memory only processing; frontend sending (§6.1) | Invalid, empty, oversized or out-of-order chunks give the documented HTTP errors (`D-033` mapping): **met** (tested for every check step); HTTP 200 never reports a failed chunk: **met** (schema plus tests); logs contain no audio: **met** (runtime log and response scan plus static scan); audio state discarded at session end: **met** (provider stream closed, aligner and tracker dropped; sessions hold no bytes, tested). Not yet run with a real provider (none exists before A7) | FR-02, reliability, security |
| **A7** 🟡 implemented 2026-12-24, awaiting review | Scripted provider and end-to-end test path | A4, A6 | `ScriptedProvider`, scripts in `config/scripted/`, end-to-end tests, timing tool (§6.2) | Full pipeline runs in automated tests: **met** (HTTP → wire conversion → scripted provider → A4 aligner → A4 tracker → `TrackingUpdate`, incl. all six `D-027` pairs); production configuration refuses `SCRIPTED`: **met** (config check, provider constructor and startup; a production Uvicorn start exits); development UI shows the TEST MODE banner: **met** (panel banner from the server's provider kind and fixed disclosure label). Not run with a real microphone in a browser yet | FR-20 |
| **A8** 🟡 implemented 2026-12-24, awaiting review | Live highlighting UI | A3, A6, A7 | Highlight, status indicators (§4), last-valid behaviour (§6.3) | With scripted input: the highlight never moves on `WAITING`, `UNCERTAIN`, `PAUSED`, `OFF_PASSAGE` or error responses: **met** (controller and reader tests; the reader only shows the controller's confirmed word); identical-Ayah cases stay `UNCERTAIN` until resolved: **met** (the server decides this; the A7 end-to-end tests cover all six `D-027` pairs and the browser never confirms a position itself). Not yet checked by hand in a browser | FR-05, FR-06 |
| **A9** ⛔ BLOCKED 2026-12-25 (licensing gate, §6.5) | Temporary recognition provider | A7, a licence entry | One `TEMPORARY_BASELINE` provider | Its licence is reviewed and recorded **before download** (`D-029` levels); approved by the user; runs locally without third-party audio transmission; load or inference failure gives `PROCESSING_ERROR`/`PROVIDER_UNAVAILABLE` (BR-20); UI label shown; passes the provider conformance suite | FR-20, FR-03 |
| **A10** ✅ approved by the user 2026-12-25 (manual M-01 to M-06 pending) | Error handling and recovery | A6, A8, A9 (A9 blocked: done with the scripted provider) | Documented failure-test set (`docs/A10_FAILURE_TESTS.md`, §6.6) | ≥ 95% of the defined invalid-input and recoverable-failure tests handled without a crash: **met in automated tests** (all 45 catalogue IDs pass, synthetic input); ≥ 9 of 10 simulated recoverable failures show a clear message and allow retry: **met in automated tests** (11 of 11). Manual browser procedure (M-01 to M-06): **not yet performed** | reliability, availability |
| **A11** ✅ approved by the user 2026-12-25 (manual A11-1 to A11-8 pending) | Progress, history, preferences | A6, A8 | PostgreSQL schema and API-06, 07, 09, 13–18; anonymous storage policy decided (`D-038`, `D-039`) | Only valid positions are saved (BR-12); resume opens the saved passage and position; display settings never alter the text (BR-16). The reading-history screen (FR-19, API-08) is **out of A11 by `D-038` (11)** | FR-11, FR-12, FR-16, FR-18 (FR-19 deferred) |
| **A12** 🟡 automated verification done 2026-12-25; manual checks pending | Implementation Phase 1 verification | all | Test reports and recorded metrics | Integrity, compatibility (Chrome, Edge, Firefox, Safari), usability (≥ 80% task completion, consented participants), interface load time, HTTPS check for any hosted build, and pipeline latency per `D-026` reported **per provider**; report states clearly that the accuracy target is **not** evaluated in Implementation Phase 1 | FR-22, non-functional requirements |

### 6.1 A6 implementation notes (2026-12-24)

**Files.** Backend: `backend/app/api/v1/recitation.py` (router), `backend/app/services/recitation_sessions.py` (sessions and the chunk pipeline), `backend/app/services/audio_wire.py` (the single big-endian to little-endian conversion), `backend/app/services/provider_registry.py` (empty registry), `backend/app/core/recitation_config.py` (limits); additive changes to `errors.py`, `main.py` (router mounted, sessions closed at shutdown), `quran_content.py` (`get_assembled_passage()`, same checks as A2) and `config/default.yaml`. Frontend: `src/api/recitationClient.ts`, `src/recitation/` (controller, panel, styles); `App.tsx` and an additive `onPassageChange` prop on `QuranReader`.

**Session lifecycle.** API-02 validates the passage (A2 errors), then needs a configured provider (else 503). A session starts `CREATED`, becomes `ACTIVE` with its first accepted chunk, and ends `ENDED` (API-05) or `EXPIRED` (inactivity, age, chunk limit, or an unforeseen failure). A pause is the tracking status `PAUSED` inside a live session (API-11), and API-12 sets the `D-027` pause boundary. Pause and resume are idempotent, and so is end. Session IDs are random UUID4s; a malformed ID is 404 `SESSION_NOT_FOUND`. Ended and expired sessions are remembered without audio for 10 minutes (at most 256) so late requests get 409, then forgotten (404).

**Chunk check order.** As in architecture §4: 1 session (404), 2 ended/expired/paused (409), 3 headers (400), 4 `Content-Type` (415), 5 size by `Content-Length` and while reading the body (413), 6 sequence (409 `DUPLICATE_SEQUENCE`/`SEQUENCE_GAP` with `details.expected_sequence_number`). Steps 1–6 do not consume the number. A6 adds one check after step 6: `X-Stream-Start-Ms` must not overlap the previous chunk (400 `INVALID_HEADER`, not consumed). Steps 7–12 consume the number and failures carry `recitation`: 7 odd length (400), 8 empty or provider-unusable (422), 9 provider unavailable or timed out (503), 10 provider error, preprocessing, aligner or tracker failure (500), 11 `NO_SPEECH` → 200 `WAITING`, 12 `OK` → 200 tracker status. The body is converted from big-endian to little-endian exactly once, in `audio_wire.py`.

**Limits (`config/default.yaml`, chosen in A6).**

| Limit | Value | Reason |
|---|---|---|
| Provider call timeout | 2,000 ms | inside the `D-026` 2.5 s p95 budget, leaving time for buffering, alignment and the UI |
| Largest chunk | 16,000 samples (1.0 s) = 32,000 bytes body | twice the normal 0.5 s chunk; the request body limit is the same |
| Chunks per session | 7,200 | about 60 minutes of 0.5 s chunks, far beyond Al-Fatiha or Juz 30 practice |
| Session age | 7,200 s | hard cap, pauses included |
| Inactivity timeout | 600 s | no audio, pause or resume for 10 minutes; also bounds a forgotten pause |
| Concurrent live sessions | 8 | each holds a provider stream on a laptop-class prototype server |

**Privacy.** Audio exists only as local variables of one request: sessions keep counters and the tracker's text-level state, never bytes. Nothing is written to disk or a database or sent anywhere but the in-process provider. Logs carry only error-code and exception-class names, and error messages are fixed strings (never provider text). Ending, expiring or failing a session closes its provider stream and drops the aligner and tracker; server shutdown closes all sessions. Tests check logs, responses, disk writes, socket use and session state at runtime, and static scans cover the backend modules and the frontend sending code.

**Frontend.** Start creates the session first and opens the microphone only after a 201, so with no provider the microphone is never opened and a clear message is shown. Chunks, pause, resume and end go through one ordered queue: the partial chunk is sent before API-11, API-12 is sent before any new chunk, and the final chunk before API-05. A chunk counts as *confirmed* only on the server's 200 for exactly that chunk; *rejected* when the server consumed it with an error; *not confirmed* when no answer will come. A request with no answer is retried (250 ms, 1 s); a retry answered `DUPLICATE_SEQUENCE` proves an earlier attempt arrived. Lasting connection loss, an expired or unknown session (server restart), out-of-order answers, unreadable answers, or more than 20 chunks (10 s) waiting stop sending, release the microphone and say so. Changing the passage ends the session. The A5 microphone check stays available, collapsed, as a local-only check.

**Contract notes for review (no contract was changed).**
- **Decided `D-034` (2026-12-24).** Architecture §4 step 10 lists `INTERNAL_ERROR` "+ `recitation`", but the A1 `ErrorBody` schema allows `recitation` only with `INVALID_AUDIO` or `PROCESSING_ERROR` codes. A6 keeps the schema: an unforeseen failure returns 500 `INTERNAL_ERROR` without `recitation` **and closes the session** (resources released); the frontend counts the chunk as not confirmed, stops and asks for a new session. Known failures use their own stage codes and keep `recitation`.
- **Decided `D-035` (2026-12-24).** There is no "server busy" error code. When 8 sessions are live, API-02 answers 503 `PROVIDER_UNAVAILABLE` with `details.reason` `SESSION_CAPACITY` and the message "The server is busy: all recitation sessions are in use. Please try again in a few minutes."; the other 503 causes carry `PROVIDER_NOT_CONFIGURED` or `PROVIDER_NOT_READY`. The frontend shows "server busy, try again later" for capacity and does not claim recognition is unavailable. Limitation: the code alone cannot tell the causes apart; a dedicated code would be a contract change.
- A malformed `passage_id` in API-02 is rejected by the A1 request schema as 422 `VALIDATION_ERROR` (API-01 reports it as `INVALID_PASSAGE_ID`; both are 422).
- The error-body serialiser now keeps the required `null` fields inside `recitation` (it previously dropped all nulls); A2 error bodies are byte-for-byte the same.

**About A9:**
- A real temporary provider may be an off-the-shelf model of the kind planned for E0 or E3. Using it as a temporary provider is **not** the E0 or E3 experiment. Those keep their place and their evaluation protocol in Implementation Phase 2, and E0–E4 is not reordered.
- If no candidate's licence can be cleared, A9 stays blocked. Implementation Phase 1 then runs with the scripted provider in test mode only, and this is reported honestly.

---

### 6.2 A7 implementation notes (2026-12-24)

**What it is.** `backend/app/services/scripted_provider.py`: a `RecognitionProvider` of kind `SCRIPTED` for **development and automated tests only**. It ignores what is said and replays a script, one step per audio chunk it receives. A step is word IDs to "hear" (`say`), literal non-Quran tokens (`text`), a pause (`silence` → `NO_SPEECH`), a processing error, an invalid-audio result, or provider unavailability, with optional confidence and delay. A `recite` shorthand expands an Ayah range word by word (pause before each Ayah by default). Scripts hold word IDs only; token text is looked up read-only in the frozen, checksum-verified corpus, so no Quran text is stored in scripts or generated. The provider never receives the passage (A1 rule), returns tokens only, and every position comes from the A4 aligner and tracker; it does not choose positions. Optional `advance_on: "voice"` moves the script only on chunks louder than −45 dBFS, so a browser demo follows the speaker. Shipped scripts (`config/scripted/`): `fatiha_in_order`, `fatiha_with_mistakes`, `juz30_opening`.

**Selection and safeguards.** The default configuration selects no provider. The scripted provider runs only when `RECITATION_PROVIDER=scripted` is set (script: `RECITATION_SCRIPT`, default `fatiha_in_order`). Three independent guards: `validate_recognition_settings` refuses `SCRIPTED` in staging/production and any unknown `APP_ENV`; the `ScriptedProvider` constructor refuses anything but `development`/`test`; and the service is built in the FastAPI lifespan, so a bad selection stops the server at startup. An unknown `RECITATION_PROVIDER` value, an unregistered ID, a kind mismatch or a missing script all raise; there is **no fallback** to another provider. Every session reports kind `SCRIPTED` and the fixed label "TEST MODE: scripted input, not speech recognition".

**Frontend.** The controller keeps `confirmed` (word ID and passage position), which changes only when a chunk answer is `POSITION_AVAILABLE` (or a new session reports a server-held start position); `latestStatus` follows the server. Rejections, failures and every other status keep it. The panel shows a TEST MODE banner for `SCRIPTED` sessions ("does not listen to or recognise your recitation"), the last confirmed word and an explanation of the latest status. Highlighting inside the reader remains A8.

**Measured backend timings** (`backend/tools/measure_scripted_pipeline.py`; saved as `reports/a7/scripted_pipeline_20261224T170958Z.json` with configuration, machine and Git metadata; in-process `TestClient`, Dell Latitude 3470, i5-6300U, 2 cores/4 threads; scripted provider, so provider time is near zero):

| Scenario | Chunks | Provider p95 | Alignment+tracking p95 | Server total p95 | Behind schedule (p95) |
|---|---|---|---|---|---|
| Al-Fatiha, 1 session, as fast as possible | 180 | 0.12 ms | 8.6 ms | 9.2 ms | n/a |
| Juz 30 passage (78:1–78:10 recited), 1 session | 210 | 0.11 ms | 64.9 ms | 65.6 ms | n/a |
| Juz 30, 8 sessions, as fast as possible | 1,680 | 0.11 ms | 877 ms | 879 ms | n/a |
| Juz 30, 2 sessions, real time (1 chunk / 0.5 s each) | 84 | 0.29 ms | 194 ms | 197 ms | 2 ms |
| Juz 30, 4 sessions, real time | 168 | 0.25 ms | 430 ms | 439 ms | 15 ms |
| Juz 30, 8 sessions, real time | 336 | 0.13 ms | 871 ms | 873 ms | 3,361 ms (backlog grows) |

These are backend processing times only. They exclude browser capture and the 0.5 s chunk buffering, network transfer, the UI update and any real recognition model, so they **do not test the final `D-026` target** (end-to-end chunk latency p95 ≤ 2.5 s). Alignment over the 2,456-word Juz 30 passage is CPU-bound Python; on this laptop 4 real-time Juz 30 sessions keep up and 8 fall behind. After every scenario no provider stream or live session remained.

**Limitations.** Scripted tokens are clean canonical words, so the tests check the pipeline and the safety rules, not recognition. After a provider timeout the next chunk gets a fresh stream whose script starts again from its first step (aligned as a restart; never a false forward position). The `A6` limit of 8 concurrent sessions is not sustainable in real time for Juz 30 on this laptop; by `D-036` the limit stays 8 and A4 is not optimised for now (known temporary limitation of the development hardware, reassessed after real-provider integration and representative-hardware benchmarking).

### 6.3 A8 implementation notes (2026-12-24)

**How it works.** The recitation controller (A6/A7) already keeps `confirmed`, the last server-confirmed word, which changes only when a chunk answer is `POSITION_AVAILABLE`. A8 adds one rule there: an answer for a chunk at or before the one that set the current position (late, repeated or out of order) never replaces it. The panel passes each snapshot up (`onSnapshot`); `App` turns it into a `TrackingSummary` with the pure function `trackingSummary()` (`frontend/src/recitation/liveHighlight.ts`) and gives it to the reader. The summary is `null` unless the session's passage is the one on screen, and has no highlight while a new session is starting or before anything is confirmed. The reader marks the one word whose passage position **and** word ID both equal the confirmed position (a mismatch marks nothing); highlighting only adds a class and data attributes to the existing word element, so the canonical text is untouched. Only the Ayah containing the word re-renders.

**Highlight modes.** `live` (yellow, `aria-current`) right after a `POSITION_AVAILABLE` answer while recording; `held` (grey) when the latest status is `WAITING`, `UNCERTAIN`, `OFF_PASSAGE`, `INVALID_AUDIO`, `PROCESSING_ERROR` or the session is paused or resuming: the last confirmed word is kept; `ended` (dashed outline) once the session stopped, failed or lost its connection, so a finished session never looks active. A short sticky status line above the text shows the state, the confirmed word ID and, for scripted sessions, "TEST MODE: scripted, not speech recognition". The newly confirmed word is scrolled into view in `live` mode only.

**Passage changes.** Changing the passage ends the session (A6 behaviour) and the old session's word is never shown on another passage; a new session starts with no highlight.

**No backend change.** The existing API already returns everything needed; no endpoint, contract, A4 or A6 code changed.

**Limitations.** With the scripted provider the highlight follows a prepared script, not the user's recitation. Manual check (user, 2026-12-25): live highlighting, Pause, Resume and Stop work in the browser; scrolling in Juz 30 and narrow (mobile) width were confirmed in a later manual check (2026-12-25; mobile width by browser emulation, see `docs/A12_MANUAL_VERIFICATION.md`).

### 6.4 Single-Surah selection (2026-12-25, A8 follow-up from the user's manual test)

**What.** A "Read a single Surah" selector (native `<select>`) above the Quran text offers one whole-Surah passage per Surah that API-10 flags `in_mvp_scope` (Al-Fatiha and Surahs 78–114, 38 choices), labelled "Surah N · K Ayahs" (no Surah names: no approved source). Each choice is `N:1-N:<ayah_count>` built by `buildSurahPresets()` from the API's verified counts and loaded through the existing API-01 passage endpoint; out-of-scope Surahs are never offered. The Al-Fatiha and Juz 30 preset buttons are unchanged.

**Sessions and highlight.** Changing the passage still ends the session (A6 behaviour, unchanged). In addition, `App` now *retires* the session that was current when the passage changed, and `trackingSummary()` never shows a retired session, so an old highlight cannot reappear even when the same passage is chosen again (e.g. Surah 1 after the Al-Fatiha preset). A new session tracks only the newly selected passage. A8 rules are unchanged: only `POSITION_AVAILABLE` moves the highlight.

**No backend, contract, A4 or A6 change.** The A2 API already serves any whole in-scope Surah.

### 6.5 A9 licensing gate (2026-12-25)

**A9 licensing gate (2026-12-25): BLOCKED.** Checked against the repository's own records only (`docs/DATASETS.md`, `docs/DECISIONS.md` `D-025`/`D-029`/`D-030`, `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §0 and §3.5); nothing was downloaded, installed, loaded, run or contacted, and no hosted inference was used.

- **Muaalem (`obadx/muaalem-annotated-v3`), dataset:** licence conflicting (`mit` card tag vs "All rights reserved" on the project page); recording rights not documented (sources IslamWay: no terms readable; MP3Quran: site-level statement only; `zekr.online`: personal non-commercial use only). Research inference, training, redistribution and commercial deployment: **not established**; `D-025` forbids training on it. Status **INVESTIGATE — NOT APPROVED**. No model trained on it is registered.
- **AQQD, dataset:** CC0 claimed in the paper but conflicting "Waqf … for educational and research use" statement; Dataverse terms unverified; recording rights not established (public sites, YouTube channels, Taibah subset). All four levels **not established**. Status **INVESTIGATE — NOT APPROVED**. Mostly non-Hafs; no transcripts. No model trained on it is registered.
- **Both are datasets, not recognisers.** A provider needs a trained model. Using either would mean training or fine-tuning, which is not authorised (`D-025`, `D-029`).
- **Models in the register:** XLS-R-300M (weight licence UNRESOLVED) and Wav2Vec2-BERT 2.0 (MIT tag) are pretrained encoders with no recognition head, so they cannot recognise speech without fine-tuning (blocked as above). Quran-Lab Zipformer is excluded (`D-030`). Not yet registered: any off-the-shelf Arabic/Quran CTC checkpoint, any Whisper checkpoint (e.g. a Quran fine-tune), any Muaalem-derived model.
- **Evidence still required before A9 can start:** (1) a specific model checkpoint (repository and revision) with its weight licence read from a licence file or official release, recorded with the `D-029` six-use table; (2) the provenance of that model's training audio and evidence that its use for academic research inference is permitted (a model licence alone does not clear the recordings); (3) for any dataset route, written research-use and training permission plus recording rights (for Muaalem, answers to the drafted, unsent author inquiry and the upstream rights holders; for AQQD, the Dataverse terms and how CC0 reconciles with the Waqf statement and the upstream sources); (4) confirmation that it runs locally on CPU with no third-party audio transmission; (5) the user's explicit approval of the selected provider.
- Meanwhile, as planned (§6 "About A9"), Implementation Phase 1 runs with the scripted provider in TEST MODE only.

### 6.6 A10 implementation notes (2026-12-25)

A10 adds error handling and recovery on top of A6–A8 without changing the architecture, the A1 contracts, the A4 logic or the canonical text. The failure catalogue, its mapping to tests and the manual procedure are in `docs/A10_FAILURE_TESTS.md`. A9 is blocked, so everything was built and tested with the development/test-only scripted provider (TEST MODE).

**Backend**
- **Background expiry sweep.** A task started in the app lifespan calls `RecitationService.sweep()` every `recitation.sweep_interval_seconds` (default 30, in `config/default.yaml`).
  - Before A10, sessions expired only when a request arrived. Now an abandoned session's provider stream, aligner and tracker are released even if no further request comes.
  - A failing sweep is logged by exception type name only, and the loop continues. The task is cancelled at shutdown before the sessions are closed.
- The HTTP mapping, `D-034` and `D-035` are unchanged. A new catalogue test sends every defined failure and checks four things:
  - the A1 `ErrorBody` schema and exact status;
  - no stack trace, source path or exception text;
  - no position on failure;
  - that the session recovers on the next chunk.

**Frontend**
- **Fixed rejection messages** (`describeRejection`): a rejected chunk shows a short explanation by error code, never the server's text. The highlight is kept and the session continues.
- **Failure limits:**
  - 3 provider failures in a row (`PROVIDER_UNAVAILABLE`/`PROVIDER_TIMEOUT`) end the session with "Speech recognition is not responding…";
  - 10 rejected chunks in a row end it with a "check the microphone" message;
  - both counters reset on a processed chunk.
  - Unanswered requests keep their A6 limits: 2 retries and a backlog of 20.
- **Connection versus recognition.** A `reconnecting` flag is set while a request with no answer waits to be retried. The panel shows "Connection problem … not speech recognition".
  - A bare 500/502/503/504 with no contract `ErrorBody` comes from the dev proxy or a gateway, never the backend, so it now counts as "no answer" and is retried.
  - This is safe under A6 duplicate semantics: a retried chunk that did arrive is answered `DUPLICATE_SEQUENCE`.
- **Separate messages** for `SESSION_NOT_FOUND` (the server restarted or forgot the session) and `SESSION_NOT_ACTIVE` (the session expired or was closed). Fixed messages for `INTERNAL_ERROR` at start, chunk and control.
- **Passage loading:** when the backend doesn't answer, the reader says "The server is not responding. Check that it is running, then select Try again."
- **Unchanged A6 to A8 guarantees, now also tested as A10 cases:**
  - one session per Start;
  - a new session starts clean;
  - an old session's late answer can't reach the new one;
  - the microphone is released on every terminal failure and never reopened without a user action;
  - session creation is never retried automatically;
  - audio is never replayed.

**Drill scripts (development/test only):** `config/scripted/drill_provider_unavailable.json` and `drill_provider_timeout.json`, used by the manual procedure. End-to-end tests check that each behaves as the procedure says.

**Files**
- Created: `backend/tests/test_error_handling.py`, `frontend/src/recitation/errorRecovery.test.ts`, the two drill scripts, `docs/A10_FAILURE_TESTS.md`.
- Modified:
  - `backend/app/main.py`, `backend/app/api/v1/recitation.py` and `backend/app/core/recitation_config.py`, plus `config/default.yaml` (the sweep);
  - `frontend/src/recitation/recitationController.ts`, `RecitationPanel.tsx` and `recitation.css`;
  - `frontend/src/api/recitationClient.ts`;
  - `frontend/src/reader/QuranReader.tsx`;
  - tests: `backend/tests/test_scripted_e2e.py`, `test_scripted_provider.py`, `frontend/src/api/recitationClient.test.ts`, `frontend/src/recitation/recitationController.test.ts`, `RecitationPanel.test.tsx`, `frontend/src/reader/QuranReader.test.tsx`.

**Three earlier assertions changed because the behaviour was meant to change.** None checks less than before:
- A6 expected a proxy 502 page to count as "bad response". It now counts as "no answer" for 500/502/503/504, and a bare 418 is still "bad response".
- A6 expected the server's raw rejection text in the panel. It now gets the fixed explanation, with the code kept.
- A6/A7 expected the rejection message to be the server's text.

**Results (2026-12-25)**
- Python 810 passed (781 before, 29 new).
- Frontend 255 passed (234 before, 21 new).
- TypeScript check and production build passed; Ruff and Black clean.
- Frozen Quran files, A1 contracts and A4 logic match their saved hashes.

**No new decision record.** The limits are operational starting values, kept here and in the config. The next free number, `D-037`, was not used.

**Limitations**
- ~~Unknown routes and wrong methods still return FastAPI's default body.~~ **Resolved 2026-12-25 by `D-037`** (user-approved A1 contract addition): unknown routes give 404 `ROUTE_NOT_FOUND`, unsupported methods give 405 `METHOD_NOT_ALLOWED` with `Allow`, both in the `ErrorBody` shape. `SESSION_NOT_FOUND` and `PASSAGE_NOT_FOUND` are unchanged. Tests: `backend/tests/test_error_handling.py` (D-037 section) and `frontend/src/api/recitationClient.test.ts`.
- An abandoned session can live up to its inactivity limit plus 30 s.
- The failure limits are untuned.
- The manual procedure has not been run.

### 6.7 A11 implementation notes (2026-12-25): progress and preferences

**Status: implemented, awaiting review.** Policy `D-038`, API choices `D-039`. A9 stays blocked; no real recogniser is used.

**Data collected (only after the user presses "Turn on saving where I stopped")**
- One row per browser: the SHA-256 hash of its token (never the token), whether saving is on, when it was created, and when it was last used.
- Display preferences: text size (`small`, `medium`, `large`, `x-large`) and contrast (`standard`, `high`). Nothing else.
- At most one saved position per passage: passage ID, the last server-confirmed word ID and passage position, and when it was saved.

**Data not collected:** audio, audio chunks, transcripts, recognition output or hypotheses, Quran text, reading history, names, email, phone, IP addresses, device fingerprints, cookies. Before opt-in nothing is sent to the server: text size and contrast are kept in this browser's local storage only.

**Retention and deletion**
- Everything for a browser is deleted after **90 days without use**. Each authenticated request counts as use and moves the deadline. An expired token is deleted when it is next presented (answer 401), and an hourly background task (`storage-retention-cleanup`) deletes all expired clients.
- "Pause saving (keep my data)" (API-17) stops new saves; existing data stays.
- "Delete saved positions" (API-14) removes positions only.
- "Turn off and delete my data" (API-18) asks for confirmation, then deletes positions, preferences and the token's row in one transaction. The old token then gets 401 for every request and cannot recreate data. The browser forgets the token only after the server confirms deletion.

**Anonymous-user limitations (shown to the user)**
- The token is a bearer credential, not authentication: anyone holding it can read or delete that browser's saved data.
- There is no account and no recovery: clearing browser data, another browser or another device starts fresh.
- Creating clients is not rate-limited (acceptable for a local prototype; must be revisited before any hosted deployment).

**Database (PostgreSQL 17.6; Alembic revision `a11_0001`)**
- `anonymous_clients`: `id` (identity), `token_hash` (32 bytes, unique), `progress_enabled`, `created_at`, `last_activity_at` (indexed; never earlier than `created_at`).
- `reading_preferences`: `client_id` (PK, FK cascade), `text_size`, `contrast` (both CHECK-constrained), `updated_at`.
- `reading_progress`: PK (`client_id`, `passage_id`), FK cascade, `last_valid_position` ≥ 0, `last_valid_word_id`, `saved_at`; passage and word IDs CHECK-constrained by pattern.
- All access is through SQLAlchemy with bound parameters; the engine hides parameters in errors, and database errors become 503 `STORAGE_UNAVAILABLE` with a fixed message (only the error type name is logged).
- PostgreSQL is published on `127.0.0.1:5432` only (`docker-compose.yml`). URLs use `127.0.0.1`, not `localhost`, because on this Windows machine `localhost` tried IPv6 first and each connection waited about two minutes.
- Commands: `docker compose up -d db`, then `.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head`.

**Saving a position (API-06):** the browser asks only after Pause or Stop, and only if the session's confirmed word came from a chunk answer (`POSITION_AVAILABLE`). The server checks the token first, then that the passage and position equal the session's own confirmed position, and stores its own word ID. Unconfirmed, mismatched or seeded positions get 422 `POSITION_NOT_VALIDATED`; nothing is saved.

**Frontend**
- `frontend/src/settings/`: `displayPreferences.ts` (local settings), `storageController.ts` (opt-in, pause/resume, deletions, saves), `savePoint.ts` (when to save), `SettingsPanel.tsx` and `settings.css`; `frontend/src/api/storageClient.ts`.
- Text size and contrast apply at once through `data-text-size` and `data-contrast` on the app wrapper; only size and colours change, never the text.
- The reader shows the saved word with its own marker (`word-saved`, double underline) and a "Where you stopped last time" note with a "Go to it" button that only scrolls. It is shown only for the passage it belongs to and only if its word ID matches. The saved-positions list's "Open" selects that passage once; a passage chosen afterwards always wins. The microphone is never started automatically.

**Tests and results (2026-12-25)**
- Python: **880 passed**, 0 failed, 0 skipped (the same third-party Starlette warning). This includes **43 tests run against the real PostgreSQL 17.6 server** (`backend/tests/test_storage_postgres.py`, database `noor_test`), 13 tests without a database (`test_storage_api.py`) and 6 static privacy checks of the browser saving code (`test_frontend_storage_privacy.py`).
- Frontend: **285 passed** (256 + 29 new), 0 failed. TypeScript check and production build passed.
- Ruff and Black: clean.
- Migrations: upgrade/downgrade/upgrade round trip and model-drift check in the test suite; `alembic upgrade head` applied to the empty development database `noor_db`; `alembic check`: no differences.
- Live check through Uvicorn on real PostgreSQL: opt-in, preferences, invalid value (422), delete, old token refused (401, no rows recreated); the server log contained neither the token nor the database password.

**Manual checks still needed (not performed):** turn saving on, pause and stop a scripted session, reload the page and check the "where you stopped" note; change text size and contrast; pause saving; delete positions; turn off and delete; check at phone width.

### 6.8 A12 verification notes (2026-12-25)

**Status: automated verification complete; manual verification pending.** Full results: `docs/A12_VERIFICATION_REPORT.md`. Manual checklist: `docs/A12_MANUAL_VERIFICATION.md` (manual passes so far, 2026-12-25: A3-7, A3-8 by emulation, A5-2 to A5-4, A8-1; the rest PENDING). A9 stays blocked; every recitation result uses the scripted provider (TEST MODE). The 85% accuracy and `D-026` latency targets are **not** evaluated.

- **Suites (final run):** Python 886 passed, 0 skipped (43 against the real PostgreSQL 17.6); frontend 287 passed; TypeScript check, build, Ruff, Black clean; Alembic at `a11_0001`, no drift.
- **Integrity:** Tanzil SHA-256 matches on both copies; 6,236 Ayahs, 77,881 unique word IDs, every Ayah rebuilt exactly; the API and the browser DOM equal the frozen assembly word for word (Al-Fatiha, Juz 30); protected files unchanged.
- **Browser runs** (headless Chrome 159 and Edge 159, synthetic tone instead of a microphone): the end-to-end walk-through passed 40/40 in each browser, and the A10 drills M-01 to M-06 passed 16/16 in each. Firefox and Safari were not tested.
- **Performance** (this laptop): warm Juz 30 passage p95 29 ms; scripted chunk round trip p95 13 ms (Al-Fatiha); A11 storage operations p95 18–30 ms; app open to Surah list 0.6–0.85 s (local, headless). The `D-036` concurrency finding is reproduced: 2 and 4 real-time Juz 30 sessions keep up, 8 fall behind.
- **Fixed during A12 (A11 code):**
  - the save-after-Pause request is now sent only when no chunk is waiting; before, it was refused whenever a chunk was in flight, and nothing was saved;
  - the settings panel now has the same width rule as the other panels.
- **New verification tools:** `backend/tools/a12_browser_check.py`, `backend/tools/a12_failure_drills.py`, `backend/tools/measure_a12.py`. Outputs go to `reports/a12/` (gitignored).
- **Not done:** the rest of the manual checklist, the usability study (≥ 80% task completion with participants), Firefox and Safari, touch and keyboard checks.

### 6.9 Mistake marks, F-04 to F-06 (2026-12-25, D-041)

**What it is.** When the tracker confirms a position and has passed a word without hearing it (`SKIP_DETECTED`), with a poor match (`LOW_MATCH_WORD`), or the reciter went back (`RESTART`), the answer now names those words (`event_details`). The reader underlines them (dashed: not heard; double: unclear match; dotted: went back) and a short list under the status line shows each word's canonical text as the expected reading.

**What it is not.**
- **Scripted TEST MODE only for now.** The marks come from prepared scripts (`config/scripted/fatiha_mistake_marks.json`, `juz30_mistake_marks.json`, selected with `RECITATION_SCRIPT`). The list says so whenever the provider is scripted. They still pass through the real A4 aligner and tracker.
- **Not real recognition.** No real recogniser exists (A9 blocked).
- **Not reference-Qari comparison.** Nothing compares the user with a Qari's recording.
- **Not pronunciation or Tajweed assessment** (`D-007`). An unclear match can be a wrong word or a recognition error; the system can't tell which, and never shows what was said.

**Rules.**
- Details come only with `POSITION_AVAILABLE`; word IDs are checked against the frozen passage map on the server and again in the reader (position and word ID must both match).
- The frontend adds marks only from an answer it also accepts as the new confirmed position, so late, duplicate and out-of-order answers add none. Malformed details are ignored.
- One mark per word and kind; at most 300 kept; the list shows the latest five.
- A restart clears marks from the restart word onwards, since those words are read again.
- Marks belong to one session: a new session starts with none, and they disappear with the highlight when the passage changes or the session is retired. After Stop they stay as the ended session's record, like the ended highlight.

**Files.**
- Contract and tracker: `ml/tracking/contracts.py` (`TrackingEventDetail`), `ml/tracking/word_tracker.py` (version a4.2), `backend/app/api/v1/schemas.py`, `backend/app/services/recitation_sessions.py`, `docs/api/openapi-v1-draft.json`, `frontend/src/api/contracts.ts`.
- Frontend: `frontend/src/recitation/mistakeMarks.ts` (new), `recitationController.ts`, `liveHighlight.ts`, `frontend/src/reader/QuranReader.tsx`, `reader.css`.
- Scripts: the two new files above.
- Tests: `ml/tests/test_tracking_event_details.py` (35), `backend/tests/test_mistake_marks_e2e.py` (8), `frontend/src/recitation/mistakeMarks.test.ts` (15), `frontend/src/reader/mistakeMarks.test.tsx` (9).

**Results.** Python 1,211 passed (1,168 + 43 new), D-027 tests 152 passed; frontend 311 passed (287 + 24 new); TypeScript, production build, Ruff and Black clean.

**Manual check still needed:** run the backend with `RECITATION_SCRIPT=fatiha_mistake_marks` (and `juz30_mistake_marks` on Juz 30), recite, and check the marks, the list, passage switching and phone width.

### 6.10 Phase 1 closure review (2026-12-25)

**Status: Implementation Complete — Manual Verification Pending.** Implementation Phase 1 is **not** formally closed, and Implementation Phase 2 has not started.

**Milestone status (from the code, the tests and the user's recorded statements):**

| Milestone | Status | Evidence |
|---|---|---|
| A1 | Approved (`D-033`) | Contract tests; OpenAPI draft equals the generated schema |
| A2 | Approved | Data-integrity tests against the frozen assembly |
| A3 | Implemented; walk-through checks 1–8 passed by the user; formal approval not recorded | A3 tests; A3-7, A3-8 |
| A4 | Implemented; formal approval not recorded | 262 A4 tests plus 152 `D-027` tests |
| A5 | Implemented; real-microphone Pause, Resume and Stop passed manually; formal approval not recorded | Mocked-API tests; A5-2 to A5-4 |
| A6 | Implemented; formal approval not recorded (`D-034`, `D-035` recorded) | Session and chunk tests |
| A7 | Implemented; formal approval not recorded (`D-036` recorded) | End-to-end tests; production refuses the scripted provider |
| A8 | Implemented; live highlighting confirmed manually; formal approval not recorded | Controller and reader tests; A8-1 |
| A9 | **BLOCKED** (licensing gate, §6.5). Per §6 "About A9", Phase 1 runs with the scripted provider in TEST MODE only | No model downloaded or used |
| A10 | Approved by the user (stated in the A11 request); manual M-01 to M-06 pending | 45 catalogue IDs pass; headless drills 16/16 |
| A11 | Approved by the user (stated in the A12 request); manual A11-1 to A11-8 pending | Tests against the real PostgreSQL 17.6 |
| A12 | Automated verification done; manual items pending | This section; `docs/A12_VERIFICATION_REPORT.md` |
| F-04 to F-06 (mistake marks, `D-041`) | Implemented, awaiting review; MM-1 passed manually; MM-2 rendered correctly headless | §6.9; `docs/A12_MANUAL_VERIFICATION.md` §5a |

**Automated checks, rerun for this review (2026-12-25):**
- **Python (`pytest`):** 1,211 passed, 0 failed, 0 skipped. The PostgreSQL tests ran against the live 17.6 container, bound to 127.0.0.1:5432. There was 1 warning, the known Starlette/anyio deprecation notice.
- **Frontend (`npm test`):** 311 passed, 0 failed, 0 skipped.
- **TypeScript and build:** `tsc -b --noEmit` exit 0; `npm run build` succeeded.
- **Ruff:** all checks passed.
- **Black:** clean except the 4 frozen Step 1–3 files already known (`ml/data/quran_parser.py`, `ml/data/quran_words.py`, `ml/tests/test_arabic_text.py`, `ml/tests/test_quran_words.py`), which stay unchanged.
- **Alembic:** at `a11_0001` (head); `alembic check` reports no drift.
- **Integrity:**
  - both Tanzil copies `aa0bf927…`;
  - the manifests unchanged (`1578140a…`, `28b7928d…`, `a94bd195…`, `d4aafbc3…`, `577a0647…`);
  - all 21 frozen Quran, A4-aligner and adapter files match the A10 snapshot.
  - Six contract files differ from that snapshot only through the approved `D-037` (12:52) and `D-041` changes.

**Closure criteria and their state:**
1. All automated checks pass: **met**.
2. Quran text integrity: **met**.
3. Manual checklist recorded as PASS: **not met**. A5-1, A5-5, A8-2 to A8-4, M-01 to M-06, A11-1 to A11-8 and MM-2 to MM-7 are pending.
4. A12 acceptance items outside the checklist: **not met, or need a decision**:
   - Firefox and Safari: not available;
   - the usability study with participants (≥ 80% task completion);
   - an HTTPS check, which applies only to a hosted build (none exists).
5. User decisions:
   - the F-M1 touch-target decision;
   - formal approval of A3–A8 and of F-04 to F-06;
   - accepting A9 as blocked for Phase 1 closure. §6 "About A9" allows this, but the user has not confirmed it for closure.

**Shortest remaining checklist** (about 3 sessions in Chrome):
1. **Scripted session, `fatiha_mistake_marks`:** A5-1; MM-2, MM-4 to MM-7; A8-2 to A8-4. Then switch the backend to `juz30_mistake_marks` for MM-3.
2. **Failure drills:** M-01 to M-06 from `docs/A10_FAILURE_TESTS.md`.
3. **Saving and preferences, with PostgreSQL running:** A11-1 to A11-8.
4. **Decisions only:**
   - F-M1;
   - A5-5, either test it with a USB or Bluetooth microphone or waive it;
   - Firefox and Safari, either test elsewhere or record as not tested;
   - the usability study, either run it or move it to the final evaluation;
   - formal approvals.

## 7. Hardware note

The confirmed development machine is a Dell Latitude 3470:
- Intel Core i5-6300U, 15.74 GB RAM;
- no NVIDIA GPU;
- about 5.76 GB free on C: (reported 2026-12-18).

**Consequences:**
- CPU-only inference for A9.
- A9's latency on this machine is **unknown** until measured.
- Model caches must not exhaust C:.
- The hardware decision record proposed on 2026-12-18 is still pending approval.

---

## 8. Testing strategy

1. **Unit tests (backend).**
   - Aligner and tracker on scripted token streams: all cases in A4, including the `D-027` test table from design §1.4.
   - Status mapping.
   - Audio validation.
   - Normalisation is only used for matching; display text is untouched.
2. **Provider conformance suite.** Every provider must pass the same contract tests:
   - result schema;
   - sequence handling;
   - timeout gives `ERROR`;
   - `load()` failure surfaces;
   - `close_stream` discards audio;
   - capabilities are declared honestly (e.g. no `frame_posteriors` unless `emits_frame_posteriors`).
3. **API tests** (FastAPI test client): every endpoint, success and error codes; privacy checks (no audio in logs, responses or the database).
4. **Data-integrity tests:** API and rendered text compared with the canonical Tanzil-derived passages, for all MVP passages.
5. **Frontend tests:** component and state tests for highlighting and status handling. Since A3 (no new dependencies): TypeScript is compiled with the installed `tsc` (`frontend/tsconfig.test.json`) and run with Node's built-in test runner (`npm test`). Components are rendered to static HTML with `react-dom/server`, and state is tested through the pure reducer. This cannot simulate clicks or run effects in a DOM; a DOM test library (for example Vitest with Testing Library) would need install approval.
6. **End-to-end tests:** browser automation driven by the scripted provider (deterministic). The tool is still not chosen (A3 did not need one); nothing is installed without approval.
7. **Failure and recovery tests:** the documented set for A10.
8. **Latency measurement:** the real-time playback method of `D-026` with the active provider, results labelled with the provider kind. A temporary provider's figures are not presented as the final-model figures.
9. **Real-audio tests:**
   - Only recordings made **by the team with explicit consent**, under a written retention rule.
   - No dataset audio unless its permissions are documented and approved (`D-029`).
   - No accuracy figure is reported as meeting the 85% target in Implementation Phase 1.
10. **Compatibility and usability** tests, as in A12.

**Evidence policy:** no metric is recorded unless it comes from an actual run, saved with configuration and Git commit metadata under `reports/` (`PROJECT_STATE.md`).

---

## 9. Implementation Phase 2 (handover)

Implementation Phase 2 begins after A12. Its plan is `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`:
- licensing;
- cloud GPU access;
- E0, E1, E1-abl, E2, E3, E4, **in this order**;
- unseen-reciter evaluation;
- replacing the temporary provider with a `TRAINED_ACOUSTIC` provider;
- full accuracy, latency and reliability validation.

The `RecognitionResult.frame_posteriors` field and the `PosteriorAligner` slot exist so that change needs no change to the frontend or the API.
