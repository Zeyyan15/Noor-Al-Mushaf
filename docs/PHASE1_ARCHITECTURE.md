# Implementation Phase 1 — Architecture and Contracts (Milestone A1)

Status: **APPROVED (user, 2026-12-18), with the corrections recorded as `D-033`. A1 is complete.** The field names, status values, error codes, HTTP mappings and paths below are binding for A2 onward. Changing them needs a new decision.

A1 delivers contracts only. Not implemented, by design:
- the Quran content API (A2);
- any frontend feature (A3, A5, A8);
- audio capture (A5);
- recognition (A7 scripted, A9 temporary);
- the alignment and tracking algorithms (A4);
- persistence (A11).

Nothing was installed, downloaded, trained or run against audio.

| Contract | Where it is defined |
|---|---|
| Status vocabulary (all layers) | `ml/tracking/vocabulary.py` |
| Audio, provider, result, aligner and tracker contracts | `ml/tracking/contracts.py` |
| REST schemas | `backend/app/api/v1/schemas.py` |
| Endpoint table, error-code → HTTP mapping, `Content-Type` rule, OpenAPI stub router (**not mounted**) | `backend/app/api/v1/contract.py` |
| Generated OpenAPI draft | `docs/api/openapi-v1-draft.json` |
| Provider-selection config schema | `backend/app/core/recognition_config.py` |
| Frontend mirror of the API types | `frontend/src/api/contracts.ts` |
| Tests | `ml/tests/test_tracking_contracts.py`, `backend/tests/test_api_contract.py` |

---

## 1. Current architecture assessment (inspected 2026-12-18)

| Area | Actual state |
|---|---|
| Backend | FastAPI 0.121, one route (`GET /health`) in `backend/app/main.py`. `get_settings()` reads `config/default.yaml` plus `APP_ENV`, `LOG_LEVEL`, `DATABASE_URL`, `RANDOM_SEED` overrides. No routers, services or database code. |
| ML package | `ml/data/quran_parser.py`, `quran_words.py`, `quran_passages.py` and `ml/preprocessing/arabic_text.py` are the frozen Quran foundation. `ml/data/mualem_adapter.py` and `mualem_split.py` are the dataset tooling (protected). No tracking code before A1. |
| Passage API available to reuse | `assemble_passage(start_surah, start_ayah, end_surah, end_ayah)` → `AssembledPassage` with `words: tuple[PassageWord]` (`passage_word_index`, `word_id`, `display_text`, `text_norm`, Ayah-relative Unicode offsets) and both position↔word-ID maps; `assemble_mvp_passages()`; `D-016` continuity validation. `AssembledPassage` does not carry whole-Ayah text; A2 takes it from the frozen `AyahWordSegmentation.original_text` (verbatim Tanzil), which word offsets index into. |
| Frontend | React 19.2 + Vite 7 + TypeScript 5.9 (`strict`). One placeholder component. No test runner, router or state library installed. |
| Config | `config/default.yaml` already fixes the in-memory audio format (`16000 Hz, 1 channel, pcm_s16le`) and `uncertain_position_policy: retain_last_valid_highlight`. |
| Tooling present | pytest 8.4, ruff, black, tsc. **No Python type checker** (mypy/pyright) is installed. |
| Database | PostgreSQL 17.6 in `docker-compose.yml`; SQLAlchemy and Alembic are dependencies but unused. Not started on this machine. |
| Tests before A1 | 112 passing. |

**Fit with `D-001` (modular monolith).** The backend imports the `ml` package, so the model-independent contracts belong in a new `ml/tracking` package. It has no web-framework dependency, so the same aligner and tracker can later run inside the API and inside the Implementation Phase 2 evaluation tools without importing `backend`. Transport schemas belong in `backend/app/api/v1`.

---

## 2. Component architecture

```
┌──────────────────────── Browser (React) ────────────────────────┐
│ PassagePicker ─► PassageView (word spans by passage_word_index) │
│ MicCapture (A5): getUserMedia → 16 kHz mono → L16 (BE) ~0.5 s    │
│ RecitationController: POST chunks in order; pause/resume;       │
│   renders TrackingUpdate (200) or ErrorBody (4xx/5xx)           │
│ StatusBanner: disclosure label (SCRIPTED / TEMPORARY_BASELINE)   │
└───────────────┬──────────────────────────────▲──────────────────┘
                │ REST (api/contracts.ts)      │ JSON
┌───────────────▼──────────────────────────────┴──────────────────┐
│ backend/app/api/v1  (routers A2/A6/A11; schemas.py; contract.py) │
│   ContentService (A2) ──► ml.data (frozen: passages, words)      │
│   SessionService (A6): in-memory sessions, sequence checks       │
│     Content-Type check, L16 decode ─► AudioChunk                 │
│     RecognitionProvider.process ─► RecognitionResult             │
│     AlignmentSession.update      ─► AlignmentHypotheses          │
│     TrackingSession.update       ─► TrackingDecision             │
│     + ServerTimings, provider identity ─► TrackingUpdate / Error │
│   UserStorageService (A11) ──► PostgreSQL (no audio; D-038)      │
└──────────────────────────────────────────────────────────────────┘
        ml/tracking: vocabulary + contracts (A1); aligners, tracker (A4);
        providers: scripted (A7), temporary (A9), trained (Impl. Phase 2)
```

**Responsibilities:**
- **RecognitionProvider:** audio → tokens and/or frame posteriors. It knows nothing about the passage.
- **PassageAligner:** recognition output + canonical passage → ranked position hypotheses. It knows nothing about any specific model.
- **WordTracker:** hypotheses → a confirmed position or a non-confirming status, under `D-006` and `D-027`. It knows nothing about any model.
- **API layer:** validation, sequencing, timing, HTTP status, serialisation. It never interprets model output.
- **Frontend:** renders canonical text, and moves the highlight only on `POSITION_AVAILABLE`.

---

## 3. Interface contracts

Every contract object validates its invariants on construction and raises `ContractViolation`; audio problems raise `InvalidAudioError` carrying an `ErrorCode`.

### 3.1 Audio format and `AudioChunk`

**Wire format (API-03 body).** The audio format is declared by the standard `Content-Type` header, with no extra header:
- `Content-Type: audio/L16;rate=16000;channels=1`. This is RFC 2586 linear PCM, 16-bit, network byte order (big-endian), 16 kHz, mono.
- `channels` may be omitted (RFC 2586 default: 1).
- The media type and parameter names are case-insensitive.
- Anything else gets **415 `UNSUPPORTED_AUDIO_FORMAT`** (`check_audio_content_type`, tested).
- *Why not `application/octet-stream`?* It cannot say what the bytes are. `audio/L16` carries the rate and channels as standard parameters, so **no separate format header is needed**, and `X-Audio-Format` is dropped.
- *Byte order.* `audio/L16` is defined as big-endian, so the browser writes samples big-endian (`DataView.setInt16(…, false)`, A5). The backend converts them once to the little-endian in-memory format below (A6).

**In memory (`AudioChunk`).**

| Field | Type | Rule |
|---|---|---|
| `session_id` | UUID | |
| `sequence_number` | int ≥ 0 | strictly consecutive per session (A6: gap → 409 `SEQUENCE_GAP`; repeat → 409 `DUPLICATE_SEQUENCE`) |
| `stream_start_ms` | int ≥ 0 | first sample's offset in the session's captured audio |
| `samples` | bytes | PCM 16-bit **LE** mono (`config/default.yaml` `pcm_s16le`); non-empty (`EMPTY_AUDIO`), even length (`MALFORMED_AUDIO`); **excluded from `repr`** |
| `sample_rate_hz`, `channels` | 16000, 1 | anything else → `UNSUPPORTED_AUDIO_FORMAT` |
| `capture_start_ts` | float \| null | client monotonic ms; echoed only, never subtracted from server times |

The per-chunk duration and byte limits are an A6 configuration value; none is invented here.

### 3.2 `RecognitionProvider` (Protocol)

| Member | Contract |
|---|---|
| `info: ProviderInfo` | `provider_id`, `version`, `kind` (`SCRIPTED`, `TEMPORARY_BASELINE`, `TRAINED_ACOUSTIC`), `capabilities`, `licence_ref`. `licence_ref` is **required for every non-scripted provider** (`D-029`, `D-031`). |
| `capabilities` | `unit_type` (`char`, `word`, `phoneme`, `subword`), `emits_tokens`, `emits_token_timing`, `emits_confidence`, `emits_frame_posteriors`, `unit_inventory_id`. Timing and confidence imply tokens; posteriors imply an inventory ID; at least one of tokens or posteriors. |
| `load()` | raises `ProviderUnavailableError` on failure, which is never swallowed (BR-20) |
| `health()` | `ProviderHealth(ready, error_code=PROVIDER_UNAVAILABLE if not ready)` |
| `open_stream(session_id)` | per-session handle |
| `process(handle, chunk)` | → `RecognitionResult`. Signature has **no passage or reference text** (tested). Internal failure is returned as status `ERROR` (or `INVALID_AUDIO` for unusable content), not raised. The pipeline enforces the timeout (A6) and maps it to `PROVIDER_TIMEOUT`. Synchronous; A6 runs it off the event loop. |
| `close_stream(handle)` | releases state and **discards all audio held** |

`check_result_conforms(result, info)` lists any output the provider did not declare (e.g. confidence without `emits_confidence`). This is the core of the provider conformance suite used in A7 and A9.

### 3.3 `RecognitionResult`

| Field | Required | Notes |
|---|---|---|
| `provider_id`, `provider_kind`, `provider_version`, `sequence_number` | yes | |
| `status` | yes | `OK`, `NO_SPEECH`, `INVALID_AUDIO` or `ERROR` (internal vocabulary) |
| `timings.inference_ms` | yes | |
| `tokens` | yes, may be empty | `Token(text, unit_type, start_ms?, end_ms?, confidence?)`; timing both or neither; confidence in [0, 1], provider-native, uncalibrated |
| `replaces_from_ms` | optional | `null`: tokens are incremental. Set: they replace earlier tokens of the stream from that time (re-decoding providers) |
| `stable_until_ms` | optional | tokens ending before it will not be revised |
| `frame_posteriors` | optional | `unit_inventory_id`, `unit_inventory`, `blank_index` (or `null` for non-CTC), `frame_shift_ms`, `start_ms`, `log_probs` (T × V float32, stored read-only, excluded from `repr`) |
| `error_code`, `message` | exactly with `ERROR`/`INVALID_AUDIO` | failed results carry no tokens and no posteriors (no fabricated output) |

**The design does not force the trained model to imitate a temporary one:**
- A result may carry posteriors and no tokens. That is tested as valid for a `TRAINED_ACOUSTIC` provider.
- The aligner is chosen by `PassageAligner.accepts(capabilities)`: `TextTokenAligner` for tokens, `PosteriorAligner` for posteriors.

### 3.4 `PassageAligner` → `AlignmentSession` → `AlignmentHypotheses`

- `PassageAligner.start(passage: AssembledPassage) -> AlignmentSession`.
- `AlignmentSession.update(result, anchor) -> AlignmentHypotheses`.

The aligner:
- receives the frozen `AssembledPassage` only, reads `text_norm` for matching, and never modifies or returns display text (`D-011`);
- reports positions only as zero-based passage positions inside the passage; the tracker attaches word IDs from the frozen map;
- treats `AlignmentAnchor.last_valid_position` as a **search-window centre only, never evidence** (`D-027`);
- **always keeps both copies of an identical Ayah as candidates**, never pruning one by window;
- treats `AlignmentAnchor.pause_boundary` (a deliberate user pause since the last update) as a pause: no continuous path and no `SAME_BREATH_PRECEDING` evidence across it, even though the captured audio on both sides looks contiguous in stream time;
- represents restarts and backtracking (`restart_from_position` + `RESTART` evidence), skips (`skipped_positions` + `SKIP`), repeated words (distinct occurrences by position, `D-015`), and substitutions (low score / no completed word);
- raises on internal failure. The pipeline maps that to `PROCESSING_ERROR` / `ALIGNMENT_FAILED`.

`AlignmentCandidate`:
- `end_position` (latest completed word; must be in `covered_positions`);
- `score`;
- `covered_positions` (sorted, unique);
- `evidence` (`CONTINUOUS_PATH`, `FOLLOWING_AYAH`, `SAME_BREATH_PRECEDING`, `RESTART`, `SKIP`);
- `start_position`, `skipped_positions`, `restart_from_position`.

`AlignmentHypotheses`:
- `sequence_number`, `aligner` identity, `audio_activity` (`SPEECH`, `NO_SPEECH`, `UNKNOWN`);
- `candidates`, best first;
- `margin_to_runner_up`: gap to the best candidate with a **different** end; `null` when there is none;
- `off_passage_score`, `alignment_ms`.

`SAME_BREATH_PRECEDING` may be emitted only when `D-027` conditions 1–2 hold: the preceding words are in the current audio, independently matched, and lead in with no pause. The absence of a pause alone never produces it (condition 3).

`check_hypotheses_within_passage()` rejects any position outside the passage.

### 3.5 `WordTracker` → `TrackingSession` → `TrackingDecision`

- `WordTracker.start(passage, *, resume_from_position=None) -> TrackingSession`. A resumed position is a highlight to retain, not evidence.
- `TrackingSession.current_status`: `WAITING` before any chunk, `PAUSED` while deliberately paused, otherwise the latest decision's status.
- `TrackingSession.anchor() -> AlignmentAnchor`.
- `TrackingSession.update(hypotheses) -> TrackingDecision`.
- `TrackingSession.record_failure(sequence_number, status, error_code) -> TrackingDecision`, for `INVALID_AUDIO` and `PROCESSING_ERROR`. This keeps the last valid position, and the API reports it as an HTTP error (§5).
- `TrackingSession.pause()`, for API-11. Status becomes `PAUSED` and the last valid highlight is kept.
- `TrackingSession.resume()`, for API-12. Status becomes `WAITING`, and the next anchor has `pause_boundary = true`.

The tracker owns:
- the confidence threshold τ and margin μ;
- `D-006`;
- `D-027`: it builds the identical-Ayah index from the passage's own canonical text in A4. Confirmation needs `FOLLOWING_AYAH` or a valid `SAME_BREATH_PRECEDING`, plus τ and the stricter `μ_rep`. Otherwise the decision is `UNCERTAIN` with `IDENTICAL_AYAH_UNRESOLVED`. It never displays and then corrects;
- restart and skip events;
- `WAITING` and `OFF_PASSAGE`.

`PAUSED` comes **only** from `pause()`; it is never inferred from silence (`D-033`). No recitation speech in the newest audio gives `WAITING`. The design document's internal tracker decision `paused` (blank-dominated frames, `ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §4.3–4.4) therefore maps to `WAITING` in this vocabulary.

`TrackingDecision` invariants (enforced):

| Status | `position` / `word_id` | `last_valid_*` | `uncertainty_reason` | `error_code` |
|---|---|---|---|---|
| `POSITION_AVAILABLE` | set | equal to `position` / `word_id` | null | null |
| `UNCERTAIN` | null | retained | **required** | null |
| `WAITING`, `PAUSED`, `OFF_PASSAGE` | null | retained | null | null |
| `INVALID_AUDIO` | null | retained | null | `EMPTY_AUDIO`, `MALFORMED_AUDIO`, `UNSUPPORTED_AUDIO_FORMAT` or `UNUSABLE_AUDIO` |
| `PROCESSING_ERROR` | null | retained | null | `PREPROCESSING_FAILED`, `PROVIDER_UNAVAILABLE`, `PROVIDER_TIMEOUT`, `RECOGNITION_FAILED`, `ALIGNMENT_FAILED` or `TRACKING_FAILED` |

Other fields:
- `score`: uncalibrated in Implementation Phase 1, marked by `score_calibrated: false`. A calibrated score must lie in [0, 1].
- `events`: `RESTART`, `SKIP_DETECTED`, `LOW_MATCH_WORD`, `AMBIGUITY_RESOLVED`.
- `event_details` (`D-041`, optional, default empty): one `TrackingEventDetail` per `SKIP_DETECTED`, `LOW_MATCH_WORD` or `RESTART` event, only with `POSITION_AVAILABLE`. `positions`/`word_ids` are the expected passage words (canonical text = correct reading); `RESTART` adds `from_position`/`from_word_id`. The recognised text is never included. Position events only, never a pronunciation judgement (`D-007`).

`check_decision_against_passage()` verifies every position/word-ID pair against the frozen `position_to_word_id` map, preserving stable global IDs.

### 3.6 Latency clocks (`D-026` unchanged)

`D-026`'s end-to-end metric `t_ui − t_c0` is computed **entirely on the client's monotonic clock** (`performance.now()`). Server stages are server-clock durations from receipt `t_r`. No figure subtracts a client time from a server time.

| Stamp / duration | Clock | Carried in |
|---|---|---|
| `t_c0` capture start of the chunk's first sample | client | `X-Capture-Start-Ts` header, echoed in `capture_start_ts` |
| `t_send`, `t_resp`, `t_ui` | client | recorded by the frontend (A8) and the evaluation harness (A12) |
| `inference_ms = t_m − t_r` (queueing + features + model) | server | `TrackingUpdate.timings` |
| `alignment_ms = t_al − t_m` (aligner + tracker) | server | `TrackingUpdate.timings` |
| `server_total_ms = t_s − t_r` (`t_s` when the body is finalised) | server | `TrackingUpdate.timings` |

Derived figures:
- buffering = `t_send − t_c0`;
- transport = `(t_resp − t_send) − server_total_ms`;
- interface update = `t_ui − t_resp`;
- **end-to-end** = `t_ui − t_c0`.

The receipt-based SRS figure is reported alongside, as `server_total_ms` plus the transport and interface times. All figures are tagged with `provider_kind` and `provider_id`. A temporary provider's figures are never presented as the final model's.

### 3.7 Passage and display-text contract (A2 implements)

- The API returns each Ayah's **verbatim canonical `display_text`**, plus each word's `start_offset`/`end_offset` into it. The frontend wraps word spans by slicing that string. It never rebuilds the Ayah from words, so pause and annotation marks between words survive.
- Offsets are Unicode code points. A read-only check of the canonical file on 2026-12-18 found 0 characters outside the Basic Multilingual Plane, so they equal JavaScript UTF-16 offsets. A2 adds a test for this.
- `text_norm` is **never sent** to the client (tested).

### 3.8 Provider selection configuration

`RecognitionSettings`:
- `provider_id` and `provider_kind` are set together, or both `null` (no provider; API-02 answers 503 `PROVIDER_UNAVAILABLE`);
- `timeout_ms` is required, with **no default**: the value is chosen in A6.

`validate_recognition_settings(settings, APP_ENV)`:
- refuses `SCRIPTED` in `production` and `staging`;
- fails closed on an unknown environment name.

Both rules are tested. The YAML wiring and provider registry are A6/A7 work, and `config/default.yaml` is unchanged.

---

## 4. Shared status vocabulary

There is one application status vocabulary for the tracker, the API and the UI. `frontend/src/api/contracts.ts` mirrors it value for value, and a test enforces this.

| `TrackingStatus` | Meaning | Highlight | Reported with |
|---|---|---|---|
| `WAITING` | waiting for audio or for an operation to proceed: session start, after resume, or no recitation speech in the newest audio | keep (none, or a resumed position) | API-03 200; API-02/04/12 `latest_status` |
| `POSITION_AVAILABLE` | confirmed position (τ, μ and `D-027` passed) | **moves** to `position` | API-03 200 |
| `UNCERTAIN` | insufficient evidence, or an unresolved identical Ayah | keep last valid | API-03 200 |
| `OFF_PASSAGE` | sustained speech not matching the passage | keep | API-03 200 |
| `PAUSED` | **the user deliberately paused** recitation (API-11) | keep | API-11/04 `latest_status`; never from a chunk |
| `INVALID_AUDIO` | chunk content or format unusable | keep | API-03 **400/415/422** `ErrorBody.recitation.status` |
| `PROCESSING_ERROR` | preprocessing, provider, alignment or tracker failure | keep | API-03 **500/503** `ErrorBody.recitation.status` |

**Only `POSITION_AVAILABLE` may advance the confirmed highlight.** Every other status retains the last valid highlight (`D-006`).

`UNPROCESSED` (SRS Algorithm 1) is the local initial value inside one call and is never returned.

**Other enums:**
- **Session state:** `CREATED` (no chunk yet), `ACTIVE`, `ENDED`, `EXPIRED`. A deliberate pause is a tracking status inside an `ACTIVE` session, not a session state.
- **Internal only** (never reach the UI): `RecognitionStatus`, `AudioActivity`, `EvidenceKind`, `UnitType`.

**Processing outcomes vs HTTP errors (`D-033`).** The application status says *what happened to the recitation*; the HTTP status says *whether the request was processed*:
- HTTP 200 is used only for a processed chunk, and only with `PROCESSED_CHUNK_STATUSES`: `POSITION_AVAILABLE`, `UNCERTAIN`, `WAITING`, `OFF_PASSAGE`. Enforced in the `TrackingUpdate` schema.
- A failed chunk is an HTTP error. Once its sequence number has been accepted, its `ErrorBody.recitation` carries the application status (`INVALID_AUDIO` or `PROCESSING_ERROR`, which must match the error code's category) and the retained `last_valid_*`.
- Success is therefore never reported when the provider failed.

**How a chunk becomes a response (A6 pipeline, in order):**

| Step | Outcome | HTTP | `error_code` | Sequence consumed? |
|---|---|---|---|---|
| 1 | unknown session | 404 | `SESSION_NOT_FOUND` | no |
| 2 | session ended/expired, or deliberately paused | 409 | `SESSION_NOT_ACTIVE` / `SESSION_PAUSED` | no |
| 3 | header missing or invalid | 400 | `MISSING_HEADER` / `INVALID_HEADER` | no |
| 4 | `Content-Type` not `audio/L16;rate=16000;channels=1` | 415 | `UNSUPPORTED_AUDIO_FORMAT` | no |
| 5 | body over the A6 limit | 413 | `PAYLOAD_TOO_LARGE` | no |
| 6 | sequence gap or duplicate | 409 | `SEQUENCE_GAP` / `DUPLICATE_SEQUENCE` | no |
| 7 | body not whole 16-bit samples | 400 | `MALFORMED_AUDIO` (+ `recitation`) | yes |
| 8 | empty body, or provider says unusable | 422 | `EMPTY_AUDIO` / `UNUSABLE_AUDIO` (+ `recitation`) | yes |
| 9 | provider unavailable or timed out | 503 | `PROVIDER_UNAVAILABLE` / `PROVIDER_TIMEOUT` (+ `recitation`) | yes |
| 10 | provider `ERROR`, preprocessing, aligner or tracker exception, other unexpected failure | 500 | `RECOGNITION_FAILED` / `PREPROCESSING_FAILED` / `ALIGNMENT_FAILED` / `TRACKING_FAILED` / `INTERNAL_ERROR` (+ `recitation`) | yes |
| 11 | provider `NO_SPEECH` | 200 | — (`WAITING`) | yes |
| 12 | provider `OK` | 200 | — (tracker: `POSITION_AVAILABLE`, `UNCERTAIN`, `WAITING`, `OFF_PASSAGE`) | yes |

After an error with a consumed sequence number, the client continues with the next number. A2 and A6 confirm the exact check order when the endpoints are implemented.

**Client-local states.** Microphone permission denied or unavailable, request in flight, and network failure or retry are frontend states (A5, A8, A10). They are not application statuses and are never sent by the backend.

---

## 5. REST API contract (REST only; no WebSockets)

All errors share one body: `ErrorBody {error_code, message (≤ 300 chars, no audio or personal data), details?, recitation?}`. A2 and A6 install a handler so that FastAPI's default validation response is also returned in this shape (`VALIDATION_ERROR`). Every schema rejects unknown fields. Every error code has exactly one HTTP status (`ERROR_CODE_HTTP_STATUS`, tested for completeness).

**Routing errors (`D-037`, 2026-12-25).** Two request-level codes were added after A10:
- `ROUTE_NOT_FOUND` (404): the path matches no route. This applies app-wide, including non-API paths such as `/`, because the backend serves no pages.
- `METHOD_NOT_ALLOWED` (405): the path exists but the method doesn't. The response keeps the standard `Allow` header listing the route's methods.

Both use the same `ErrorBody` with only `error_code` and `message`, never `details` or `recitation`. Neither is an `INVALID_AUDIO` or `PROCESSING_ERROR` code. Application 404s are unchanged: an unknown session is still `SESSION_NOT_FOUND`, and an unknown Ayah is still `PASSAGE_NOT_FOUND`. Any other framework `HTTPException` keeps FastAPI's default handling.

| ID | Method and path | Request | Success | Errors (`error_code`) | Built in |
|---|---|---|---|---|---|
| API-00 | `GET /health` | — | 200 (exists) | — | done |
| API-10 | `GET /api/v1/surahs` | — | 200 `SurahListResponse {surahs: [{surah_number, ayah_count, in_mvp_scope}], source}` | 500 | A2 |
| API-01 | `GET /api/v1/passages/{passage_id}` (`S:A-S:A`) | path | 200 `PassageResponse {passage_id, bounds, total_ayahs, total_words, ayahs[{ayah_id, display_text, first/last_position}], words[{passage_word_index, word_id, surah/ayah/word_index, display_text, start/end_offset}], source{name, version, sha256}}` | 404 `PASSAGE_NOT_FOUND`; 422 `INVALID_PASSAGE_ID`, `INVALID_PASSAGE_RANGE` (`D-016`), `OUT_OF_MVP_SCOPE` (`D-003`); 500 | A2 |
| API-02 | `POST /api/v1/recitation/sessions` | `{passage_id, resume_from_position?}` | 201 `SessionResponse {session_id, passage_id, state, provider{provider_id, kind, version, disclosure_label}, audio_format, latest_status, last_valid_position, last_valid_word_id, last_sequence_number}` | 404; 422; 503 `PROVIDER_UNAVAILABLE` | A6 |
| API-03 | `POST /api/v1/recitation/sessions/{id}/audio` | body: raw samples, `Content-Type: audio/L16;rate=16000;channels=1`; headers `X-Sequence-Number`, `X-Stream-Start-Ms` (required), `X-Capture-Start-Ts` (optional) | 200 `TrackingUpdate` (§3.5 fields + `session_id`, `message`, `provider_id`, `provider_kind`, `stream_start_ms`, `capture_start_ts`, `timings`; `error_code` always null) | 400 `MISSING_HEADER`/`INVALID_HEADER`/`MALFORMED_AUDIO`; 404; 409 `SESSION_NOT_ACTIVE`/`SESSION_PAUSED`/`SEQUENCE_GAP`/`DUPLICATE_SEQUENCE`; 413; 415 `UNSUPPORTED_AUDIO_FORMAT`; 422 `EMPTY_AUDIO`/`UNUSABLE_AUDIO`; 500 processing failures; 503 `PROVIDER_UNAVAILABLE`/`PROVIDER_TIMEOUT` | A6 |
| API-04 | `GET /api/v1/recitation/sessions/{id}` | — | 200 `SessionResponse` | 404 | A6 |
| API-05 | `POST /api/v1/recitation/sessions/{id}/end` | — | 200 `EndSessionResponse {session_id, state: ENDED, last_valid_*, audio_state_discarded: true}` | 404 | A6 |
| API-11 | `POST /api/v1/recitation/sessions/{id}/pause` | — | 200 `SessionResponse` (`latest_status: PAUSED`) | 404; 409 `SESSION_NOT_ACTIVE` | A6 |
| API-12 | `POST /api/v1/recitation/sessions/{id}/resume` | — | 200 `SessionResponse` (`latest_status: WAITING`) | 404; 409 `SESSION_NOT_ACTIVE` | A6 |
| API-06 | `POST /api/v1/recitation/sessions/{id}/progress` | bearer token; `{passage_id, last_valid_position}`, which must equal the session's own server-confirmed position (BR-12) | 200 `ReadingProgressItem` (word ID from the server) | 401 `ANONYMOUS_TOKEN_INVALID`; 404; 409 `PROGRESS_DISABLED`; 422 `POSITION_NOT_VALIDATED`; 503 `STORAGE_UNAVAILABLE` | A11 |
| API-07 | `GET /api/v1/reading-progress` | bearer token | 200 `{progress_enabled, items: [{passage_id, last_valid_position, last_valid_word_id, saved_at}]}` | 401; 503 | A11 |
| API-09 | `GET /api/v1/preferences` | bearer token | 200 `{text_size, contrast, stored}` (defaults when none saved) | 401; 503 | A11 |
| API-13 | `PUT /api/v1/preferences` | bearer token; `{text_size, contrast}` | 200 | 401; 422; 503 | A11 |
| API-14 | `DELETE /api/v1/reading-progress` | bearer token | 200 `{deleted_count}` | 401; 503 | A11 |
| API-15 | `POST /api/v1/anonymous-clients` | — (explicit opt-in) | 201 `{token, progress_enabled, retention_days}` (token returned once) | 503 | A11 |
| API-16 | `GET /api/v1/anonymous-clients/me` | bearer token | 200 `{progress_enabled, retention_days, last_activity_at}` | 401; 503 | A11 |
| API-17 | `PATCH /api/v1/anonymous-clients/me` | bearer token; `{progress_enabled}` | 200 (data kept) | 401; 422; 503 | A11 |
| API-18 | `DELETE /api/v1/anonymous-clients/me` | bearer token | 200 `{deleted: true}`; token invalidated | 401; 503 | A11 |

API-08 (reading history) is **not built**: `D-038` (11) keeps it out of A11. A11 error codes (`D-039`): `ANONYMOUS_TOKEN_INVALID` 401 with `WWW-Authenticate: Bearer` (the same answer for unknown, deleted and expired tokens), `PROGRESS_DISABLED` 409, `STORAGE_UNAVAILABLE` 503. The database is optional: reading and recitation work without it.

**Why the pause has its own endpoints.** A deliberate pause must reach the backend, not just the UI:
- The client stops capturing during the pause, so the audio before and after it is contiguous in stream time.
- Without a recorded boundary, the aligner could read the two sides as one breath. That would wrongly create `D-027` same-breath evidence.
- API-11 and API-12 record the boundary (`pause_boundary`).
- Audio sent while paused is refused with 409 `SESSION_PAUSED`.

**Rules:**
- **Audio body handling.** The audio body is read into memory, processed and discarded. It is never written to disk, the database or logs, never echoed, and never sent to a third party. No schema has an audio field (tested).
- **Provider disclosure.** `disclosure_label` is fixed per provider kind (validated):
  - `SCRIPTED`: "TEST MODE: scripted input, not speech recognition";
  - `TEMPORARY_BASELINE`: "Temporary recognition baseline: not validated; positions may be wrong";
  - `TRAINED_ACOUSTIC`: none.
- **Anonymous identity** (`D-004`), **decided by `D-038`** (A11): a random 256-bit token is issued by the server only after explicit opt-in. The browser keeps it in local storage and sends it only as `Authorization: Bearer`. The server stores only its SHA-256 hash. Data is deleted after 90 days without use. It is a bearer credential, not authentication, and cannot be recovered.
- **Transport.** HTTPS for any hosted build (NFR-06); plain HTTP only for local development.
- **OpenAPI draft.** `docs/api/openapi-v1-draft.json` is generated from a stub router whose handlers return 501. That router is **not mounted** in `backend.app.main` (tested), and a test fails if the committed draft drifts from the schemas.

---

## 6. Dependency rules

```
frontend/src/api/contracts.ts ──(REST JSON only)──► backend/app/api/v1
                                                       │  imports
                                                       ▼
backend/app/core/recognition_config ──► ml/tracking/vocabulary
backend/app/api/v1/schemas ───────────► ml/tracking/vocabulary
backend/app/api/v1/contract ──────────► ml/tracking/contracts (constants, InvalidAudioError)
                                                       │
ml/tracking/contracts ──► ml/tracking/vocabulary       │
            └───────────► ml/data/quran_passages (frozen; read-only types)
providers (A7/A9/Impl. Phase 2) ──► ml/tracking/contracts    (+ their own model libraries)
aligners/tracker (A4, Impl. Phase 2) ──► ml/tracking/contracts, ml/preprocessing/arabic_text (frozen)
```

**Rules (the first three are enforced by tests):**
1. `ml/tracking` imports only the standard library, NumPy, `ml.data.quran_passages` and itself: no model library, web framework or `backend` (AST import allowlist).
2. Aligner and tracker interfaces take only contract types and the passage (signature tests). `process()` takes no reference text.
3. The frontend contract has no imports and no model terms. It sees provider identity and disclosure only.
4. Model libraries are imported only inside provider modules. Swapping a provider is a configuration change plus the conformance suite.
5. Nothing in the application imports `ml.data.mualem_*`; dataset tooling stays separate (checked 2026-12-18).
6. Frozen modules are called, never modified.

---

## 7. Metric and policy checks made for A1

1. **The 85% accuracy target: an SRS numbering inconsistency, recorded and NOT resolved.**
   - **SRS §3.4 requirements table:** the 85% target is **NFR-02, Recognition Accuracy**: "At least 85% of evaluated test segments shall be aligned to the correct reference text segment", verified by "Compare model predictions against manually verified reference positions on a held-out test set." In that table NFR-07 is Privacy.
   - **SRS §6.5 test table** (and the traceability matrix): **NFR-07 is labelled "AI Tracking Quality"**. That row (NF-07) states no 85% figure; it says a numerical threshold is to be established before evaluation.
   - `ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §5.4.2 refers to the 85% metric as "NFR-07", following §6.5.
   - **The approved metric and target are unchanged:** ≥ 85% of evaluated test segments aligned to the correct reference text segment. It is a **final** target (`D-031`), and Implementation Phase 1 makes no accuracy claim.
   - Only the requirement **ID** is inconsistent in the SRS. This document does not resolve it; the project docs keep citing the requirement by its content until the user decides.
2. **Latency.** `D-026` is unchanged: p95 ≤ 2.5 s, `t_ui − t_c0`, including buffering, inference, alignment and the interface update, with real-time playback and no growing backlog. The clip-end delay is reported without a threshold.
   - The SRS's own figures also disagree: §3.4 NFR-01 says 2.5 s from receipt to interface update, while §6.5 NF-01 says 2 s from submission to result, excluding model loading.
   - `D-026` governs. §3.6 only fixes which clock each part is measured on.
3. **Anonymous storage.** Decided in A11 by `D-038` and `D-039` (opt-in only; no audio, transcripts or recognition output stored). API-08 (history) is not built.
4. **Audio privacy** is preserved throughout:
   - no audio field in any schema;
   - audio bytes and posteriors are excluded from `repr`, so logging a contract object writes no audio;
   - `close_stream` must discard audio;
   - no third-party speech service;
   - the scripted provider is blocked in production.
5. **Usability target.** The SRS §3.4 NFR-04 says ≥ 80%; §6.5 NF-03 says ≥ 90%. The plan uses 80%. Recorded as open (§10).

---

## 8. Changes relative to the original `PHASE1_APPLICATION_PLAN.md` §3–§5

The plan's §3–§5 have been updated to match these contracts.

| # | Original plan text | A1 contract (approved, `D-033`) | Why |
|---|---|---|---|
| 1 | statuses lack a "waiting" state; `UNPROCESSED` internal | **`WAITING`** added (waiting for audio or an operation); `UNPROCESSED` not in the vocabulary | SRS CIR-05; user decision |
| 2 | `PAUSED` = no speech detected | **`PAUSED` = deliberate user pause** (API-11/12); silence gives `WAITING` | user decision; the pause boundary protects `D-027` |
| 3 | provider `status`: `OK`, `NO_SPEECH`, `ERROR` | adds **`INVALID_AUDIO`** | explicit invalid-audio handling by providers |
| 4 | API-03: `INVALID_AUDIO`/`PROCESSING_ERROR` inside a 200 `TrackingUpdate` | **200 only when processed**; invalid audio 400/415/422; provider unavailable or timed out 503; unexpected failures 500; `ErrorBody.recitation` carries the application status | user decision: never report success when processing failed |
| 5 | API-03 body `application/octet-stream` (+ proposed `X-Audio-Format`) | **`Content-Type: audio/L16;rate=16000;channels=1`** (RFC 2586, big-endian); no extra header | user decision; a standard type can carry rate and channels |
| 6 | candidate field `end_word_index` | `end_position` (+ `start_position`, `skipped_positions`, `restart_from_position`) | one name for zero-based positions throughout |
| 7 | `TrackingUpdate.timings` "`t_r`, `t_m`, `t_al`, `t_s`" | server **durations** (`inference_ms`, `alignment_ms`, `server_total_ms`) plus echoed `capture_start_ts` | avoids subtracting across client and server clocks; `D-026` figure unchanged |
| 8 | revision field `stable_until_ms` only | adds `replaces_from_ms` | supports re-decoding providers without constraining CTC models |
| 9 | API-10 "Surah list" | no Surah names | the canonical file has no names; a sourced metadata file needs approval (§10) |
| 10 | no `uncertainty_reason` | added, required with `UNCERTAIN` | UI messaging and `D-027` evaluation without exposing candidates |
| 11 | API-06 body | position must equal the session's own last valid position | BR-12 enforced server-side |

---

## 9. Verification performed (2026-12-18)

- `pytest`: **193 passed**, 112 existing and 81 A1 contract tests. They cover:
  - the contract invariants and their rejection cases;
  - the import allowlist;
  - interface signatures (including `pause`/`resume`) and runtime-checkable protocols;
  - honest-capability conformance;
  - word-ID checks against the frozen Al-Fatiha map;
  - the production ban on the scripted provider;
  - the `Content-Type` acceptance and 415 rules;
  - one HTTP status per error code, and the Decision 2 HTTP policy;
  - HTTP 200 never carrying `INVALID_AUDIO`, `PROCESSING_ERROR`, `PAUSED` or an `error_code`;
  - `ErrorBody.recitation` matching its error category;
  - OpenAPI coverage and draft drift, and the router not being mounted;
  - frontend/backend vocabulary parity (statuses, session states, provider kinds, events, uncertainty reasons, error codes, processed-chunk statuses);
  - no audio fields and no `text_norm` in any schema;
  - `D-006` in the API schema.
- `ruff check .`: passed. `black --check` on all A1 Python files: passed. No frozen file was reformatted.
- `tsc --noEmit` (frontend): passed.
- **No Python type checker was run:** none is installed (§10).
- Frozen and protected files: hash-verified unchanged.

---

## 10. Open items (not blocking A1)

1. **SRS accuracy-requirement ID** (§7.1): NFR-02 (requirements table) vs NFR-07 (test table). Unresolved; the metric is unchanged.
2. **Surah names for API-10:** they need an approved, sourced metadata file (e.g. Tanzil's metadata, with its licence recorded), or the UI shows numbers only. Decide before or during A2.
3. **Values deferred to A6:**
   - provider timeout;
   - chunk duration and byte limits;
   - session inactivity expiry.

   No values are invented here.
4. **Python type checker:** adding mypy or pyright needs approval to install. "Type-checks pass" is met for TypeScript; Python contracts are checked at runtime by their invariants and tests.
5. **SRS internal inconsistencies:** latency (2.5 s vs 2 s; `D-026` governs) and usability (80% vs 90%).
6. **Frontend test runner and end-to-end tool:** deferred to A3, when the first component is written. Any candidate needs approval before install.
7. **Design-document terminology:** `ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §4.3–4.4 uses `paused` for silence and "NFR-07" for the accuracy metric. Both are mapped here (§3.5, §7.1), and that document is unchanged. Align it at its next approved revision.
