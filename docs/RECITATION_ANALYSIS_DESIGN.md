# Recitation analysis: lag findings, mistake analysis and Qari comparison

Status 2026-12-27. Research prototypes with synthetic tests. **Nothing here is validated on annotated audio, nothing is wired into the live application, and no frozen module was changed.** Every proposal that would change frozen code (A4 tracker, S3 aligner) or the live service (G10) waits for the user's approval (§2.4).

## 1. What already existed (not rebuilt)

| Capability | Where | Status |
|---|---|---|
| Microphone capture, 500 ms chunks, pause/resume privacy | `frontend/src/audio/` (A5) | implemented; manual checks pending |
| Session and chunk API | `backend/app/services/recitation_sessions.py` (A6) | implemented |
| Live highlight, only `POSITION_AVAILABLE` moves it | `frontend/src/recitation/liveHighlight.ts` (A8) | implemented |
| Position events with word IDs: skip, low match, restart | A4 tracker + F-04 contract | implemented |
| Mistake marks and list in the reader | `frontend/src/recitation/mistakeMarks.ts`, `reader/QuranReader.tsx` (F-05, F-06) | implemented (scripted TEST MODE in the app) |
| Real Arabic CTC model (C1) and offline pipeline | `ml/acoustic/e0_runner.py`, S3 `posterior_aligner.py` | offline only; **not in the live app** (G10) |
| E0 evaluation and annotation tools | `ml/acoustic/e0_*.py`, `annotation*.py` | implemented; headline waits for A-4 |

The live application still uses the scripted TEST MODE provider. Real recognition in the app needs G10, which follows the E0 report.

## 2. Why the highlight lags (investigation)

### 2.1 Measurements (dataset reference, validation reciters)

`python -m ml.analysis.lag reports/e0/e0-validation-20261227T064303Z.clips.jsonl`, over 1,726 ordinary single-Surah clips (statuses and positions only). The reference is each clip's dataset word range, so these are diagnostics, not headline results.

| Finding | Value |
|---|---|
| Clips never confirmed at all | 535 (31%) |
| …of which one-word clips | 35 of 35 (100%) |
| …of which two-word clips | 166 of 261 (64%) |
| First confirmation lands on the clip's first word | 0 clips; it lands on the second word in 868 of 1,191 confirmed clips |
| First confirmation, median | 3.5 s into the clip |
| End deficit (words behind the last word) | 0: 730 · 1: 285 · 2: 120 · 3+: 56 · none: 535 |
| Highlight steps | 1,329 single-word steps; 61 three-word jumps |
| Last highlight advance to clip end, median | 460 ms |
| Clips with an `OFF_PASSAGE` chunk at some point | 602 |

### 2.2 Causes, from the code (not changed)

1. **Confirmation needs about two words of evidence.** The A4 tracker confirms only when the candidate score is at least `min_score` = 2.0 (`ml/tracking/word_tracker.py`). The S3 aligner scores a perfectly matched word as 1.0 (`ml/acoustic/posterior_aligner.py`, module docstring). So a single word can never confirm, two words must both be near-perfect, and the first highlight appears only after the second word. This explains the never-confirmed short clips and the "second word" first confirmation.
2. **A word counts only once the reciter has moved on.** S3 marks a word *complete* when the path has passed its last letter and then entered later speech, or stayed quiet for `pause_ms` = 400 ms. The word being recited now therefore cannot be confirmed yet: a structural lag of about one word. At the end of an isolated Ayah clip with little trailing silence, the last word is never completed (285 clips end one word behind).
3. **Isolated-clip evaluation exaggerates both.** In live use the reciter continues to the next Ayah, so evidence keeps accumulating and the last word of an Ayah is completed by the next one. The clip-end figures are therefore pessimistic about mid-passage behaviour. The manual headline (0.5 s scoring points) measures this properly once A-4 exists.
4. **Offline timing is optimistic about model latency.** `E0Runner` runs the model once over the whole clip and then feeds the frames in 500 ms chunks, so each frame was computed with future audio. A live streaming model would see less context: E4 territory (G18).
5. **Leading off-passage audio.** 602 clips have an `OFF_PASSAGE` chunk, usually before the first word (silence or audio the passage does not contain). It delays the first confirmation further; it is not itself an error.

Provisional tuning (`D-050`) already showed that thresholds alone do not fix this: `min_score` 1.5 gained 3 points, and 1.0 broke the 2% off-passage limit.

### 2.3 Proposed improvements (each needs approval; status updated 2026-12-28)

| # | Change | Component | Expected effect | Risk / safeguard | Needs |
|---|---|---|---|---|---|
| L1 | **Provisional word completion**: treat the current word as complete when its last letter has a strong posterior, without waiting for the next word or 400 ms of quiet | S3 aligner (frozen S1–S6 code) | removes about one word of structural lag | premature confirmation inside restarts; keep `D-027` evidence rules unchanged; validate on the headline | **Approved (`D-054`) and implemented** as an opt-in setting (`provisional_complete_logprob`, off by default); synthetic tests incl. all six `D-027` pairs pass; grid run pending |
| L2 | **Evidence-normalised confirmation**: confirm on the mean credit of the last *n* words plus the margin, instead of a fixed summed score of 2.0; allow the first word of a session when its credit and margin are high | A4 tracker (frozen) | first highlight on the first word; short Ayahs confirmable | must keep `D-027` (stricter repeat margin) and the 2% T3 limit; validate on the headline | **Approved (`D-054`) and implemented** as an opt-in setting (`normalised_min_mean` / `normalised_min_score`, off by default; never for skips, jumps or copies); grid run pending |
| L3 | **`pause_ms` in the tuning grid** (config only, no code change) | S3 config | shorter quiet before completion | same selection rule (S6 §11.2, `D-045`) | **Approved (`D-053`) and run** (`e0-tuning-20261228T075351Z`): no configuration meets ε; 250 ms adds about +0.7 exact and +2–5 coverage points with +1.4–2.8 FCR points on set A, and +0.4 exact on set B; marginal, defaults unchanged |
| L4 | **Windowed incremental inference**: run the model on a sliding window (left context plus the new 0.5 s chunk) instead of the whole clip | runner / live provider | realistic live behaviour; bounded CPU | needs measurement on this laptop; part of E4 | **Implemented** as `ml/acoustic/sliding_window.py` (used by the disabled live provider); offline compute latency measured in §8.3. Live use needs G10; streaming evaluation is E4 (G18) |
| L5 | **Headline-based re-selection** of any of the above | evaluation | real evidence for each change | defaults stay until a configuration meets every limit | A-4 annotations |

Recommendation: decide L1 and L2 together after the manual headline exists, because only the headline can show whether they reduce lag without new false confirmations. L3 can run earlier.

### 2.4 Approval requests arising from this document

1. L1: allow a change to the S3 aligner's word-completion rule, tested on synthetic posteriors and then on the validation headline.
2. L2: allow a change to the A4 tracker's confirmation rule, with `D-027` unchanged.
3. L3: allow a provisional tuning run that adds `pause_ms` to the grid.
4. Q1: allow the Muaalem **validation** reciters (4, 12, 27) to serve as research references for the Qari comparison prototype (§4), offline only, never redistributed, never shown as "the correct Qari".
5. G10 (existing gate): connect the real model to the live application, after the E0 report.

## 3. Mistake analysis (`ml/analysis/mistakes.py`)

### 3.1 Observation format

Each observation names the canonical word and says how strong the evidence is:

| Field | Meaning |
|---|---|
| `word_id`, `position` | stable Quran word ID (`surah:ayah:word`) and passage position |
| `category` | `WORD_OMISSION`, `WORD_SUBSTITUTION`, `WORD_REPETITION`, `LETTER_DIFFERENCE`; `PRONUNCIATION_DIFFERENCE` and `POSSIBLE_TAJWEED` are named but **never emitted** |
| `evidence` | `POSSIBLE` (everything today), `INFORMATION` (restart: not a mistake), `CONFIRMED_TEXT_ERROR` (only with a `ValidationRecord`; none exists) |
| `expected_text` | the canonical Tanzil display text, unchanged |
| `recognised` | the greedy letter reading of the word's segment, when letter evidence is used |
| `score`, `calibrated` | uncalibrated evidence strength (nats); `calibrated` is always false |
| `feedback` | one short sentence about evidence, never about proficiency (`D-007`) |
| `letters` | letter-level edits (substitute, omit, insert) |

### 3.2 Sources

1. **Tracker events** (`from_tracker_events`): skip → possible omission; low match → possible substitution or unclear recognition; restart → information. Word IDs are checked against the passage, never guessed.
2. **Letter posteriors** (`from_letter_evidence`): words are force-aligned to the model's letter posteriors (`ml/analysis/forced_alignment.py`, CTC Viterbi over the known words; separator folded into blank). For each letter, the margin of the expected unit over the best other letter is measured; the segment is also read freely (greedy CTC). A word is reported **only when both** disagree with the expected text beyond explicit thresholds (no defaults). Weak letters whose free reading still matches give no observation, so uncertain recognition is never turned into a mistake.

Pronunciation and Tajweed are not attempted: Muaalem has no pronunciation or Tajweed labels for this project, and no expert-annotated set exists (`capabilities()` says so).

### 3.3 Not connected

The module is offline. Showing its observations in the app needs (a) G10 (a real provider in the live service), (b) an approved A1 contract extension to carry observations, and (c) a validation result. Until then the app shows only the existing F-04 position events, now labelled with their evidence level (§5).

## 4. Selected-Qari reference comparison (`ml/analysis/reference_comparison.py`)

**Method** (so voice, speed and style are not counted as mistakes):
1. The user's recitation and the reference are both force-aligned to the same canonical words.
2. Each word is compared on its CTC letter **posteriorgram**, with DTW over a per-frame inner-product distance, normalised by path length. Waveforms and spectra are never compared.
3. Word durations are divided by each reciter's own median word duration, then compared. A ratio outside an explicit range is a possible **timing** difference (for example a held vowel), not a Tajweed ruling.

**Gate.** References must be registered with dataset, revision, licence status and an approval reference. The registry is **empty**: no reference recitation is approved for this use. References hold no audio, and posteriors are computed at run time and never stored or redistributed.

**Blockers.** Approval Q1 (§2.4) or another permitted reference source; an evaluation design with expert judgements of "different from the reference"; then validation. Muaalem's own word timings are not used as references: the project's references come from the approved annotation workflow or forced alignment, never invented.

## 5. Frontend changes

In the reader's marked-words list (`frontend/src/reader/QuranReader.tsx`, `recitation/mistakeMarks.ts`). No contract change:
- every entry shows its **evidence level** in words: "Possible, not confirmed" (not heard, unclear match) or "Information, not a mistake" (went back);
- a **"Why?"** explanation opens under each entry;
- a **session feedback summary** ("Feedback this session: 2 possible issues (not confirmed), 1 note.");
- a standing line: "Not assessed yet: pronunciation, Tajweed and comparison with a reference Qari".

A Qari selector was **not** added: there are no approved references, and a control that cannot do anything would suggest a capability that does not exist. It is added when §4's gate opens.

## 6. Data, labels and metrics needed

| Capability | Data needed | Exists? | Metric |
|---|---|---|---|
| Position tracking | manual word boundaries (A-4) | protocol and tools ready; annotators pending | chunk-level word-position accuracy, coverage, FCR (S6, `D-045`) |
| Word omission / substitution | recitations with deliberate or natural mistakes, labelled per word | **no** | precision and recall per category; false-mistake rate on correct recitation |
| Letter differences | letter-level error labels | **no** | letter-level precision and recall; false-alarm rate per 100 correct words |
| Pronunciation | phonetic labels or expert judgements | **no** | expert agreement (kappa) |
| Tajweed | expert Tajweed annotations per rule | **no** | per-rule precision and recall with expert inter-rater agreement |
| Qari comparison | approved references; expert "differs from reference" judgements | **no** | agreement with expert judgements |

The first measurable step is the **false-mistake rate on correct recitation**: Muaalem validation reciters are expert readers, so any observation on their audio is very likely a false alarm. That needs only the A-4 references, not new labels, and it would calibrate the letter-evidence thresholds. Muaalem is not assumed to contain mistakes or pronunciation labels.

## 7. Tests

`ml/tests/test_analysis.py` (18 synthetic tests):
- forced alignment ordering, segments, repeated letters and bad inputs;
- event observations and refusal of mismatched word IDs;
- no observation for a correct reading or for weak-but-matching letters;
- letter difference and word substitution detection;
- confirmed evidence only with a validation record;
- pronunciation and Tajweed never emitted;
- registry gate, pace-invariance, timing and pronunciation differences, refusals;
- the lag summary.

`frontend/src/reader/mistakeMarks.test.tsx` has 4 new tests: evidence labels, explanations and counts, the not-assessed line, and the Quran text unchanged.

## 8. Real-time candidate work (2026-12-28; `D-052`, open)

### 8.1 G10 candidate provider

- `backend/app/services/ctc_provider.py` (`ctc-baseline`) wraps the E0 model behind the existing `RecognitionProvider` interface and emits frame posteriors.
- The registry factory always refuses it with a configuration error until G10 is approved. The application never substitutes the scripted provider for it.
- The live session builder still uses the A4 text aligner. `select_aligner()` is the G10 wiring step, written but **not called**.
- 26 tests are in `backend/tests/test_ctc_provider.py`.

### 8.2 Incremental windows, not true streaming

wav2vec2 is not a streaming model.

`ml/acoustic/sliding_window.py` re-runs the model on the left context plus each new 0.5 s chunk. It emits only the frames for the new audio, so the posteriors join up without overlap. This is incremental-window inference, not streaming. Each run repeats the work for the context.

### 8.3 Offline latency on this laptop

**Run:** `python -m ml.acoustic.window_benchmark --clips 10 --contexts 2 4`, saved as `reports/latency/window-latency-20261227T210003Z.json`.
- Audio: 30 validation clips (144 s), with the headline clips held out.
- Hardware: i5-6300U, PyTorch CPU, 2 threads.

| Left context | Window | Inference p50 / p95 | Alignment p50 / p95 | Tracking p95 | Compute per 0.5 s chunk p50 / p95 |
|---|---|---|---|---|---|
| 2 s | 2.5 s | 1,040 / 1,571 ms | 33 / 55 ms | 0.1 ms | 1,074 / 1,635 ms |
| 4 s | up to 4.5 s | 1,189 / 1,908 ms | 31 / 47 ms | 0.1 ms | 1,216 / 1,941 ms |

**Result: it does not keep up in real time.** Each 0.5 s chunk takes about 1.1 s of compute, so a live session on this laptop would fall further and further behind.

The benchmark's `estimated_highlight_delay_s_p95` (2.14 s and 2.44 s) assumes no queue, so **it is not valid here and must not be quoted**. Nothing here is a `D-026` end-to-end measurement: capture, network and browser time are not included.

Almost all of the time is model inference. Alignment and tracking are small.

Options, each needing a decision:
- a GPU (`D-032` hardware, cloud spending);
- a longer step, for example 1 s chunks, which trades update rate for throughput;
- less left context;
- a smaller model (a new model gate).

### 8.4 L1 and L2

- **L1** (provisional word completion) changes the frozen S3 aligner.
- **L2** (evidence-normalised confirmation instead of the fixed summed score of 2.0) changes the frozen A4 tracker.

Both were approved on 2026-12-28 (`D-054`) and added as opt-in settings that are off by default, so earlier behaviour is unchanged. Tests are in `ml/tests/test_lag_candidates.py`. L3 is available as a disabled tuning candidate (`e0_tune --l3-approval`; tests in `ml/tests/test_acoustic_e0_tune.py`).

**Tuning result (2026-12-28, `reports/e0/e0-tuning-20261228T110959Z`, 24 configurations, validation set A then check set B, 300 clips each, headline clips excluded).** No configuration meets ε 5% and ε₃ 2%, so none is selected and the defaults stay. `D-027` violations: 0 in all 24.

| Set A | Exact | Coverage | FCR | T3 (wrong-passage) FCR |
|---|---|---|---|---|
| Default (L1 off, L2 off, 2.0 / 1.0) | 43.0% | 63.7% | 32.5% | 0.7% |
| Best L1 only (L1 0.7, 1.5 / 0.5) | 46.0% | 69.0% | 33.3% | 1.0% |
| Best L2 only (1.5 / 0.5) | 50.3% | 79.7% | 36.8% | **20.0%** |
| L1 + L2 (best) | 51.7% | 82.0% | 37.0% | **36.3%** |

On set B the best L1-only configuration gave 49.7% exact, 66.7% coverage, T3 1.7% (default: 46.3%, 60.7%, 1.3%).

**Reading:** L2 raises coverage by confirming on weaker evidence, and it confirms many positions in the wrong passage (T3 20–36%, against a 2% limit). It is unsafe and must stay off. L1 alone gives a small gain (+3 points exact) within ε₃ but not ε. Both stay opt-in candidates. Re-select on the headline after A-4.

### 8.5 Live Tajweed hook

See `docs/TAJWEED_ASSESSMENT.md` §7. It is off in the live app.

## 9. Evidence levels and learner validation (2026-12-28)

| Level | What it shows | What exists now |
|---|---|---|
| 1. Synthetic tests | The code follows its rules: confirmations, `D-027`, gates, wording | Python and frontend suites (see `PROJECT_STATE.md`) |
| 2. Expert recordings, offline | Behaviour on correct expert recitation: false alarms, lag, measurement spread | E0 validation diagnostics; the `D-050`, `D-053` and `D-054` tuning runs; the Tajweed study; latency benchmarks |
| 3. Live microphone | The app follows a live voice in the browser, with real latency | **Partly done** (G10, `D-055`): validation recitation streamed at real-time pace through the API and through the real UI in headless Chrome (fake microphone). **Not yet done with a physical microphone or a live reciter** (`FINAL_TESTING_GUIDE.md` FT-17, LR-01 to LR-15) |
| 4. Learner recitation | Tracking and mistake detection on non-expert reciters, including real mistakes | **Not done**: no consented learner audio |
| 5. Qualified Tajweed assessment | Whether Tajweed feedback agrees with teachers | **Not done**: `D-007`; no reviewers |

Not claimed:
- the 85% target: needs the A-4 headline under S6, and later the test set (G19);
- detection of all Tajweed mistakes: only the MVP length checks exist (`TAJWEED_ASSESSMENT.md` §5.5);
- live real-time performance: nothing has been measured live.

**Proposed learner validation:**
1. Recruit about 10 to 20 consenting learners of mixed level, with consent and storage under S7 / `D-042`.
2. Each records 3 short Surahs (for example 110, 112 and 114) twice: once as normally read, and once with 3 to 5 scripted deviations (skip, repeat, substitution, restart, a shortened madd).
3. ANN-1, ANN-2 and ADJ label word timing and the deviations, using the A-4 protocol and an added deviation field. A qualified teacher labels the madd sites.
4. Measure:
   - chunk-level position accuracy and coverage (S6);
   - false confirmations;
   - per-deviation detection rate and false-alarm rate;
   - Tajweed false alarms and detection per rule;
   - each with confidence intervals.
5. Fix thresholds on half of the speakers and report on the other half. Never tune on the reporting half.
