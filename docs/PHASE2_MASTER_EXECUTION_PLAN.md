# Implementation Phase 2: Master Execution Plan

Written 2026-12-26. **Status: plan, awaiting the user's review.** Documentation only.

**Progress, 2026-12-26 (2):** E0-1 to E0-4, and the E0-5 loader interface, are **implemented and tested synthetically** (user-approved batch). The MLflow design for G11 is written (`docs/MLFLOW_TRACKING_DESIGN.md`; `D-009` still open). Details: E0 review §17–§20. No gate in §3 was passed by this work.

> **What this plan does and does not do.**
> - It organises Implementation Phase 2 (real AI recognition) from E0 to E4, plus two research workstreams: reference-Qari comparison and pronunciation/Tajweed.
> - It **authorises nothing.** No download, install, audio processing, inference or training was done to write it. Every approval gate in §3 still needs the user's explicit decision.
> - The experiment order **E0 → E1 → E1-abl → E2 → E3 → E4** is unchanged (`D-028`, design doc §3.4). All decisions `D-021`–`D-043` stay in force. `D-030` (Quran-Lab Zipformer excluded) and `D-007` (no Tajweed claims) are preserved.
> - Implementation Phase 1 stays **Implementation Complete — Manual Verification Pending**. Phase 2 work does not change that status.
> - The 85% position-accuracy and 2.5-s p95 latency figures are **final targets, not results**.

Main sources: `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` (the design doc), `docs/PHASE2_READINESS_REVIEW.md`, `docs/S6_EVALUATION_PROTOCOL.md`, `docs/S7_AUDIO_STORAGE_AND_PRIVACY_PLAN.md`, `docs/E0_MODEL_READINESS_REVIEW.md`, `docs/E0_MANUAL_ANNOTATION_PROTOCOL.md`, `docs/DATASETS.md`, `docs/DECISIONS.md`, and the code in `ml/acoustic/`, `ml/tracking/` and `backend/app/services/`.

## 1. Where Phase 2 stands (checked in the code, 2026-12-26)

| Component | Where | Evidence level |
|---|---|---|
| Letter units `ar-letters-v1` (S1) | `ml/acoustic/letter_units.py` | implemented, tested synthetically |
| CTC targets with word IDs (S2) | `ml/acoustic/ctc_targets.py` | implemented, tested synthetically |
| Posterior (frame-probability) aligner (S3), including the six `D-027` pairs | `ml/acoustic/posterior_aligner.py` | implemented, tested synthetically. **Not wired into the live session service**, which uses the A4 `TextTokenAligner` by default (`backend/app/services/recitation_sessions.py:234`; the aligner can be injected) |
| Metrics (S4) and the S6 statistics fixed by `D-040` | `ml/acoustic/metrics.py`, `ml/acoustic/protocol_stats.py` | implemented, tested synthetically |
| Evaluation inputs (S5), metadata only | `ml/acoustic/eval_inputs.py` | implemented, tested on synthetic and manifest metadata |
| Evaluation protocol (S6) | `docs/S6_EVALUATION_PROTOCOL.md` | adopted (`D-040`). Q1a, Q1b, Q2 and Q15 values **proposed, not final** (E0 review §14) |
| Storage and privacy plan (S7) | `docs/S7_AUDIO_STORAGE_AND_PRIVACY_PLAN.md` | written; **`D-042` awaiting approval** |
| Model-vocabulary mapping, keeping the CTC blank intact | `ml/acoustic/ctc_vocab.py` | implemented, tested synthetically |
| Offline E0 runner behind a replaceable model interface | `ml/acoustic/e0_runner.py` | implemented, tested with a stand-in model. **No real model** |
| Recognition provider interface (tokens or frame posteriors) | `ml/tracking/contracts.py` | implemented (A1). Only the scripted TEST MODE provider exists |
| Manual annotation protocol | `docs/E0_MANUAL_ANNOTATION_PROTOCOL.md` | **proposed**; no annotation done |
| Real acoustic model | — | **none.** No ML runtime installed, no weights downloaded |
| Audio-tested, evaluated or manually verified Phase 2 functionality | — | **none** |

**Data and permissions:**
- Muaalem: P-R granted on the user's report (`D-043`); P-T, P-D and P-C not granted (`D-025`, `D-029`).
- On disk: 11 Juz 30 shards (7 training and all 4 test Mushafs), 3.65 GB. No validation audio.
- Training-reciter audio: labelled smoke tests only (`D-043` (3)).

**Hardware:** Dell Latitude 3470, Intel i5-6300U (2 cores), about 16 GB RAM, Intel HD 520, **no NVIDIA GPU**. C: 8.99 GB free, D: 7.17 GB free, on the same SSD. `D-032` (hardware and cloud) is still reserved and undecided.

## 2. Roadmap and dependencies

```
            ┌──────────── gates G1–G9 ────────────┐
E0  off-the-shelf CTC (inference only) ──► E0 report ──► (G10) optional live-app provider demo
            │
            │ needs: G12 hardware/cloud, G13 P-T training data, G14 encoder licence,
            │        G11 experiment tracker, G15 training storage
            ▼
E1  letter CTC fine-tuning ──► E1-abl (A4 text aligner on E1 outputs; no training)
            │
            ├──► E2  phoneme CTC (also G16 phonetiser licence and unit choice)
            ├──► E3  Whisper comparison (G17 checkpoint licence and scope clarification)
            ▼
E4  streaming encoder (G18: only after E1 meets its targets, plus separate approval)
            │
            ▼
Final: test-set annotation (G19) → one frozen test run per configuration → final report

Parallel research tracks (documents only until approved): Q (reference Qari), T (pronunciation/Tajweed)
```

Hard dependencies:
- **E1 cannot start** without permitted training data (P-T), a weight-licensed encoder and GPU compute. None exists today.
- **E1-abl, E2 and E4 depend on E1.** E3's evaluation depends on E0's harness and on validation references.
- **No 85% claim** is possible without the manually annotated **test** references (G19) and a frozen configuration.

## 3. Approval gates

Each gate lists what needs approving, why, the options, a recommendation, and the cost of delay. Gates already decided are not asked again (`D-043`: Muaalem P-R, training-reciter smoke tests, validation re-download preparation, small letters, Uthmani limitation).

### 3.1 Gates for E0

| Gate | What needs approval | Why | Options | Recommendation | If delayed |
|---|---|---|---|---|---|
| **G1** | Accept the C1 weight-licence evidence for **non-commercial research inference** | No source gives an explicit licence for the XLSR-53 weights; the BABEL terms are undetermined (E0 review §13) | (a) accept the evidence for research inference only, with the gaps documented; (b) require a written answer from Meta; (c) look for an Arabic CTC model with an explicit weight licence | (a), with the gaps recorded in the model register and in every report | E0 can't start; everything downstream waits |
| **G2** | The safe-loading route | Unrestricted pickle loading is refused | (a) safetensors pinned to commit `ae71c69…`, checksum-verified (E0 review §13.5); (b) (a) plus a cross-check against the pickle under `weights_only=True` (a second 1.26 GB download) | (a); (b) only if an examiner would want it | Model download blocked |
| **G3** | The S7 plan as `D-042` (at least D-S7-2, -3, -5 and -7) and the storage destination `data/raw/muaalem/muaalem-annotated-v3/` | `D-043` (4) waits for storage approval | approve as written, or amend | approve; the location is not cloud-synced or backed up (E0 review §15) | Validation download blocked |
| **G4** | Download the three validation Juz 30 shards (Mushafs 4.0, 12.0, 27.0; about 0.8–1.1 GB) | Each download needs separate approval (S7 §4.1) | approve, or defer | approve after G3 | No validation audio, no annotation, no E0 numbers |
| **G5** | Delete the stale 73.4 MB partial download | It holds audio bytes and is unusable | delete, or keep | delete, under the S7 procedure | Minor clutter only |
| **G6** | S6 values Q1a, Q1b, Q2 and Q15, plus the "no configuration meets ε" reporting rule | `D-040` leaves them open; the scoring code needs them | as proposed (E0 review §14): 0.5-s grid, latency-free, ε = 5%, ε₃ = 2%, k = 1; or other values | approve as proposed, or set your own | Scoring code can be built with explicit parameters, but no headline can be computed |
| **G7** | Annotation decisions A-1 to A-7 (protocol, tool install, temporary WAV export, annotators, agreement levels, `.gitignore`, schedule) | Headline references must be manual (`D-040`) | as proposed, or amended | approve; the user names the annotators | E0 can report only diagnostic, dataset-reference figures |
| **G8** | Install a CPU-only ML runtime: PyTorch (CPU), `transformers`, `safetensors` | Significant dependencies; licences to record | approve; or an ONNX route (not recommended for E0) | approve, after a free-space check. Size not measured; expect a few GB | No real inference |
| **G9** | Download the C1 model files (`model.safetensors` 1,262,016,532 B, plus the configuration and vocabulary JSON) at commit `ae71c69…` | Model downloads need approval | approve, or defer | approve after G1, G2 and G8 | No real inference |
| **G10** | Wire posterior-output providers into the live session service (choose `PosteriorAligner` when the provider emits frame posteriors) | It changes how the application selects its aligner. The scripted TEST MODE path must keep working | approve a design before coding; or keep E0 offline only | defer until after the E0 report; latency on this CPU is unknown | Only the live demo of a real model waits; offline E0 is unaffected |

### 3.2 Gates for E1 and later

| Gate | What needs approval | Why | Options | Recommendation | If delayed |
|---|---|---|---|---|---|
| **G11** | Experiment tracker (`D-009`, open since 2026-11-21) | Run metadata must be logged (design doc §8 item 6) | MLflow (local-first) or W&B (hosted) | **MLflow, local**: D-S7-9 forbids uploading audio-derived data to a hosted tracker | E1 can't start. E0 can use plain JSON run records |
| **G12** | Hardware and cloud GPU (`D-032`, reserved), and any cost | No NVIDIA GPU here; training a 300M-parameter encoder on CPU is impractical | free Colab (availability not guaranteed), paid Colab or another cloud provider, or university hardware | decide after E0, once the CPU inference cost is measured; any paid option needs your spending approval | E1–E4 blocked |
| **G13** | Training data with P-T rights | `D-025`: no training on Muaalem; `D-043` excludes P-T | (a) confirm that the owners' permission covers fine-tuning (no new contact needed if it does); (b) an alternative dataset with documented P-T | (a) if true; otherwise search for (b) | E1, E2 and E4 blocked |
| **G14** | Encoder weight licence for E1 (XLS-R-300M **UNRESOLVED**; Wav2Vec2-BERT 2.0 MIT-tagged; wav2vec2-base not reviewed) | Design doc §3.5 and §8 item 3 | research each; or reuse C1's base | decide after G1, which settles the same kind of question | E1 blocked |
| **G15** | Storage for training audio | Full Muaalem is about 97 GB; the train split alone doesn't fit on 9 GB free | shard-by-shard on this machine, an external drive, or cloud storage (needs P-T coverage of a cloud transfer) | decide together with G12 | E1 blocked |
| **G16** | E2 phoneme inventory and phonetiser licence (`quran-transcript`), or the dataset's `phonemes` field | Design doc §7.2 item 2, §8 item 4 | QPS phonemes or another inventory | research first (autonomous), then decide | E2 blocked |
| **G17** | E3 scope and Whisper checkpoint licence | **Scope differs:** the design doc defines E3 as "Whisper-base-class model for **clip identification only**", while the master prompt describes a full aligned comparison | (a) keep the design doc's scope; (b) widen it to the full comparison, using the same evaluation protocol | (b) is more informative, but it changes an approved definition, so it needs your decision | E3 blocked |
| **G18** | E4 eligibility | Design doc §3.4: "after E1 meets targets; separate approval" | proceed only when E1 meets them; or approve E4 as an exploratory engineering task without the target condition | keep the condition; that's the approved rule | E4 waits |
| **G19** | Test-set annotation: size and timing | Required for any 85% claim (S6 §2.1, Q8) | under the same protocol, sized from the validation interval widths | decide after E0 validation results | No final claim possible |
| **G20** | SRS questions Q9 (NFR-02 vs NFR-07) and Q14 (SRS wording vs `D-040`) | Must be settled before the final evaluation is presented as aligned with the SRS | update the SRS wording, or record a mapping note | decide before the final report | Final report wording only |

### 3.3 Gates for the research tracks

| Gate | What needs approval | Recommendation |
|---|---|---|
| **G21** | Acquiring reference-Qari audio, with licence and reciter permissions | only after the track Q proposal (§6.1) is reviewed |
| **G22** | Expert-labelled pronunciation or Tajweed data, and any feedback feature | only after the track T proposal (§6.2) is reviewed; `D-007` stays in force |

## 4. Milestones

Effort estimates are **rough working-time estimates, not measurements**. Compute times are unknown until measured.

### E0: Off-the-shelf Arabic CTC evaluation

**Objective.** A real acoustic baseline through the existing harness: model → `ctc_vocab` mapping → `PosteriorAligner` → `PassageWordTracker`. Model: `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` (C1), loaded from the safetensors file at commit `ae71c69…` (parent `af46c2d8…`).

**Done already:** the E0 review §1–§16 (candidates, licensing evidence, safe-loading procedure, mapping design), the vocabulary mapping, the offline runner, the S6 statistics and the annotation protocol.

**Tasks (in order):**

| # | Task | Gate | Kind |
|---|---|---|---|
| E0-1 | **Scoring-point outcome classifier** (S6 §14 gap 1): schedule, lookup of the applicable decision, the class taxonomy (`CORRECT`, `NEAR`, `WRONG`, `ABSTAINED`, …, and the `D-027` classes). **Every parameter is passed explicitly; no default values are chosen** | none for the code; G6 to use it | audio-independent. **Done 2026-12-26:** `ml/acoustic/scoring_points.py`, 25 tests |
| E0-2 | **Test-reciter guard** in clip loading: refuse test-reciter clips unless a frozen test run is registered (`D-043` (3)) | none | audio-independent. **Done 2026-12-26:** `ml/acoustic/run_guard.py`, wired into `e0_runner.py`; 34 tests |
| E0-3 | **Annotation tooling:** seeded selection-manifest generator (metadata only), label-file validator (annotation protocol §6.4), reference-file loader | G7 (A-1) before generating the real selection | audio-independent. **Done 2026-12-26:** `ml/acoustic/annotation.py` (validator, loader, agreement, selection), 44 tests; real selection not generated |
| E0-4 | **Experiment record and model register:** a run-record schema (ID, date, model and revision, dataset and revision, split, configuration hash, seed, hardware, duration, metrics, limitations), and a C1 entry in the design doc's §3.5 register | G1 for the entry's status | documentation and code. **Done 2026-12-26:** `ml/acoustic/experiment_record.py`, 23 tests; C1 drafted in E0 review §18 as PENDING (not yet in the design doc's register) |
| E0-5 | **Real model adapter** implementing `CtcAcousticModel` for a CTC model; lazy import, `use_safetensors=True`, pinned revision, checksum and shape checks before use | G8, G9 | code; testable with a stand-in until the runtime exists. **Interface done 2026-12-26:** `ml/acoustic/model_loader.py`, 20 tests; the real loader refuses C1 (PENDING) and stops at the missing runtime |
| E0-6 | Install the runtime and download the model | G8, G9 | needs approval |
| E0-7 | **Smoke test on training-reciter audio** (local shards, train Mushafs only), labelled "training-reciter diagnostic": loads, runs, real-time factor, CER against the dataset text | G1, G2, G8, G9 | audio |
| E0-8 | Download the validation shards | G3, G4 | needs approval |
| E0-9 | **Manual annotation** of the validation sample | G7 | human work |
| E0-10 | **E0 validation diagnostic run:** headline (if G6 and G7 are done), coverage, uncertain rate, FCR, the `D-027` table, CER and WER, position-error distribution, failures, and offline timing (not `D-026` latency) | G6, G7 | audio |
| E0-11 | **E0 report and model register update**, with limitations stated (Common Voice training data, not Quran-specific; Uthmani spelling; small letters) | — | documentation |

**Testing:** unit tests for E0-1 to E0-5 on synthetic data; the full Python and frontend suites; Ruff and Black; frozen-file hash checks; the scripted-provider end-to-end tests unchanged.

**Deliverables:** a working offline runner on a real model; the model register entry; the E0 report (diagnostic family kept separate from position tracking); failure and uncertainty analysis.

**Done when:** the E0 report exists with real numbers on permitted validation audio, every limitation is listed, and no test-reciter audio was touched. **Loading the model or producing text is not success.**

**Effort:** E0-1 to E0-4: about 2–3 working days. E0-5 to E0-7: about 1–2 days after approvals. Annotation: 2–3 h for the first annotator plus about 1 h of review. Inference time for about 3 h of validation audio on this CPU: **unknown until E0-7 measures it.**

### E1: Letter-based CTC fine-tuning

**Prerequisites:** design doc §8 items 1–9; gates G11–G15; `D-010` (GPU memory) for any cloud GPU.

**Tasks:**
1. Review S1/S2 against the chosen encoder's needs.
2. Data preparation from permitted training audio only; verify the reciter-level split is unchanged.
3. Validate the CTC targets on real clip lengths, checking that targets fit inside the frame count.
4. Training configuration, fixed seeds, logging to the tracker.
5. Track loss, CER and WER on validation; early stopping on validation.
6. Save checkpoints outside Git with their metadata.
7. Evaluate on validation with the same protocol as E0.
8. E0 vs E1 comparison on identical clips and references.

**Deliverables:** checkpoint, configuration, training curves, validation report, E0-vs-E1 comparison, reproducibility record. **The test split stays untouched.**

**Effort:** about 3–5 days of engineering, plus GPU time that is unknown until a pilot is run (G12). **Currently BLOCKED** by G12 and G13.

### E1-abl: Text-level alignment comparison

Run the A4 `TextTokenAligner` on E1's greedy transcripts, against the `PosteriorAligner`, on identical clips, references and protocol. Compare accuracy, coverage, FCR, latency and failure cases. **About 1–2 days after E1.** No training.

### E2: Phoneme-based CTC

Research a phoneme inventory and phonetiser licence (this research can start now, as public-metadata work), define the mapping, build phoneme targets keyed to the same word IDs, train only under G13 and G16, and evaluate with the same protocol. **Not** evidence of Tajweed or pronunciation correctness (`D-007`). **About 4–7 days plus training.**

### E3: Whisper comparison

Choose a checkpoint, record its licence and training-data limits, add a replaceable Whisper provider (token output, normalised separately from canonical text), align with the A4 aligner, and evaluate on the same audio and references. Raw WER is never compared directly with position accuracy. Scope per G17. **About 2–4 days**; CPU inference cost unknown.

### E4: Streaming encoder

Stream inference with encoder state across chunks, pauses and silence, partial and revised predictions, integrate with the tracker and the live application (needs G10), measure `D-026` end-to-end latency (p95 ≤ 2.5 s target), test recovery after interrupted audio, and verify that no uncertain output produces a confirmed highlight. **Multi-week effort** (design doc §2.1). **Not eligible until G18.**

### Final evaluation

Test-set annotation (G19), then one registered test run per frozen configuration (S6 §11.4, `TestRunLog`), then the final report: dataset documentation, model comparison, method, accuracy and latency, ablations, failure analysis, limitations and reproducibility.

## 5. Cross-cutting rules

- **Experiment records:** every run gets an ID and a record with the fields in E0-4. Records hold no audio. Checkpoints, outputs and audio stay out of Git.
- **Model register:** each model is entered before download, with licence, pretraining data, revision and status at P-R, P-T, P-D and P-C (design doc §8 item 3).
- **Evidence labels in every document:** implemented / tested synthetically / audio-tested / evaluated / manually verified.
- **Privacy:** S7 binding rules. Live audio stays in memory; no audio in logs; dataset audio only under its recorded permission; deletions logged.
- **Splits:** test reciters (1, 5, 8, 24) are never used for training, tuning or smoke tests. Thresholds are tuned on validation only.

### Testing strategy after each milestone

1. Unit tests for new code (synthetic where audio isn't approved).
2. Integration tests through the runner and, from E4 (or G10), through the live session API.
3. The regression suites: full pytest (currently 1,272) and the frontend suite (currently 311). Updated counts are reported, not assumed.
4. TypeScript check and production build when frontend code changes.
5. Ruff and Black. The four known frozen files Black flags are left untouched.
6. Frozen Quran checks: Tanzil SHA-256 `aa0bf927…`, the frozen modules and the manifests.
7. The scripted TEST MODE provider and its production refusal still work.
8. Error handling: provider failure → 503 or `PROCESSING_ERROR`; no fabricated position.
9. Audio privacy tests (no audio in logs, responses or the database).

## 6. Research tracks (proposals only; nothing acquired or built)

### 6.1 Track Q: reference-Qari comparison

**Current state:** not implemented anywhere (`docs/PROJECT_REVIEW_FINDINGS.md` F-07). Muaalem has expert recitations but **no learner recitations, no mistake labels and no word timings**, so it cannot, on its own, support learner-versus-reference comparison or mistake detection.

**Components a proposal must cover:**
1. Reference audio per Qari, with licence and reciter permission.
2. Word-level timing of the reference, manually checked or force-aligned and verified.
3. Alignment of learner audio to the reference: acoustic alignment such as DTW on encoder features, not transcript comparison.
4. Omission and repetition detection: the existing tracker events (`D-041`) already give a starting point.
5. Substitution identification, with confidence.
6. Acoustic pronunciation comparison, which overlaps with track T.
7. Calibrated confidence, and evaluation data with labelled learner mistakes, which doesn't exist yet.

**Next step:** a written architecture proposal (about 1–2 days), with no audio acquired. Gate G21.

### 6.2 Track T: pronunciation and Tajweed

**Current state:** not implemented. `D-007` forbids claims without qualified validation.

**A proposal must cover:**
- a taxonomy (makharij, sifaat, madd, ghunnah, qalqalah and others);
- expert-labelled data needs and inter-rater reliability;
- candidate methods (for example goodness-of-pronunciation scores from phoneme posteriors, after E2);
- an evaluation design with qualified reviewers;
- how results would be worded to users.

A word mismatch is never presented as a pronunciation error. **Next step:** a written proposal (about 1–2 days). Gate G22.

## 7. What can proceed immediately (audio-independent; no gate)

| # | Task | Milestone |
|---|---|---|
| 1 | Scoring-point outcome classifier with explicit parameters (E0-1) | E0 |
| 2 | Test-reciter guard (E0-2) | E0 |
| 3 | Annotation validator and loader; the selection generator code (E0-3; the real selection waits for A-1) | E0 |
| 4 | Run-record schema; model register entry drafted as "pending G1" (E0-4) | E0 |
| 5 | Real model adapter code with lazy import, tested with a stand-in (E0-5) | E0 |

Items 1–5 were completed on 2026-12-26 (E0 review §17). The next audio-independent items are the open limitations in E0 review §20; item 1 there (no S4 data kind for training-reciter diagnostics) needs a user decision before E0-7.
| 6 | Design note for G10: aligner selection by provider output kind, keeping TEST MODE | E0/E4 |
| 7 | Public-metadata licence research: Whisper checkpoints (E3), the phonetiser and phoneme inventory (E2), the E1 encoders | E1–E3 |
| 8 | Track Q and track T proposals | research |

## 8. Discrepancies found (not resolved here)

1. **E3 scope:** the design doc says clip identification only; the master prompt describes a full comparison (G17).
2. **E4 eligibility:** the design doc requires E1 to meet its targets plus separate approval; the prompt lists E4 as a normal milestone (G18).
3. **"Integrated application provider" at E0:** the prompt lists actual model integration as an E0 deliverable. The approved E0 design is offline, and live integration needs the aligner wiring (G10). Proposed: offline E0 first, live demo after G10.
4. **`D-009`** has been open since 2026-11-21 and must be closed before E1 (G11).
5. **The frozen manifests** still carry `license_status: "NOT_APPROVED"`. That field is historical and is left unchanged (manifests are frozen); `D-043` governs.

## 9. First implementation task

**E0-1 + E0-2: the scoring-point outcome classifier (parameters explicit, no defaults chosen) and the test-reciter guard.** Both are audio-independent, permitted without a gate, and on E0's critical path. G6 decides the values later, without code changes.

**Update 2026-12-26 (2):** E0-1 and E0-2 are done, together with E0-3, E0-4 and the E0-5 interface. **The remaining E0 work is gated:** G1/G2 (weights), G3/G4 (storage and validation download), G6 (S6 values), G7 (annotation), G8/G9 (runtime and model). One new item needs a decision before E0-7: how training-reciter diagnostics get a data kind (E0 review §20 item 1).

**Update 2026-12-26 (3):** readiness fixes (E0 review §21–§25):
- training-reciter smoke tests now run, with `data_kind=None` and their own `TrainingSmokeReport`. They are kept out of headline, tuning and frozen-test paths by type, and S4 is unchanged. The decision needed before E0-7 (noted in update 2) is no longer needed;
- test-run authorization is now consumed atomically across processes, and test-run log registration is serialised;
- the `MERGED` annotation format is **not confirmed**. Decision **A-8** is added to G7: the user chooses how a merged boundary is stored, and the recommendation is the current interval field;
- display-time scoring and incomplete abstention stay unavailable, deliberately.

E0's remaining gates are unchanged: G1–G9, with G7 now covering A-1 to A-8.

**Update 2026-12-26 (4):** **A-8 approved** (option (a), `docs/DECISIONS.md`). E0's audio-independent implementation is **complete**. Real E0 evaluation stays **BLOCKED** on G1–G9; G7 still needs A-1 to A-7.

**Update 2026-12-26 (5): E0 readiness audit.** Consolidated gate table, E0 execution sequence (12 steps, each with prerequisites, outputs, checks and failure conditions), E0–E4 roadmap and parallel work: `docs/E0_EXECUTION_AND_ROADMAP.md`. New audio-independent code: `ml/acoustic/e0_evaluation.py` (T1 clip-end against the dataset reference, T3, `D-027` per-pair table, position-distance distribution, corpus-level CER/LER/WER, S6 §12 report). E0's only remaining code task is the audio-loading clip source, written after G4. **Real E0 evaluation: not performed, BLOCKED** on G1–G9 and A-1 to A-7.

**Update 2026-12-26 (6):** **G1, G2, G3 and G6 approved** (`D-044`, `D-042`, `D-045`; A-7 settled by `D-045`). C1 is marked approved for research inference in `model_loader.py` and the design-doc register. E0 now waits on G4, G8, G9 and A-1 to A-6 (G5 optional). Nothing was downloaded, installed or run.

**Update 2026-12-26 (7):** annotation workflow, D-045 parameter module with the S6 §11.2 selection rule, and the D-042 download and storage helper prepared and tested synthetically. New decisions: R-1 (validation-shard retention) and S-1 (manifest entries for existing shards). Remaining order: `docs/E0_EXECUTION_AND_ROADMAP.md` §7.4.

**Update 2026-12-26 (8):** `D-046` and `D-047` approved and applied: annotation method fixed, 120 clips selected, storage manifest written. Remaining E0 gates: G4, G8, G9 and A-4 (G5 optional).

**Update 2026-12-27 (9):** G4, G8 and G9 done (`D-048`). Smoke test passed. E0 validation diagnostics run on 1,750 Juz 30 clips: `D-027` 0 violations; T3 false confirmations 1.3%; dataset-reference clip-end exact 42.2% at 60.3% coverage under `D-049`, with misses all behind the last word (lag); CER 12.7%; model real-time factor 0.47 on CPU. Results: E0 review §26–§29. **E0 is not complete:** the headline waits on A-4, then the E0 report and E1 decision.

**Update 2026-12-27 (10):** provisional tuning (`D-050`): no configuration meets ε; threshold tuning gives only a small gain (`min_score` 1.5); the lag points to E1 or the tracker's confirmation design. Defaults kept. E0 review update (10).

**Update 2026-12-27 (11):** A-4 tools written and synthetic-tested (WAV export, finalise, headline scoring; 40 tests); the tuning record's `selected` labelling fixed for future runs. The headline tool does not select a configuration. Still blocked on A-4 (annotators). E0 not complete.
