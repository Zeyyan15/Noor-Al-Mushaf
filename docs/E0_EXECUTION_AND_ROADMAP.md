# E0 Readiness Audit, Execution Sequence and Project Completion Roadmap

Written 2026-12-26; gate table updated the same day for `D-042`, `D-044` and `D-045` (G1, G2, G3, G6, A-7). **Status: audit and plan.** Nothing here grants an approval. Only approvals recorded in `docs/DECISIONS.md`, or as "approved" in the documents named below, are treated as granted.

> **E0 is not complete.** **Status 2026-12-27:** G1–G9 done; smoke test passed; validation diagnostics (dataset reference) and provisional tuning (`D-050`) performed (E0 review §26–§30). The manual-reference headline waits on A-4; then the E0 report and E1 decision. *(Until 2026-12-26 this banner read: no real E0 evaluation performed, BLOCKED on the gates in §1.)*
> Preserved: experiment order E0 → E1 → E1-abl → E2 → E3 → E4 (`D-028`); decisions `D-021`–`D-045` (`D-032` reserved), A-8; `D-030` (Zipformer excluded); `D-007` (no Tajweed claims); the 85% and 2.5-s p95 targets (final targets, not results). Implementation Phase 1 stays "Implementation Complete — Manual Verification Pending".

Sources: `docs/PHASE2_MASTER_EXECUTION_PLAN.md` §3 (gate definitions), `docs/E0_MODEL_READINESS_REVIEW.md` (§12–§25), `docs/E0_MANUAL_ANNOTATION_PROTOCOL.md` §11, `docs/S7_AUDIO_STORAGE_AND_PRIVACY_PLAN.md`, `docs/DECISIONS.md`.

## 1. Consolidated E0 gate and decision table

Columns: **You?** = needs your approval. **Kind:** P = external permission, D = download, S = storage, I = installation, M = manual human work, T = technical implementation.

| ID | What exactly is required | Status (2026-12-26) | You? | Kind | Depends on | Recommended next action |
|---|---|---|---|---|---|---|
| **G1** | Accept the C1 weight-licence evidence for **non-commercial research inference only**. No source gives an explicit licence for the XLSR-53 weights; the BABEL terms are undetermined (E0 review §13) | **Approved 2026-12-26 (`D-044`)**: option (a), research inference only; gaps stay documented | Yes | P (a judgement on existing evidence; no new contact needed for option (a)) | — | Done |
| **G2** | Safe-loading route: `model.safetensors` at commit `ae71c69…`, SHA-256 `cd27beae…`, 1,262,016,532 B; pickle refused | **Approved 2026-12-26 (`D-044`)**: option (a), no pickle cross-check. C1 marked approved in `model_loader.py` and the design-doc register | Yes | P (policy) | G1 | Done |
| **G3** | Approve the S7 plan as `D-042` (at least D-S7-2, -3, -5, -7) and the destination `data/raw/muaalem/muaalem-annotated-v3/` | **Approved 2026-12-26 (`D-042`)**: D-S7-1 to D-S7-9 and the destination | Yes | S | — | Done |
| **G4** | Download the three validation Juz 30 shards (Mushafs 4.0, 12.0, 27.0; about 0.8–1.1 GB) | **Open.** Preparation approved under `D-043` (4); G3 now done, so only this approval remains | Yes | D, S | G3 | Approve the download |
| **G5** | Delete the stale 73.4 MB partial download (unusable audio bytes) | **Open** | Yes | S | G3 (deletion procedure) | Approve the deletion under the S7 procedure |
| **G6** | S6 values: Q1a (schedule), Q1b (prediction timing), Q2 (ε, ε₃, and the "no configuration meets ε" reporting rule), Q15 (near tolerance k) | **Approved 2026-12-26 (`D-045`)**: 0.5-s grid, latency-free, ε = 5%, ε₃ = 2%, k = 1 | Yes | — (a decision) | — | Done; values passed explicitly to the code |
| **A-1** | Approve the annotation protocol: 120 validation clips (40 per reciter), strata, reference definition, boundary rules | **Open** | Yes | M | — | Approve |
| **A-2** | Choose Audacity or Praat, and approve installing it | **Open** | Yes | I | — | Praat (free, interval tiers export cleanly); or Audacity if the annotator knows it |
| **A-3** | Approve temporary WAV export of the 120 selected clips only (about 23 MB), deleted after annotation | **Open** | Yes | S, audio processing | G3, G4 | Approve, with deletion logged |
| **A-4** | Name the people acting as `ANN-1`, `ANN-2` and `ADJ` (qualified to follow recitation word by word; recorded by pseudonym only) | **Open** | Yes | M | — | Name them early: this is the slowest human dependency |
| **A-5** | Agreement levels: ≥ 95% scoring-point agreement, median boundary difference ≤ 50 ms | **Open** | Yes | — | A-7 | Approve |
| **A-6** | Add `data/annotations/` to `.gitignore` (annotations inherit the audio's permissions; `D-043` grants no redistribution) | **Open** | Yes | T (one line) | — | Approve |
| **A-7** | Fix the scoring schedule. This is the **same question as G6 Q1a**: one answer settles both | **Settled 2026-12-26 by `D-045`** (Q1a) | Yes | — | — | Done |
| **A-8** | How a `MERGED` boundary is stored | **Approved 2026-12-26**: option (a) | — | — | — | Done |
| **G7** | Umbrella for A-1 to A-8 (manual references are required for the headline, `D-040`) | **Open**: A-7 and A-8 done; A-1 to A-6 open | Yes | M, I, S | A-1 to A-7 | Settle A-1 to A-6, and name the A-4 annotators |
| **G8** | Install a CPU-only runtime: PyTorch (CPU), `transformers`, `safetensors`, with licences recorded | **Open.** Not installed. Size not measured (expect about 1–2 GB installed) | Yes | I | free-space check | Approve now that G1 is done |
| **G9** | Download the C1 files at `ae71c69…`: `model.safetensors`, `config.json`, `vocab.json`, preprocessor configuration | **Open.** G1 and G2 done; needs G8 first | Yes | D, S | G1, G2, G8 | Approve after G8, then verify the checksum |

**Recorded and in force (not gates):** `D-043`, the Muaalem P-R (user-reported). It covers obtaining and inspecting audio, academic analysis and evaluation, and non-commercial experiments. It approves training-reciter smoke tests (labelled training-reciter diagnostics, never tuning or the 85% target). P-T, P-D and P-C are **not** granted (`D-025` stands).

**Approval checked but not on E0's path:** G10 (live-app wiring of a posterior provider) is deferred until after the E0 report.

## 2. Remaining E0 blockers

1. **Weights:** G1 and G2 approved (`D-044`); G8 (runtime) and G9 (download) remain.
2. **Audio:** G3 approved (`D-042`); G4 (validation download) remains. Training-reciter smoke tests can use the shards already on disk once G1, G2, G8 and G9 are done (`D-043` (3)): the retained Juz 30 shards of **training** Mushafs 0.0, 2.1, 6.0, 7.0, 11.0, 19.0 and 25.0. The retained shards of **test** Mushafs 1.0, 5.0, 8.0 and 24.0 are also on disk. They must never be opened before a registered frozen test run: the clip guard refuses their clips, and the clip source must select shard files by training Mushaf before reading anything.
3. **Headline:** G6 and A-7 approved (`D-045`); A-1 to A-6 remain (annotation: protocol, tool, temporary audio, annotators, agreement levels, `.gitignore`).
4. **Human time:** two qualified annotators (A-4): about 2–3 h for the first annotator and about 1 h for the second (estimates).

Without (3), E0 can still produce **diagnostic** results: T1 clip-end against the dataset reference, T3, the `D-027` table on T1 clips, CER/LER/WER, timing and failures. No headline figure can be produced.

## 3. E0 execution sequence

Each step lists what must be true first, what it produces, how it is checked, and what counts as failure. **A failed step stops the sequence.** It is reported and not worked around.

| # | Step | Prerequisites | Outputs | Verification | Failure conditions |
|---|---|---|---|---|---|
| 1 | **Finalise approvals** | — | G1, G2, G3, G6/A-7 and A-1 to A-6 recorded (in `DECISIONS.md` or the protocol); G4, G8 and G9 approved in order | Every approval cites a recorded entry; nothing is assumed from silence | A gate refused: follow that gate's alternative (e.g. G1 (c): another model) |
| 2 | **Storage and privacy** | G3 | `D-042` approved; destination folder exists; free space re-measured (≥ 5 GB headroom for runtime + model + shards); `.gitignore` covers `data/raw/`, `data/interim/`, `data/annotations/` (A-6) and `reports/` | `git status` shows none of these paths; disk check recorded | Not enough space; a path tracked by Git; destination synced to the cloud |
| 3 | **Obtain validation audio** | G3, G4 | 3 shards in the destination; pinned dataset revision `8e3fe50e…` | SHA-256 per shard recorded; row counts match the S5 metadata (4.0: 584, 12.0: 574, 27.0: 592 clips); no test-reciter shard on disk | Checksum or count mismatch; any test-reciter audio downloaded |
| 4 | **Manual word annotations** | A-1 to A-6, step 3 | Selection manifest (seeded; digest recorded) from `select_annotation_clips`; temporary WAVs; `e0-validation-v1.jsonl`; adjudication log; deletion log for the WAVs | `load_reference_file` accepts the file (any error refuses it all); agreement on the 36-clip overlap meets A-5 (`compare_annotators`, `agreement_meets`); file SHA-256 recorded | Agreement below A-5: refine §5.2 rules and re-annotate (protocol §7.2). Clips flagged unusable are excluded with reasons, never swapped |
| 5 | **Finalise S6 parameters** | G6 / A-7 | One `ScoringParameters` value, recorded in every run record | The record's `scoring_parameters` equals the approved values | Values changed after seeing validation results without a new, recorded decision |
| 6 | **Model and checkpoint licensing** | G1, G2 | C1 register entry moved to `APPROVED_FOR_RESEARCH_INFERENCE` with its approval reference, in `model_loader.py` and the design doc's §3.5 register (one change) | Loader tests pass with the approved entry; register and code agree | G1 refused: choose another candidate (repeat E0 review §2–§4 for it) |
| 7 | **Install the CPU runtime** | G8 | PyTorch CPU, `transformers`, `safetensors` in `.venv`; versions and licences recorded | Imports succeed; the full test suite still passes; no CUDA packages | Install fails or breaks existing tests; disk space exhausted |
| 8 | **Download and verify the checkpoint** | G9, step 7 | The C1 files in a dedicated local model folder (outside Git) | `verify_weight_file` (size, SHA-256, no pickle files) and `check_vocabulary` pass; `TransformersCtcLoader` loads; output width 51, frame shift 20 ms | Any check fails: delete and stop; never fall back to `pytorch_model.bin` |
| 9 | **First offline smoke test** (training reciters, `D-043` (3)) | steps 6–8; local training shards (Mushafs 0.0, 2.1, 6.0, 7.0, 11.0, 19.0, 25.0 only; the shard locator, F-10, is built from these files alone) | `TrainingSmokeReport`; run record (`TRAINING_RECITER_DIAGNOSTIC`, `data_kind=None`) | Pipeline runs end to end; real-time factor measured; no NaN outputs; no test reciter touched (guard) | Crashes, NaN, output shape mismatch, or a real-time factor that makes step 10 impractical (then G12 needs deciding earlier) |
| 10 | **E0 validation experiment** | steps 3, 5 and 9; step 4 for the headline | Runner records for all validation clips (T1, Juz 30 and Surah passage modes); T3 negatives; scored outputs; run record `VALIDATION_DIAGNOSTIC` | The guard confirms validation reciters only; every clip scored or counted with a reason (P11); configuration hashed | Unexplained clip losses; any test-reciter access; failures above a level that makes figures meaningless (reported, not hidden) |
| 11 | **Analysis** | step 10 | Headline (if step 4 is done) with coverage, confirmed-only accuracy, uncertain rate, FCR and the full breakdown; `D-027` table; T1 dataset-reference figures; T3; position-distance distribution; CER/LER/WER (diagnostic); offline timing and real-time factor (partial, not `D-026`); failure list; per-reciter, per-Surah and per-category tables with small-sample flags; bootstrap intervals (validation, with the 3-reciter caveat) | Rates recomputed from counts; shares add up to 100%; `D-027` violations counted | Any `D-027` premature or wrong-copy confirmation is a **safety failure**, reported whatever the accuracy |
| 12 | **E0 report and E1 decision** | step 11 | `render_e0_report` output plus narrative: limitations (Common Voice training, not Quran-specific; Uthmani spelling; small letters; 3 validation reciters), register update, and a recommendation | Report statements match the run records; the target section says "not evaluated" (E0 is validation, not a frozen test) | Report claims an 85% or `D-026` result; any number without its run record |

**Progress (2026-12-26):** step 5 is done (`D-045`; the values live in `ml/acoustic/e0_parameters.py`), and step 6 is done (`D-044`; `model_loader.py` and the design-doc register agree, checked by a test). Steps 1–4 and 7–12 remain; their exact order is §7.

**E1 decision rule (proposed, for your approval in step 12):** E0 is a baseline, not a gate on accuracy. Proceed to E1 if (a) the pipeline is reliable (failures explained), (b) `D-027` safety is 0 violations, and (c) the analysis identifies what E1 must improve. Whether E1 can run at all depends on G11–G15, not on E0's numbers.

## 4. E0–E4 and final integration roadmap

Effort figures are rough working-time estimates, not measurements. **M** = mandatory for the FYP, **O** = optional or future.

| Stage | Remaining implementation | Data and annotation | Licensing and compute | Gates | M/O | Effort |
|---|---|---|---|---|---|---|
| **E0** | Only an audio-loading clip source (decode a shard row to 16 kHz mono in memory; written after G4 so it can be tested on real files). Everything else exists | 3 validation shards; 120 annotated clips | C1 research inference; CPU only | G1–G9, A-1–A-7 | M | 1–2 days after approvals, plus annotation time and unknown CPU inference time |
| **E1** letter CTC fine-tune | Training loop, data loader from permitted audio, checkpointing, tracker logging (MLflow design ready) | Permitted **training** audio (P-T) | Encoder licence (XLS-R UNRESOLVED; W2V-BERT MIT-tagged); GPU (none here) | G11–G15 | M | 3–5 days + GPU time (unknown) |
| **E1-abl** | Run the A4 text aligner on E1 transcripts; compare with the S3 aligner | Same as E1 | none new | after E1 | M | 1–2 days |
| **E2** phonemes | Phoneme inventory, targets keyed to word IDs, training | P-T audio; `phonemes` field or phonetiser | Phonetiser licence; GPU | G13, G16 | M (approved order) | 3–5 days + GPU |
| **E3** Whisper | Replaceable Whisper provider, separate normalisation, aligned with A4 | Same validation set | Whisper checkpoint licence | G17 (scope: design doc says clip identification only) | M (scope as approved) | 2–3 days |
| **E4** streaming | Streaming inference with state, partial results, tracker and live-app integration, `D-026` latency measurement with real-time playback | Real-time playback streams | Target hardware (`D-032`) | G18 (only after E1 meets targets), G10, G12 | M if E1 meets targets; otherwise documented as not reached | several weeks |
| **Integration** | Real provider behind the existing `RecognitionProvider` contract; posterior aligner selection in the session service; TEST MODE kept | — | — | G10 | M | 2–4 days |
| **Final evaluation** | One registered test run per frozen configuration (`TestRunLog`, guard, atomic consumption: implemented) | Test-set manual annotation (protocol, test reciters 1, 5, 8, 24) | Test-audio permission (P-R covers evaluation) | G19, G20 | M | annotation 3–5 h + 1 day |
| **Final report** | Dataset documentation, model comparison, method, accuracy and latency, ablations, failure analysis, limitations, reproducibility; Phase 1 manual checks closed | — | — | G20 (SRS wording) | M | 3–5 days |
| **Track Q**: reference-Qari comparison | Proposal only (master plan §6.1). Not by comparing transcripts | Licensed Qari audio with reciter permission | — | G21 | O (no approved requirement) | after proposal review |
| **Track T**: pronunciation / Tajweed | Proposal only (§6.2). No claims without expert-labelled data and validated methods (`D-007`) | Expert-labelled data | — | G22 | O | after proposal review |
| **Phase 1 closure** | — | — | — | your manual checks (A12, F-26 MM-2 to MM-7, F-M1) | M | about 1–2 h of your time |

**Biggest schedule risks:**
1. **G13 (training rights):** without P-T, E1, E2 and E4 cannot train on Muaalem.
2. **G12 (GPU):** this laptop has no NVIDIA GPU, so training is impractical on CPU.
3. **Annotator availability (A-4).**

The E0 smoke test will give the first measured CPU cost and should be used to decide G12.

## 5. Work that can proceed in parallel (no gate, no frozen file touched)

| Work | Why it saves time | Gate needed |
|---|---|---|
| Your manual Phase 1 checks (A12, F-26, F-M1) | Phase 1 closure is independent of Phase 2 | none (your time) |
| Naming annotators (A-4) and booking their time | The slowest human dependency | none to start asking |
| **G13 enquiry**: check whether the Muaalem owners' existing confirmation covers fine-tuning (no new contact if it does), or shortlist datasets with explicit P-T | E1 can't start without it | your answer |
| **G14 / G16 / G17 licence research**: public metadata only (encoder weights, phonetiser, Whisper) | Shortens E1–E3 starts | none (public metadata) |
| G12 cost and availability research (Colab, university hardware), without spending | Decide right after the smoke test | none until money is spent |
| E1 code that needs no audio or runtime: data-loader interface over S5 `ClipInput`s, training-configuration schema, CTC target length checks against frame counts | E1 can start the day G13 and G12 clear | none |
| E3 Whisper provider interface and normaliser (no model) | Same | none |
| Track Q and track T **proposals** (documents only) | They need review before any data | none |
| SRS mapping note for G20 (Q9, Q14) as a draft | The final report needs it | your decision on the draft |

## 6. Project progress (2026-12-26)

| Area | State |
|---|---|
| Implementation Phase 1 (A1–A12) | Implementation complete; **manual verification pending** |
| Phase 2 foundations (S1–S7) | S1–S6 done; S7 plan proposed (`D-042` pending) |
| E0 audio-independent code | **Complete** (runner, mapping, scoring, guard, annotation tooling, records, loader interface, smoke-test report, evaluation and report assembly) |
| E0 real evaluation | **Partly performed (2026-12-27):** validation diagnostics and provisional tuning on the dataset reference. **Headline not computed** (A-4). *(Was: not performed, BLOCKED on G1–G9 and A-1 to A-7.)* |
| E1–E4 | Not started; blocked on G11–G18 |
| Final evaluation and report | Not started; needs G19, G20 |
| Optional tracks Q and T | Proposals only |

## 7. Current blockers and exact order of remaining work (updated 2026-12-26)

Authoritative since this morning: `D-042` (G3), `D-044` (G1, G2), `D-045` (G6; settles A-7). Nothing below has run. **E0 is not complete.**

### 7.1 Checks made in this batch (no audio, no weights, nothing installed)

| Check | Result |
|---|---|
| C1 register entry vs `D-044` | Model ID, revision `ae71c69…`, weight file, SHA-256, size, "research inference only" and the pickle refusal all match; a test reads the `D-044` row and compares (`test_c1_entry_matches_the_d044_decision_record`). Loading still stops with no local files, and without the runtime |
| Loader procedure vs `D-044` (E0 review §13.5) | pinned revision; size and SHA-256 before use; pickle files refused, even alongside the safetensors file; `vocab.json` vs the 51-token mapping; `use_safetensors=True`, `local_files_only=True`; vocabulary size, and now also the output-layer shape (vocabulary × hidden size, 51 × 1024 for C1). **Not yet checked against real files** (needs G8, G9) |
| S6 values vs `D-045` | Written once, in `ml/acoustic/e0_parameters.py` (`D045_SCORING_PARAMETERS`, `D045_FCR_LIMITS`); tests check them against the `D-045` row. `ScoringParameters`, `ScheduleSpec.fixed_grid`, the classifier and the new selection rule have **no defaults**. Synthetic test: the grid starts at the clip start every 500 ms, `PAUSE` points are unscored, no decision yet → `NO_SPEECH`, k = 1 separates `NEAR` from `WRONG` |
| S6 §11.2 rule | Now implemented (`select_operating_point`): D-027 violators discarded, then ε and ε₃ (inclusive), then accuracy, coverage and p95. Validation results only. If none qualifies it reports "no configuration meets ε" with the lowest-FCR configuration flagged, and never relaxes the limits |
| Residual defaults (not S6 values) | S4's `position_tracking_quality(tolerance_words=1)` in frozen `metrics.py`: no E0 code calls it, and it now equals `D-045` k anyway; any future caller must pass it explicitly. The runner's `chunk_ms=500` is the processing chunk length, not a scoring value; a run must write it into the run record's `parameters` (the record does not fill it in automatically) |
| G4 procedure vs `D-042` | Implemented in `ml/data/audio_storage.py` (§7.2), tested with synthetic bytes and an injected fetcher (17 tests) |

### 7.2 The G4 download procedure (ready; runs only after G4 and R-1)

`download_files(...)` in `ml/data/audio_storage.py`, with `huggingface_fetcher("obadx/muaalem-annotated-v3", "8e3fe50ec5efcc4beab054acdbd0178bc690c246")`:

1. **Scope:** `allowed_prefixes = VALIDATION_MUSHAFS` (`moshaf_4.0`, `moshaf_12.0`, `moshaf_27.0`). Any other path, including a test-reciter Mushaf, is refused before anything starts.
2. **Expected files:** a JSON Lines list of `path_in_repo`, `sha256`, `size_bytes`, taken from the dataset's published file metadata at that revision. This is a metadata request, made at G4 time. The three local validation folders exist but are **empty** (checked by listing names only).
3. **Space check** before the first byte: total size plus a margin, proposed 5 GB to keep room for the runtime and model.
4. **Temporary name:** each file goes into `data/interim/download-<run-id>/` (gitignored). `huggingface_hub` uses its own `.incomplete` name inside that folder.
5. **Verification:** size, then SHA-256. A mismatch deletes the temporary file and stops the run.
6. **Install:** atomic rename into `data/raw/muaalem/muaalem-annotated-v3/<mushaf>/`; existing files are never overwritten.
7. **Storage manifest** (D-S7-2): `data/manifests/private/muaalem-annotated-v3.storage.jsonl` (gitignored). Each line has path, size, SHA-256, dataset, revision, approval reference and time. The write is locked and atomic.
8. **Cleanup** (D-S7-7): the run folder is removed in `finally` on success, failure or interruption. The report says whether cleanup succeeded and gives the error, if any.
9. **Deletions** (D-S7-5): `delete_partials` and `log_deletion` write `data/manifests/private/deletion_log.jsonl` (date, dataset, revision, count, bytes, names, reason, who, approval). Removing the stale 73.4 MB `.incomplete` file uses this, after G5.

**Gap found:** D-S7-2 asks for a storage-manifest line for every stored file. The **11 shards already on disk have none.** Writing their entries needs their SHA-256. Two options, both your decision (**S-1**): (a) hash the files locally, which reads their bytes as an opaque stream without decoding and includes the four test-reciter shards; or (b) record each file's published SHA-256 and local size from the dataset metadata, without opening the files. (b) is recommended because it touches no test-reciter file.

### 7.3 Blockers

| Blocker | Kind | Needs |
|---|---|---|
| G4 | your approval | validation download. R-1 retention is approved (`D-047`) |
| A-1, A-2, A-3, A-5, A-6 | **approved (`D-046`)** | selection and clip sheets done; `.gitignore` updated |
| A-4 | people | two qualified annotators and one adjudicator, recorded by pseudonym only |
| G8 | your approval | CPU-only PyTorch, `transformers`, `safetensors` install (size to be measured) |
| G9 | your approval | C1 download (about 1.26 GB), after G8 |
| S-1 | **approved and done (`D-047`)** | 13 files (11 shards, 2 metadata tables) entered with their published SHA-256; all sizes matched; no shard opened |
| G5 | your approval (optional) | delete the stale partial download |
| E0→E1 rule | your approval at step 12 | proposed in §3 |
| WAV export step; shard locator (F-10) | technical, after A-3 / G4 | both decode or index real shards, so they are written when allowed |

### 7.4 Exact order

1. **Decide now (no annotators needed):** A-1, A-2, A-3, A-5, A-6, R-1, S-1, and G5 if wanted.
2. **G4:** fetch the expected-file metadata, then run `download_files` for the three validation Mushafs. Verify the row counts against S5 (584 / 574 / 592) from metadata.
3. **A-6** `.gitignore` line, then **selection and clip sheets** (workflow steps 2–4). These need A-1 and step 2.
4. **G8:** install the runtime; rerun the full test suite.
5. **G9:** download C1; `verify_weight_file` and `check_vocabulary`; load once on CPU.
6. **Smoke test** on training-reciter shards (`D-043` (3)), with the shard locator built first.
7. **E0 validation diagnostics** without the headline: T1 dataset-reference, T3, `D-027` table, CER/LER/WER, timing.
8. **When A-4 is arranged:** tool install (A-2), WAV export (A-3), annotation, agreement, adjudication, then the final reference file and its SHA-256.
9. **Headline:** score the validation run at the `D-045` points against the reference file; apply `select_operating_point`.
10. **E0 report** and the E0→E1 decision.

Steps 4–7 don't depend on the annotators, so a late A-4 delays only steps 8–10.

### 7.5 Update 2026-12-26: D-046 and D-047

- **Approved:** A-1, A-2 (Praat), A-3, A-5 and A-6 (`D-046`), and R-1 and S-1 (`D-047`).
- **Done:**
  - `.gitignore` now covers `data/annotations/`;
  - storage manifest `data/manifests/private/muaalem-annotated-v3.storage.jsonl` (13 entries, published hashes, sizes matched);
  - selection and clip sheets (`docs/E0_ANNOTATION_WORKFLOW.md`, top).
- **The gate table rows above are superseded** for G7 and A-1 to A-6.
- **Still needed:** G4 (download), G8 (runtime), G9 (model), A-4 (people); G5 is optional.
- **New order:**
  1. G4 download;
  2. G8 install;
  3. G9 model;
  4. smoke test;
  5. validation diagnostics;
  6. once A-4 is arranged: Praat, WAV export, annotation and agreement;
  7. headline;
  8. report.

### 7.6 Update 2026-12-27: steps 1–7 of §7.4 done

- **Done:** G4 download (verified), G8 runtime, G9 model (verified, loads), smoke test (passed), validation diagnostics without the headline (`e0-validation-20261227T064303Z`; results in E0 review §26–§29). `D-049` sets the T1 clip-end rule.
- **Remaining, in order:** A-4 annotators, then Praat (A-2), WAV export (A-3), annotation, agreement and adjudication; then the headline at the `D-045` points with `select_operating_point`; then the E0 report and the E0→E1 decision. G5 is still optional.
- **E0 is not complete.**

- **2026-12-27, later:** provisional tuning done (`D-050`; E0 review update (10)). No configuration meets ε; defaults kept; `min_score` 1.5 is the candidate for the headline re-selection.
- **2026-12-27, later still:** the three A-4 tools are written and synthetic-tested: WAV export (`ml/acoustic/annotation_export.py`), finalise (`ml/acoustic/annotation_finalise.py`), headline scoring (`ml/acoustic/e0_headline.py`); commands in `docs/E0_ANNOTATION_WORKFLOW.md` §7. The headline tool reports a limits check per configuration but **does not select**; choosing the operating point (S6 §11.2) is a separate decision after the headline. The tuning record's `selected` labelling is fixed for future runs. Remaining order unchanged: A-4 → Praat → export → annotation → agreement → adjudication and finalise → headline → operating-point decision → E0 report and E0→E1 decision.
