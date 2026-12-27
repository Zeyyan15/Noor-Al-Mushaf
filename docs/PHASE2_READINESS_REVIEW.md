# Implementation Phase 2 readiness review

Date: 2026-12-25. **This is a documentation review only.** Nothing was downloaded, installed, trained or run, and no external dataset or model page was read for this review. No decision is made here; every item that needs a decision is listed for the user.

Sources read: `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` (revision 6; §0, §3, §5.1, §6, §7, §8), `docs/DATASETS.md`, `docs/DECISIONS.md` (D-001 to D-039), `docs/PROJECT_STATE.md`, `docs/PHASE1_APPLICATION_PLAN.md`, `docs/A12_MANUAL_VERIFICATION.md`, and the recognition contracts in `ml/tracking/contracts.py`, `ml/tracking/vocabulary.py`, `ml/tracking/text_aligner.py`, `backend/app/core/recognition_config.py` and `backend/app/services/recitation_sessions.py`.

## Status of Implementation Phase 1

Implementation Phase 1 is **not formally closed**. A12's automated verification is complete, but most manual checks are still pending (`docs/A12_MANUAL_VERIFICATION.md` §7), and A9 is blocked at the licensing gate. Under `D-031`, Implementation Phase 2 "begins after A12". This review is preparatory documentation only and does not start any experiment.

## The order stays unchanged

E0 → E1 → E1-abl → E2 → E3 → E4 (design doc §3.4, `D-031`).

## 1. Readiness table

Permission levels (design doc §0): **P-R** research use of the data, **P-T** training or fine-tuning, **P-D** redistribution, **P-C** commercial (out of FYP scope, `D-029`).

| Exp. | What | Model needed | Data / audio permission needed | Compute (expectations, not measured) | Current blockers | Status |
|---|---|---|---|---|---|---|
| **E0** | Off-the-shelf Arabic CTC + the same aligner and tracker; no training | An off-the-shelf Arabic CTC checkpoint: **not yet chosen or registered** (§3.5.5) | **P-R** for the evaluation audio. The approved split (`mualem_split_v1.jsonl`) is entirely Muaalem audio, which is NOT APPROVED, and after verification most audio shards were deleted, but a subset was retained: the last shard of 11 Mushafs (Juz 30; 3.65 GB, including all four test reciters and no validation reciter), in `data/raw/muaalem/` (gitignored). Holding it is not permission to use it; keep-or-delete is open (S7 §9 Q1). Corrected 2026-12-25. Re-downloading needs separate authorisation | Inference only. CPU on the Dell Latitude 3470 is plausible for a small evaluation subset, but speed is unknown; disk 9.0 GB free on C: (2026-12-25) | (1) no checkpoint selected or in the licence register; (2) no evaluation audio with P-R; (3) posterior aligner and metric functions not built (§8 item 8); (4) storage plan for evaluation audio | **BLOCKED** (licence and data) |
| **E1** | Letter-based CTC fine-tuned on the train split (primary baseline) | Encoder from the §3.1 candidates: XLS-R-300M preferred (**weight licence UNRESOLVED**), Wav2Vec2-BERT 2.0 comparison, wav2vec2-base (licence not reviewed). None selected (`D-028`) | **P-R and P-T** for the training data and the audio recordings; P-D if weights are shared | GPU needed. No NVIDIA GPU on this machine; cloud GPU not confirmed (`D-032` reserved, not approved). Storage of about 97 GB for the full split, or an approved subset | All §8 prerequisites 1–9: training authorisation; P-T rights (Muaalem NOT APPROVED, `D-025` as revisited by `D-029`; no alternative approved); encoder licence; dependency licences; hardware decision; `D-009` tracking tool; storage; tokeniser and posterior aligner; frozen evaluation protocol | **BLOCKED** |
| **E1-abl** | E1 with text-level alignment instead of posterior alignment | Same as E1 (reuses the E1 model) | Same as E1 (evaluation only, so P-R) | Inference only, on top of E1 outputs | Depends on E1. The text-level aligner already exists (A4 `TextTokenAligner`) | **BLOCKED** (needs E1) |
| **E2** | Phoneme (QPS) CTC | As E1 | As E1, plus the phonetiser (`quran-transcript`) licence, or the dataset `phonemes` field (NOT APPROVED data) | As E1 | As E1, plus the phonetiser licence; unit choice is an open user question (§7.2 item 2) | **BLOCKED** |
| **E3** | Whisper-base-class model for clip identification only | A Whisper checkpoint: **not yet registered** (§3.5.5) | P-R for evaluation; P-T if lightly fine-tuned | Base inference plausible on CPU (not measured); fine-tuning needs a GPU | Checkpoint licence; evaluation audio; GPU if fine-tuned | **BLOCKED** |
| **E4** | Streaming encoder (approach B) | Not chosen | As E1 | GPU; multi-week effort on unknown hardware (§2.1) | Only after E1 meets its targets; needs a separate approval (§3.4) | **NOT ELIGIBLE YET** |

No experiment has an approved model, an approved dataset, or approved compute. **None can start.**

## 2. Work that can proceed without downloading or running anything

These need only the frozen Tanzil text, the local manifest metadata (no audio) and synthetic data. Each still needs the user's go-ahead as a task, because it is Implementation Phase 2 code (`D-031`).

| # | Task | Design doc ref | Notes |
|---|---|---|---|
| S1 ✅ implemented 2026-12-25, awaiting review | **Grapheme unit inventory and tokeniser** from Tanzil, with unit tests (letters-only and letters + diacritics variants for the E1 ablation) | §3.3, §8 item 8 | Uses the frozen normaliser read-only (`D-011`, `D-013`); no change to Phase 1 files |
| S2 ✅ implemented 2026-12-25, awaiting review | **Passage reference builder** for CTC targets (word-separator positions from stable word IDs) | §4.4, §8 item 8 | Reads `assemble_passage()`; no changes to it |
| S3 ✅ implemented 2026-12-25, awaiting review | **Posterior aligner** implementing the existing `PassageAligner` protocol, tested on **synthetic posteriors** (repeats, skips, restarts, pauses, off-passage, the six `D-027` identical-Ayah pairs) | §4.3–4.4, §8 item 8 | Plugs into the existing interface (section 4 below); the A4 text aligner stays unchanged |
| S4 ✅ implemented 2026-12-25, awaiting review | **Metric functions** (transcript quality vs position-tracking quality, latency components) tested on synthetic predictions | §5.4–5.5 | Separates the two qualities, as §5.4 requires |
| S5 ✅ implemented 2026-12-25, awaiting review | **T1/T2/T3 evaluation input builders** that read only the local manifest metadata | §5.3, §8 item 8 | Reads no audio. Manifest metadata came from the technical verification pass; using it to *design* inputs is not a rights determination |
| S6 ✅ adopted 2026-12-25 (`D-040`) | **Freeze the evaluation protocol in writing** (primary metrics, validation-only tuning, one test run per frozen configuration, reporting template) | §8 item 9 | Documentation only |
| S7 ✅ written 2026-12-25, awaiting review | **Storage plan** for evaluation and training audio | §8 item 7 | 9.0 GB free on C:; documentation only |
| S8 | **Update the hardware sections** of the design doc (§6) once `D-032` is decided | §6 | A pointer to the confirmed machine was added on 2026-12-25 (see the design doc §6.1); the full revision waits for `D-032` |

## 3. Licensing and permission questions still open

1. **Evaluation audio for E0 (P-R).** The approved test split is Muaalem audio. Muaalem stays **INVESTIGATE — NOT APPROVED** at every level. Without P-R for it, or an alternative evaluation set with documented P-R, even E0 cannot be evaluated. The drafted inquiry (`docs/AUDIO_DATASET_INQUIRY.md`) has **not been sent**.
2. **Training data (P-T)** for E1, E2 and possibly E3: Muaalem not approved; AQQD **INVESTIGATE — NOT APPROVED** (Dataverse terms unverified; CC0 vs Waqf statement and original sources unexplained); EveryAyah mirror, Tadabur, Quran-Ayah-Corpus and QUA all not approved. **No dataset has P-T.**
3. **XLS-R-300M weight licence: UNRESOLVED** (Apache-2.0 metadata tag, no licence file, upstream fairseq MIT). Who resolves it, and how, is open (§7.2 item 3).
4. **Wav2Vec2-BERT 2.0:** displayed MIT; pretraining-data terms not reviewed; the language-count discrepancy (96 vs more than 143) is recorded and stays unresolved.
5. **Not yet registered:** the E0 off-the-shelf Arabic CTC checkpoint, wav2vec2-base, any Whisper checkpoint (§3.5.5). Each needs the six-use table before download. A specific candidate must still be proposed. An off-the-shelf model fine-tuned on unknown or restricted audio inherits that audio's limits (§0).
6. **Dependency licences** (§8 item 4): phonetiser for E2, alignment and audio libraries, ONNX Runtime.
7. **Pretraining-data terms** of every encoder.
8. **User-condition evaluation data** (learners, women, children, phone microphones): no source, consent or rights (§5.8.2, not started).
9. **Quran-Lab Zipformer stays excluded** (`D-030`); not a candidate for any experiment.

## 4. Can the recognition interface carry CTC frame-level output? (checked, not modified)

**Yes, the A1 contracts already support both text and frame-level output.** No change is needed for Phase 2 to start; the gaps below are build work, not contract changes.

What already exists (`ml/tracking/contracts.py`, `D-033`):
- `RecognitionResult` carries optional `tokens` (text, optional timing and confidence) **and** optional `frame_posteriors`.
- `FramePosteriors` holds a `T × V` float32 `log_probs` array, a `unit_inventory` and `unit_inventory_id`, a `blank_index` for the CTC blank, `frame_shift_ms` and `start_ms`, validated on construction (finite values, shape matching the inventory).
- `ProviderCapabilities` declares `emits_tokens` and `emits_frame_posteriors` separately; posteriors require a `unit_inventory_id`. `check_result_conforms()` rejects posteriors from a provider that did not declare them, or with a different inventory.
- `UnitType` already includes `char`, `phoneme`, `subword` and `word`, covering E1 (letters) and E2 (phonemes).
- The `PassageAligner` protocol names a future `PosteriorAligner` and has `accepts(capabilities)`, so the backend refuses a mismatched aligner and provider pair at startup.
- Failed results may not carry tokens or posteriors (no fabricated output, BR-20).
- `ProviderKind` already has `TRAINED_ACOUSTIC`, and `ProviderInfo` requires a `licence_ref` for every non-scripted provider.

Gaps to build in Phase 2 (none touches A1–A12 behaviour):
1. **No `PosteriorAligner` exists yet** (task S3).
2. The recitation service takes **one aligner instance**, defaulting to `TextTokenAligner`. A provider that emits posteriors needs the posterior aligner passed in at construction. Choosing it automatically from the provider's capabilities would be a small wiring change, to be proposed when a real provider exists.
3. **Token revision** (`replaces_from_ms`, `stable_until_ms`) is defined for tokens. For overlapping posterior windows, the posterior aligner must handle overlaps using `start_ms`; the contract allows this but does not prescribe it.
4. A provider holding audio context beyond one 0.5 s chunk (for full-attention encoders, R8) must keep it inside its own stream handle and release it on close, as the A6 cleanup rules already require.

## 5. First experiment that can realistically start

**E0**, which is also first in the approved order. It needs no training and no GPU, and its harness (S1–S6) can be built without audio. It can start once **all** of these are in place:
1. a specific off-the-shelf Arabic CTC checkpoint is proposed, and its licence, pretraining or fine-tuning data terms and revision are recorded in the register (§3.5) before download;
2. evaluation audio with documented **P-R** (Muaalem after clarification, or an alternative dataset documented in `DATASETS.md`);
3. explicit approval to download that checkpoint and audio, with a storage plan (9.0 GB free on C:);
4. the harness work S1–S6.

E1 additionally needs P-T rights, a resolved encoder licence and GPU access.

## 6. Decisions the user must make

- Whether to send the drafted Muaalem inquiry, or to look for an alternative evaluation and training dataset.
- Whether to authorise reading model-card pages (no download) to propose and register an E0 checkpoint.
- How the XLS-R weight-licence question is resolved.
- The hardware decision (`D-032`, reserved): cloud GPU provider and access for E1 onward. `D-010` (RTX 4060 VRAM) refers to hardware this machine does not have.
- `D-009`: MLflow or W&B.
- Storage location for evaluation and training audio.
- Which of S1–S8 to authorise first. (S1–S4 were authorised and implemented on 2026-12-25; §7.)

## 7. S1–S4 implementation (2026-12-25, awaiting review)

**Scope kept.** New code only, in a new package `ml/acoustic/`; no A1–A12 file was changed. Nothing was downloaded, no audio was read and no model was run. Every test uses the frozen Tanzil text and synthetic frame probabilities. **No result below is a measure of real model accuracy.**

### Files
- **New code:** `ml/acoustic/__init__.py`, `letter_units.py` (S1), `ctc_targets.py` (S2), `posterior_aligner.py` (S3), `metrics.py` (S4).
- **New tests:** `ml/tests/test_acoustic_letter_units.py`, `test_acoustic_ctc_targets.py`, `test_acoustic_posterior_aligner.py`, `test_acoustic_posterior_d027.py`, `test_acoustic_metrics.py`, and the helper `ml/tests/posterior_script.py` (synthetic frames).

### S1: letter units
- Two versioned inventories: `ar-letters-v1` (`<blank>`, separator `|`, 36 letters) and `ar-letters-diacritics-v1` (the same plus 11 diacritic units: U+064B–U+0652, U+0653, U+0654, U+0670), for the design's E1 ablation.
- **Letters come only from the frozen `normalize_arabic_text`**, so letter units equal `PassageWord.text_norm` for every Quran word. The 36 letters are exactly those left in the Tanzil text after that normaliser (32 base letters plus the small letters U+06E5–U+06E8).
- **Diacritics:** marks are kept after their letter in Unicode canonical (NFC) order, so the same word always gives the same units. A mark NFC has composed into a letter (for example آ) gives no separate unit.
- **Dropped without a unit:** the frozen annotation and pause marks (U+06D6–U+06E4, U+06E9–U+06ED, including U+06E1 and U+06E2) and tatweel. **Raise an error:** whitespace inside a word, Latin letters, digits, punctuation, and marks outside the lists. A word with no letter raises too.
- All 77,881 Quran words convert in both inventories; removing the diacritic units always gives the letters-only sequence.

### S2: CTC targets
- `build_ctc_target(passage, inventory, positions=None, include_separator=True)` joins the words' units with `|` and keeps, for every unit, its zero-based passage position, and for every word its stable `surah:ayah:word` ID (taken from the frozen passage map, never recomputed), Ayah ID, unit range and Ayah start and end flags.
- Repeated words and the six identical-Ayah pairs get identical unit sequences but distinct positions and IDs. `validate_ctc_target` reports any mismatch with the frozen passage or the tokeniser.

### S3: frame-probability aligner
- `PosteriorAligner` implements the **existing** `PassageAligner` contract and returns the same `AlignmentHypotheses` as the A4 text aligner. **The unchanged A4 `PassageWordTracker` makes every decision:** the confidence (τ) and margin (μ) rules, the stricter skip, jump and `D-027` margins, `UNCERTAIN`, `OFF_PASSAGE` and keep-last-valid (`D-006`). The A4 text aligner is unchanged, and the new aligner is **not** connected to the live session service.
- **Search:** an incremental CTC Viterbi over the whole passage (blank, letter and separator states per word), with continue, skip (up to 3 words), restart (up to 8 words, or 30 onto an Ayah start) and a filler state for speech not in the passage. A fresh entry starts a new path, as in A4, so a long jump needs fresh evidence.
- **Words:** a word is complete only when the path has passed its last letter and then later speech or a pause (400 ms, or a pause boundary) follows, as the design's decision-delay rule requires. Its credit (about 1.0 for a clean match) comes from the frames aligned to its letters, compared with the best unit in each frame.
- **`D-027`:** `FOLLOWING_AYAH` and `SAME_BREATH_PRECEDING` evidence with the same meaning as in A4 (a pause before the copy defeats a lead-in; continuity is never evidence), and the best path through every other copy is added as a competitor, credited with the same pre-pause context.
- All penalties and thresholds are **untuned placeholders**. Juz 30 updates took about 80 ms each on this laptop with synthetic frames. That is not a latency result.

### S4: metrics
- **Kept separate:** letter-unit error rate and greedy CTC decoding (diagnostic); transcript word error rate and exact-word accuracy (diagnostic); position-tracking quality (primary).
- **Position-tracking quality:** accuracy, precision, false-confirmation rate, uncertain rate, off-passage rate, coverage, word coverage, failure rate, and the signed and absolute position error (mean, median, p95, max).
- **`UNCERTAIN` is never counted as correct.** References of `None` (Basmala words, 109:1) are counted as unscored, not dropped. Every report carries a data kind; a `SYNTHETIC` report's summary states first that it is not a measure of real model accuracy.

### Test results (2026-12-25)
- New tests: S1 and S2, 57 passed; S3 aligner, 47 passed; S3 `D-027`, 84 passed; S4, 23 passed: **211 passed, 0 failed**.
- **`D-027` regression (all six pairs, Juz 30):** an isolated copy is never confirmed; a pause-delimited copy stays `UNCERTAIN`, with the last highlight kept, until the following Ayah resolves it, and the resolution is reported; the wrong copy is never confirmed (including skip and restart cases); a pause before the copy defeats a same-breath lead-in; passages ending on an unresolved copy stay `UNCERTAIN`. With a two-Ayah same-breath lead-in and the default thresholds, 10 of the 12 copies are confirmed at the right copy, and 84:5 and 109:5 stay `UNCERTAIN` (their lead-ins pass through the other copy).
- Full Python suite: **1,097 passed** (886 earlier + 211 new), 0 skipped, 1 known third-party warning. Ruff and Black clean on the new files. No frontend file changed, so the frontend suite was not rerun.

### Limitations and open technical questions
- Synthetic frames are idealised (one clean peak per letter). Real CTC output is noisier and peakier, so every threshold must be tuned on validation data once evaluation audio is permitted.
- The aligner needs non-overlapping frames (a provider sends only new frames); overlapping windows are rejected for now.
- It is not connected to the backend. Connecting it would need the session service to pick the aligner from the provider's capabilities (§4, gap 2), proposed when a real provider exists.
- The Basmala skip at inference (design §4.2 item 3) is still open. Unscored-word handling in evaluation inputs was done in S5 (§8).
- Whether Uthmani signs such as U+06E2 (iqlab) should become units is open; it would need a new inventory version, never an edit of v1.
- S5 was implemented later the same day (§8). S6–S8 have not started.

## 8. S5 implementation (2026-12-25, awaiting review)

**Scope kept.** New code only: `ml/acoustic/eval_inputs.py` and `ml/tests/test_acoustic_eval_inputs.py`, plus `docs/S5_EVALUATION_INPUTS.md`, which has the full record schema, exclusion codes and split-integrity rules. Metadata only: the builders read the frozen split manifest, its summary, the quarantine list and the frozen Tanzil corpus. **No audio was opened**, nothing was downloaded, no model was run, and the manifest, adapter, split code and S1–S4 files are unchanged. Muaalem stays **`INVESTIGATE — NOT APPROVED`**; building inputs from its metadata is not a rights determination.

**What it builds.**
- **T1:** one record per clip, holding the clip's zero-based positions in its Surah passage (or, optionally, the whole of Juz 30), its stable word IDs, its S2 CTC target, flags for clips starting right after an unvoiced Basmala, and the expected `D-027` outcome for clips entirely inside an identical-Ayah copy.
- **T2:** per-reciter, per-Mushaf, per-Surah streams in recitation order, with boundary references, plus seeded skip, substitute and restart variants.
- **T3:** off-passage pairs whose negative passage cannot contain the clip's text.
- **Exclusions:** 18 explicit reason codes; every row is accounted for (`rows_read == included + excluded`).

**Results on the real manifest (metadata only, not accuracy).**
- All 282,448 rows became T1 records with **0 exclusions**. The per-split counts (208,573 / 31,730 / 42,145) and reciter sets match the frozen split exactly.
- MVP-only: 11,544 / 1,771 / 2,354.
- MVP clips that must give `UNCERTAIN` (identical Ayahs): 159 / 24 / 32 with single-Surah passages, and 236 / 36 / 48 with the Juz 30 passage.
- Two independent full runs gave the same digest.
- Three clips have timestamps that disagree with their duration by more than 1 s. They are kept and flagged, because T1 does not use source timestamps.

**Tests.** 71 new tests, all passed, using synthetic metadata rows only. Full Python suite **1,168 passed** (1,097 + 71), 0 skipped, 1 known third-party warning. Ruff and Black clean on the new files.

**Open for S6.** How to score identical-Ayah clips (correct abstention, or reported separately); T2-sub scoring; T2 silence and pacing; whether `source_time_s` can reconstruct true gaps. Details: `docs/S5_EVALUATION_INPUTS.md` §8.

## 9. S6 evaluation protocol (2026-12-25; adopted under `D-040`)

**Documentation only.** `docs/S6_EVALUATION_PROTOCOL.md`. No code was changed, and no audio, download, model or training was involved. **No evaluation has been run.**

**What it fixes in writing.**
- Recognition metrics (CER per unit set, LER, WER) are kept in a separate, *diagnostic* family.
- Position metrics:
  - **segment alignment accuracy**, the headline compared with the preserved 85% target;
  - end-word and within-k accuracy, range IoU;
  - coverage, kept separate from accuracy, plus selective accuracy;
  - false-confirmation rate, uncertain rate, off-passage, failure and no-speech rates;
  - signed and absolute position error.
  - Each metric states how `UNCERTAIN` is treated.
- T1, T2 and T3 outcome classes.
- Identical-Ayah clips are reported separately: correct abstentions apart, premature or wrong-copy confirmations must be 0, and these clips are excluded from the headline.
- Basmala and 109:1 stay unscored; confirming an unvoiced word in a Muaalem stream is a false confirmation.
- T2 silence and false-move rules; skip, restart and substitute scoring.
- Latency keeps the `D-026` definition: end-to-end p95 ≤ 2.5 s is the acceptance figure, backend figures are labelled, the backlog check is required, and clip-end delay has no threshold.
- Grouping per split, reciter, Mushaf, Surah, passage mode and category, with micro and macro figures and the worst reciter.
- Two-level bootstrap intervals and sample counts.
- Validation-only threshold selection, a frozen-configuration hash, one test run per configuration, and a report template.

**Findings.**
- No defect in S1–S5.
- S4's per-decision metrics give the end-word figures, but not segment accuracy, outcome classes, grouping, intervals or latency. These are listed as implementation gaps (protocol §14).
- The design doc's coverage wording ("not `UNCERTAIN`") is looser than S4's "confirmed / scored". This is flagged for decision, and the design doc is unchanged.
- Same-breath `D-027` resolution cannot be tested with the current clip data; it stays covered by the S3 synthetic tests only.

**Needs the user.**
- Nine proposed defaults (protocol §15, D-S6-1 to D-S6-9), recordable as D-040 if approved.
- Twelve open questions (§16). The most important is **how a predicted word range is obtained for segment accuracy (Q1)**, because it defines the headline metric.

**Checks.** The worked examples were computed with the S4 functions on synthetic inputs and match the hand calculations. The S4 and S5 tests were rerun: 94 passed. No code changed, so the full suite was not rerun.

**Decision (2026-12-25, `D-040`).**
- D-S6-1 to D-S6-9 are approved. For D-S6-4 the tuning order is approved, but the false-confirmation limits ε and ε₃ stay open.
- Q1 is answered: the headline is now **chunk-level word-position accuracy**. The tracker's single word position is compared with a manually verified reference word at predefined scoring timestamps. Only an exact match is correct. `UNCERTAIN` is not correct and is reported separately, and confirmed-only accuracy is shown with coverage.
- No range metrics are used, and IoU is out of the headline.
- The 85% target is preserved and compared with this metric.

**Consequences.**
- No headline result is possible until a manually annotated reference set exists (protocol Q8).
- Manifest-range figures (T1 clip end, T2 boundaries) remain secondary and labelled "dataset reference".

**New open questions:**
- the scoring-timestamp schedule (Q1a);
- latency-free or displayed-output prediction (Q1b);
- tuning before validation annotation exists (Q13);
- the SRS wording (Q14).

**User clarifications (2026-12-25), recorded in the protocol.**
- No 85% result can be claimed without a manual reference set and permission for its audio.
- The scoring-time schedule must be fixed before the evaluation code is written.
- Dataset-reference metrics are diagnostics, never a substitute for manual references.
- Q14 (SRS wording) must be settled before the requirement is presented as aligned with the SRS.
- `NEAR` (confirmed, not exact) and `UNCERTAIN` (no confirmation) are separate categories, both incorrect for the headline.
- The near tolerance k is new open question Q15; no default is assumed.
- Adoption does not authorise evaluation or model experiments.

## 10. S7 audio storage and privacy plan (2026-12-25, awaiting review)

**Documentation only.** `docs/S7_AUDIO_STORAGE_AND_PRIVACY_PLAN.md`. No audio was downloaded, recorded, opened or deleted. The only file check was listing the names and sizes of the locally retained shards.

**What it covers.**
- Five kinds of audio and derived data, kept separate: live app audio, dataset audio, participant audio, derived data, and annotations.
- The binding Phase 1 live-audio rules, unchanged: in memory only, never stored, logged or sent to third parties.
- The dataset permission gate.
- Storage location and manifest, shard-by-shard processing and cloud transfer.
- Participant consent, as separate unticked choices per purpose, with minors covered.
- Derived data inheriting its source's rights.
- Retention and the deletion procedure.
- Access control and encryption.
- Logging restrictions, temp-file handling and failure cleanup.

**Findings.**
- About **3.65 GB of retained Muaalem audio** (11 shards, Juz 30, including all four test reciters) is still on disk from the verification.
- §1 of this review wrongly said the shards were deleted; it has been corrected.
- Validation (~10.4 GB) and test (~13.3 GB) audio wouldn't fit in the 8.9 GB free on C:. These are rough proportional estimates.

**Needs the user.**
- Nine proposed defaults (D-S7-1 to D-S7-9), recordable as the next free decision number (D-042; D-041 was used for the tracking-event contract) if approved.
- Eight open questions. The most pressing:
  - keep or delete the retained subset (Q1);
  - whether the project folder is cloud-synced (Q4);
  - whether disk encryption is on (Q5);
  - where permitted audio would be stored (Q6, tied to `D-032`).

