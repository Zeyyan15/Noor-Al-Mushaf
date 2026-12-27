# Acoustic Model Experiment Design

> **Role (`D-031`, 2026-12-18): this document is the Implementation Phase 2 research plan.**
> - Implementation Phase 2 (acoustic model research, training and integration) begins after Implementation Phase 1 (the functional live-highlighting application, `docs/PHASE1_APPLICATION_PLAN.md`) is complete.
> - The experiment order **E0 → E1 → E1-abl → E2 → E3 → E4 is unchanged**, and all decisions recorded here (`D-021`–`D-030`) stay in force.
> - The Implementation Phase 1 temporary recognition provider is **outside** this document. Using an off-the-shelf model as that provider is not the E0 or E3 experiment, and no accuracy claim is made for it.
> - Readiness review (2026-12-25, documentation only, no experiment started): `docs/PHASE2_READINESS_REVIEW.md`.
> - "Implementation Phase 1/2" are distinct from the historical foundation phases ("Phase 1" Quran text, "Phase 2" audio sourcing) mentioned below.

Status: **PROPOSAL, planning only (2026-12-17).** Nothing in this document has been run. No model has been trained, fine-tuned, downloaded or evaluated. No Muaalem audio was loaded for this design. Every number below is either taken from a cited source or marked as a target or UNKNOWN; none is a result.

Revision 6 (2026-12-18) applies the review of the register:
- The Quran-Lab Zipformer is **excluded from all Noor-Al-Mushaf experiments** and kept only as a documented research reference.
- The XLS-R-300M weight licence is marked **UNRESOLVED**. It stays the preferred technical candidate.
- The Wav2Vec2-BERT 2.0 language-count discrepancy is recorded as found: 96 language codes in the Hugging Face metadata vs "more than 143 languages" in the card text.

The experiment order and frozen decisions are unchanged.

Revision 5 (2026-12-17) adds the model-licence register (§3.5). It covers the displayed licences of XLS-R-300M (Apache 2.0), Wav2Vec2-BERT 2.0 (MIT) and Quran-Lab Zipformer (NPL-1.3, gated), recorded separately for six uses. XLS-R-300M is the recommended first candidate, Wav2Vec2-BERT 2.0 a comparison candidate, and the Zipformer a restricted inference/reference candidate (superseded by revision 6: the Zipformer is excluded and the XLS-R weight licence is UNRESOLVED). The experiment order and frozen decisions are unchanged.

Revision 4 (2026-12-17) applies the scope decision D-029:
- the FYP is an academic research prototype;
- commercial deployment is out of FYP scope;
- data and models licensed for academic research and training may be investigated, but nothing is approved automatically.

It also revisits D-025 (§0, §2.1 approach B, §7, §8). No technical decision, split, test-set protection or uncertainty rule is changed.

Revision 3 (2026-12-17) applies the review decisions D-025–D-028 (`docs/DECISIONS.md`):
- D-025: no training on Muaalem (§0, §7, §8).
- D-026: latency acceptance criterion (§5.5).
- D-027: strict identical-Ayah policy (§1.4).
- D-028: letter-based CTC direction; encoders remain unverified candidates (§3).

Revision 2 (2026-12-17), after review. The changes:
- §0 added: separate levels of permission.
- §1.4 rewritten: rules for the identical Ayahs.
- §3 revised: model candidates are not selections.
- §4.4 added: the complete process from CTC output to word position.
- §5 restructured: transcript quality kept separate from tracking quality.
- §5.5 added: latency components and how the 2.5 s target is evaluated.
- §5.8 added: test-set limits and a future plan for evaluation under user conditions.

Licensing: `obadx/muaalem-annotated-v3` is **NOT APPROVED** at every permission level defined in §0. It is classified **INVESTIGATE — NOT APPROVED** (`docs/DATASETS.md`). This document does not change that, and does not claim permission to use any dataset or model.

Inputs read for this design:
- `docs/PROJECT_STATE.md`, `docs/DECISIONS.md` (D-001–D-024), `docs/DATASETS.md`, `docs/MUALEM_SPLIT_DESIGN.md`, `docs/MUALEM_SCHEMA_ANALYSIS.md`, `docs/AUDIO_DATASET_INQUIRY.md`.
- Papers:
  - **P1**, Muaalem (arXiv 2509.00094v2).
  - **P2**, Iqra'Eval 2025 shared task (ArabicNLP 2025).
  - **P3**, Applied Sciences 16:9905, multimodal Arabic phoneme classification.
  - **P4**, the H-QRF hybrid Quran-recitation framework.
- Project documents: the SRS/SDS (`Noor-ul-Mushaf -SRS-SDS`) and the planning templates in `Noor Al Mushaf/Templates/` ("implementation pipeline (no-GPU route)" and "research review and novelty plan").

Wherever this document gives facts about third-party models taken from those templates or papers, they are **as reported there and not verified against model cards in this task**. No model card or weight file was fetched.

---

## 0. Permission levels (read first)

There are four separate permissions (redistribution, P-D, was added with D-029). A permission at one level does not imply any other level.

| Level | What it covers | Evidence needed | Muaalem status |
|---|---|---|---|
| **P-R: research use of the dataset** | downloading, inspecting, analysing and evaluating on the data for non-commercial research | terms from the rights holders (dataset publisher **and** owners of the underlying recordings) that allow this use | **NOT APPROVED.** The technical verification pass (2026-12-13 to 16) was done at the user's request to check data integrity. It is not a rights determination |
| **P-T: training or fine-tuning** | using the data to change model weights, even if the weights are never released | explicit permission covering training or derivative models from the rights holders of the audio | **NOT APPROVED** |
| **P-D: redistribution** (added with D-029) | sharing the data, derived data, or trained weights outside the project (e.g. thesis artefacts, a public release) | explicit redistribution permission from the rights holders, covering the data and the recordings | **NOT APPROVED** |
| **P-C: commercial deployment** | shipping, selling or serving a model trained or tuned on the data, or features powered by it, in a commercial product. **Outside the current FYP scope (D-029)**; kept for any future commercialisation, which is neither promised nor authorised | explicit commercial permission from the rights holders, covering both the data **and** the recordings (`DATASETS.md`, historical commercial-use requirement) | **NOT APPROVED** |

Why the MIT label is not enough:
- `obadx/muaalem-annotated-v3` is **tagged `mit`** on Hugging Face. That tag is **metadata supplied by the uploader**.
- It does **not** show that the uploader holds rights to the recordings. The `moshaf_metadata` table lists IslamWay, MP3Quran and Zekr as the audio sources.
- No rights-holder, consent or commercial-training statement was found. The project page says "All rights reserved", which conflicts with the tag.
- The project's planning templates call the dataset "MIT". That wording is not evidence either. `docs/DATASETS.md` remains authoritative.

The same levels apply to **every model checkpoint** this design names: pretrained encoders, Whisper checkpoints and Muaalem-derived models.
- A checkpoint's licence covers the weights.
- The terms of its pretraining data may add further limits.
- A model **trained on** NOT APPROVED data inherits that data's restrictions at levels P-T, P-D and P-C, whatever licence its weights carry.

Status changes only when the evidence in the table is obtained and recorded in `docs/DATASETS.md`, with the decision in `docs/DECISIONS.md`.

- **D-025 (2026-12-17):** no research-only or commercial training on Muaalem is authorised.
- **D-029 (2026-12-17) revisits it.** The FYP needs P-R and P-T only, plus P-D if data or weights are shared. P-C is out of FYP scope.
- **Muaalem:** research-only training may now be *considered*, but only after its research-training permission (P-T) and underlying audio rights are verified. Until then, no training, and Muaalem stays **INVESTIGATE — NOT APPROVED**.
- **Alternative datasets** with verified research-training rights may be investigated, each documented in `DATASETS.md` before any download.
- **Research-only terms:** a model trained under them cannot later be deployed commercially without new rights for its training data.

---

## 1. Problem formulation

### 1.1 What the system must do

The system is given:
- an audio stream `x` (16 kHz, mono, PCM);
- a passage `P`, selected by the user through the frozen Phase 1 passage logic: an ordered word sequence `w_0 … w_{N-1}`. Each word carries a zero-based passage position (D-005, D-015) and a global word ID `surah:ayah:word` (1-based, Tanzil Uthmani v1.1).

At each decision time `t` it outputs one tuple:

| Field | Meaning |
|---|---|
| `position` | zero-based index `k` in `P` of the last word confirmed as recited, or the last valid value if not confirmed |
| `word_id` | global ID of `w_k` |
| `status` | `tracking`, `UNCERTAIN`, `paused` or `off_passage` |
| `confidence` | calibrated score in [0, 1] for the current decision |

Rules:
- **R1, constrained search.** Recognition is restricted to the selected passage. The system never decodes open vocabulary into an unrelated location.
- **R2, abstention.** If the evidence does not clear a threshold tuned on validation data, the system returns `UNCERTAIN` and keeps the last valid highlight (D-006). It never invents a position. This is an SRS requirement: low-confidence or unrecognised input must not falsely confirm a position.
- **R3, near-monotonic progress.** Position normally moves forward. Backward moves are allowed only as **restarts**, which are normal in tilawah after a pause (waqf, then ibtida). The dataset confirms this: there are 16,717 clip overlaps (`MUALEM_SCHEMA_ANALYSIS.md` §11). Restarts may go to a recent word or to an Ayah start. Forward jumps beyond a small window need strong evidence.
- **R4, no Tajweed judgement.** This experiment estimates position only. No pronunciation-correctness or Tajweed claims are made (D-007).

### 1.2 Two forms of the same problem

| Form | Input | Output | Purpose |
|---|---|---|---|
| **Offline clip localisation** | one complete clip plus passage `P` | start and end word positions of the clip within `P` | first experiment; directly checkable against the current segment-level labels |
| **Online tracking** | audio delivered in chunks plus `P` | the tuple above at every decision step | the product behaviour; evaluated by simulation (§5.3) |

The online form reuses the offline machinery: acoustic posteriors plus constrained alignment, run repeatedly over a moving buffer.

### 1.3 Ground truth that exists today

- The approved manifest (`mualem_split_v1.jsonl`, D-021–D-024) gives, for each clip:
  - `reciter_id`, `moshaf_id`, `segment_index`;
  - `start_word_id`, `end_word_id`, `word_ids`;
  - `duration_s`, `source_time_s`.

  These are **clip-level** labels: which words a pause-delimited clip covers.
- There are **no word-level or phoneme-level timestamps** (`MUALEM_SCHEMA_ANALYSIS.md`). Any metric that needs to know *when* a word was spoken inside a clip cannot be computed from this data (§5.6).

### 1.4 Identical Ayahs: when context resolves the position and when to return `UNCERTAIN`

These Ayah pairs in Al-Fatiha + Juz 30 have **identical** text in the canonical Tanzil Uthmani v1.1 (checked 2026-12-17 from the canonical file; read-only).

| Pair | Words per copy | Words between copies | Preceding Ayahs differ? | Following Ayahs differ? |
|---|---|---|---|---|
| 83:9 = 83:20 | 2 | 56 | yes: 83:8 ends سِجِّينٌ, 83:19 ends عِلِّيُّونَ (first 3 words shared) | yes: 83:10 vs 83:21 |
| 83:23 = 83:35 | 3 | 56 | yes: 83:22 vs 83:34 | yes: 83:24 vs 83:36 |
| 84:2 = 84:5 | 3 | 7 | yes: 84:1 vs 84:4 | yes: 84:3 vs 84:6 |
| 109:3 = 109:5 | 5 | 5 | yes: 109:2 vs 109:4 | yes: 109:4 vs 109:6 |

**Extension (D-027, user, 2026-12-22): two further pairs with identical matching text.** Their display text differs by exactly one mark, which the frozen matching normalisation removes, so recognised text cannot tell the copies apart. They receive exactly the same handling and test cases as the four pairs above (verified 2026-12-22 from the frozen data; read-only). The "words between copies" figures for 83:9/83:20 and 83:23/83:35 above were corrected on 2026-12-22 from 58 and 57 to 56 (words strictly between the copies, recounted from the frozen data).

| Pair | Display difference | Words per copy | Words strictly between copies | Preceding Ayahs differ? | Following Ayahs differ? |
|---|---|---|---|---|---|
| 79:33 ≈ 80:32 | shadda (U+0651) on the first letter of 80:32:1 | 3 | 163 | yes: 79:32 vs 80:31 | yes, from the third word: 79:34 and 80:33 both begin فَإِذَا جَآءَتِ |
| 82:13 ≈ 83:22 | U+06E2 (small high meem, isolated form) on 82:13:4 | 4 | 132 | yes: 82:12 vs 83:21 | yes: 82:14 vs 83:23; but 83:23 is itself a copy (of 83:35), so 83:22 is resolved by rule 1 only once 83:24 is heard |

The audio of a copy, on its own, carries **no** information about which copy it is.

**Policy (D-027, adopted 2026-12-17): the strict uncertainty policy.**
- The system **never confirms a repeated Ayah only because it follows the previous confirmed position**.
- The stored position `k_last` is never evidence on its own.
- While the reader is in the repeated text, the tracker may keep both copies as **internal candidate hypotheses** (and log them). It returns `UNCERTAIN` and keeps the last valid highlight (D-006) until there is sufficient evidence **in the audio** (defined below).
- A possibly wrong position is **never displayed as confirmed and then corrected later**.

**Candidates.**
- When the recited text matches a repeated Ayah, **both copies inside the selected passage are always candidates**.
- For these Ayahs the search window is widened to include the other copy. The window limit is not used to rule a copy out, because that would be resolution by stored position.
- Ambiguity exists only if both copies are in the selected passage (R1). For example, a passage 84:1–84:3 contains only one copy, so nothing is ambiguous.

**Sufficient evidence.** A copy is confirmed only when one of the following holds, **and** both of these are met:
- the required confidence (≥ τ);
- the stricter candidate-separation margin: its best path beats the best path through the other copy by at least `μ_rep` (> μ; tuned on validation only).

Paths that would need skip or restart arcs to reach the other copy are always included as competitors, with their normal penalties.

1. **Following Ayah** (sufficient on its own):
   - after the repeated text, the reader recites the words of the next Ayah, where the two copies' continuations differ (e.g. 109:4 vs 109:6);
   - those words are confirmed.
2. **Preceding context from the same continuous breath** (clarified in D-027, 2026-12-17). All of these conditions must hold:
   - **a. Present and independently matched.**
     - The distinguishing preceding words are present in the **current audio**.
     - They are matched on their own acoustic evidence against the expected passage context, i.e. the words that precede *that* copy.
     - A stored or previously confirmed position does not count as that match.
   - **b. Leads directly into the repeat.** Those words lead directly into the repeated Ayah, with no intervening pause, along one continuous aligned path.
   - **c. No pause is not evidence.** The absence of a pause is **never sufficient evidence by itself**. It only links the independently matched preceding words (a) to the repeated text.
   - **d. Confidence and margin.** The alignment meets the required confidence (τ) and the stricter margin (`μ_rep`) stated above.
   - Example: one breath covering the end of 83:19 (… عِلِّيُّونَ) and 83:20.
   - **Excluded:** a previously confirmed preceding Ayah followed by a pause **cannot** resolve the ambiguity (U2). That would be continuity from the stored position.

If neither rule is satisfied, the evidence is insufficient. The system returns `UNCERTAIN` and keeps the last valid highlight (D-006).

**On resolution:**
- The repeated words and the resolving words are confirmed together.
- The highlight moves directly from the last valid position to the resolved position.
- The log records the resolution route (1 or 2) and the resolution delay.

**`UNCERTAIN` is returned in every other case, including:**
- U1. Entering a repeated Ayah after a pause, at passage start, after a lost or `UNCERTAIN` state, or after a jump.
- U2. Entering a repeated Ayah directly after a confirmed preceding Ayah, but with a pause in between. This is the case the old continuity rule would have confirmed.
- U3. A possible skip. Example: the reader confirms 109:2, pauses, recites the 109:3/109:5 text, then continues with 109:6. The output stays `UNCERTAIN` through the repeated text. Rule 1 then resolves to 109:5 once 109:6 is confirmed. 109:3 is never shown.
- U4. Offline localisation of an isolated clip whose words are entirely inside one copy: the output is `UNCERTAIN` with **both** candidate positions. A single confident choice is a false confirmation, even if it names the right copy.
- U5. A restart into repeated text whose target copy is not established by rule 1 or 2.
- U6. **The passage ends without resolution.**
  - The selected passage contains both copies and stops before the distinguishing following Ayah. Examples: passage 84:1–84:5, or 109:2–109:5.
  - No rule-2 evidence exists in that case.
  - Words outside the passage are not used, so the status stays `UNCERTAIN` at passage end.

**Test cases** (each pair kept as a separate test group; built from manifest rows of validation/test reciters for evaluation, and from synthetic posteriors for unit tests):

| Pair | Case | Expected output |
|---|---|---|
| all four | T1: isolated clip of either copy | `UNCERTAIN`, both candidates |
| all four | T2 normal order (single-Ayah, pause-delimited clips) | `UNCERTAIN` during the repeated clip; resolved to the correct copy once the following Ayah is confirmed (rule 1) |
| all four | T2-skip: the clips between the copies are dropped (e.g. 109:2 → 109:5 → 109:6; 84:1 → 84:5 → 84:6) | `UNCERTAIN`, then the later copy via rule 1; never the earlier copy |
| all four | T2-restart: the repeated clip is repeated | `UNCERTAIN` until rule 1 or 2 |
| 84:2/84:5, 109:3/109:5 | passage ending at the second copy (U6) | `UNCERTAIN` at passage end |
| all four | synthetic: one continuous utterance spanning the preceding distinguishing words and the copy (rule 2) | confirmed only if conditions 2a–2d all hold (independent match of the preceding words, no pause, confidence ≥ τ, margin ≥ `μ_rep`) |
| all four | synthetic: no pause before the copy, but the preceding words are missing from the current audio or fail their independent match | `UNCERTAIN`: no pause alone is not evidence (2c) |
| all four | synthetic: preceding distinguishing words matched, then a pause, then the copy | `UNCERTAIN` (U2) until the following Ayah resolves it |
| all four | synthetic: same-breath preceding words matched, but confidence or margin below threshold | `UNCERTAIN` |
| 83:9/83:20, 83:23/83:35 | copies 56 words apart; the window would normally hold one | still `UNCERTAIN` until rule 1 or 2 (no window exclusion) |

**Metrics for this group** (reported separately; never pooled into NFR-07):
- **premature confirmations:** the repeated text confirmed before rule 1 or 2 evidence. Must be **0**; any non-zero count is a policy violation;
- wrong-copy confirmations (counted in the false-confirmation rate);
- resolution rate;
- resolution delay (time from the end of the repeated text to resolution);
- unresolved-at-end rate.

**Single-Ayah clips.** The manifest's clips are single-Ayah and pause-delimited. In T2, therefore, resolution normally comes from rule 1. Rule 2 can be tested only with synthetic posteriors until continuous recordings exist.

**Shorter repeats:**
- Shorter repeated phrases are not covered by this policy. Examples: the shared opening وَمَآ أَدْرَىٰكَ مَا of 83:8 and 83:19; 94:5 vs 94:6, which differ only by the leading فَ.
- They are handled by the general margin rule (§4.4) and reported as a "near-repeat" error category (§5.7).

---

## 2. Comparison of model approaches

"Streaming" in this section means the model can produce stable output for new audio **without recomputing over all past audio and without future context beyond a small fixed look-ahead**. Accepting audio chunks is not streaming: a full-attention encoder run on overlapping windows is *pseudo-streaming*, and its latency includes the window and right-context lengths.

### 2.1 Approaches

**A. CTC acoustic model: fine-tuned self-supervised encoder plus linear CTC head**
- Examples (all reported in P1/P2):
  - wav2vec2-base (~95M);
  - XLS-R 300M / 1B;
  - Wav2Vec2-BERT 2.0 (~0.6B; used by P1 and by the best P2 team);
  - mHuBERT, WavLM, HuBERT.
- **Use in Noor-Al-Mushaf:**
  - outputs per-frame log-posteriors (about 20 ms per frame) over a unit set: characters or phonemes;
  - Viterbi forced alignment against the passage's token sequence gives the best path with free start and end, plus an alignment score;
  - the word containing the last aligned token is the position.
- **Word timing:** comes **directly** from the alignment path, because word boundaries are explicit in the reference token sequence. Precision is limited by CTC's "peaky" spikes, which mark *that* a token occurred more reliably than its exact start and end. Boundary accuracy is UNKNOWN until word-level ground truth exists.
- **Compute:**
  - expected, **not verified**: fine-tuning ~95M–300M encoders on an 8 GB GPU is commonly done with fp16, gradient checkpointing and accumulation;
  - ~0.6B is expected to be tight on 8 GB;
  - CPU inference for the smaller sizes is plausible.

  All of this must be measured (§6).
- **Strengths:**
  - P1 reports 0.21% average phoneme error rate (PER) on held-out expert Mushafs with Wav2Vec2-BERT plus CTC heads, no LM;
  - CTC plus forced alignment is the standard route to constrained alignment;
  - no hallucination: the reference decides what can be output;
  - posteriors provide confidence signals.
- **Limitations:**
  - these encoders use full (non-causal) attention, so they are **not streaming**;
  - P1's 0.21% is on expert male studio recitation; on learners (qdat_bench) P1 reports 5.8% PER, a large domain gap;
  - P1 trained on an H200 (141 GB), which does not transfer to this hardware.
- **Streaming suitability:** pseudo-streaming only. Run on a sliding window, e.g. 2–4 s with 0.5 s hops; the parameters are to be tuned. The template reports edge degradation for chunked Muaalem-mini runs and recommends overlapping windows and merging. Latency is window hop + right context + compute + decision delay.

**B. Streaming-native CTC or transducer model (Zipformer2 / chunked Conformer)**
- **Use:** same alignment back end as A, but the encoder runs causally with chunked attention and limited look-ahead.
- **Word timing:** from CTC alignment, as in A. Transducer timing would need its own alignment.
- **Compute:**
  - training from scratch or by distillation is a multi-week effort, and on an RTX 4060 the time is UNKNOWN;
  - inference is designed for CPU and mobile.
- **Strengths:**
  - genuinely streaming, with fixed small latency;
  - the templates report a Quran-specific Zipformer (Quran-Lab `zipformer_p-arabic-v3`) at PER 1.43% studio, 3.65% phone, 9.10% unseen reciter, 0.48 s chunks. These figures are as reported and unverified.
- **Limitations:**
  - that model is under the **Quran-Lab No-Profit License 1.3 (NPL-1.3), gated with manual approval** (verified 2026-12-17; the templates cited NPL-1.2). It can never be used commercially. Training on it or its outputs needs written permission, and comparing our models against it would make them NPL Derivatives (§3.5.4). **Excluded from all Noor-Al-Mushaf experiments (2026-12-18)**, because the project does not accept the NPL-1.3 §15 obligations. No access request, download, inference, comparison or use of its outputs. It remains a documented research reference only (§3.5.4);
  - building our own needs training infrastructure we do not yet have.
- **Streaming suitability:** yes, by design. This is the **target architecture after the baseline**, not the first experiment.

**C. Existing Arabic ASR adapted for constrained alignment, without Quran training**
- **Use:**
  - take an existing Arabic CTC model, e.g. a wav2vec2-XLSR-53 Arabic model (P2's Metapseud team started from one);
  - normalise the passage text to the model's alphabet, mostly undiacritised letters;
  - run the same constrained alignment as A, with **zero training**.
- **Word timing:** from alignment, as in A.
- **Compute:** inference only; runs on CPU.
- **Strengths:**
  - tests the whole alignment, tracking and evaluation harness before any training decision;
  - provides a lower-bound baseline.
- **Limitations:**
  - trained on Modern Standard Arabic read speech, not tartil, so madd lengths and Quranic orthography differ;
  - the licences of the weights and their training data are UNKNOWN and must be documented before download;
  - expected accuracy is UNKNOWN.
- **Streaming suitability:** pseudo-streaming, as in A.

**D. Whisper family (encoder-decoder, autoregressive)**
- **Use:**
  - (i) Free decoding of a window, then text-level matching against `P` (approach E). The P1 pipeline used Tarteel `whisper-base-ar-quran`, reported WER 5.75%, with 10 s sliding windows.
  - (ii) Scoring: force-decode candidate reference spans and compare likelihoods, to verify or re-identify a passage.
- **Word timing:** **not native**. Whisper predicts segment-level timestamp tokens. Word timestamps need extra heuristics, such as DTW over cross-attention weights, or a separate CTC aligner.
- **Compute:** whisper-base is ~74M; medium ~769M; large-v3 ~1.55B (P2: ANLPers). Autoregressive decoding costs more per second of audio than a CTC forward pass.
- **Strengths:**
  - strong at identifying *which* Ayah is being recited;
  - quick-start candidate for recovery, "where am I?" re-localisation.
- **Limitations:**
  - fixed 30 s input window;
  - can hallucinate or "correct" toward fluent text. P1 deliberately avoided an LM "to capture what the user actually said";
  - P2's Whisper-large-v3 phoneme system (F1 0.3224) scored below the SSL plus CTC baselines (F1 0.4414).
- **Streaming suitability:** **no** native streaming. Wrappers re-decode growing windows and need agreement policies, adding seconds of latency.
- **Role:** comparison and recovery, **not** the primary tracker.

**E. ASR transcript, then text alignment (Tasmeea-style)**
- **Use:**
  - any recogniser (A–D) emits a token string;
  - a fuzzy matcher aligns it to a window of the reference:
    - P1's Tasmeea uses Levenshtein matching with a moving pointer, sending matches below 85% to human review;
    - the template proposes Smith-Waterman local alignment over the last 15–20 phonemes every 0.5 s, moving only on a clear margin.
- **Word timing:** only if the recogniser emits per-token times (CTC greedy output does).
- **Compute:** negligible beyond the recogniser.
- **Strengths:**
  - simple and robust to insertions;
  - easy to inspect;
  - the template explicitly addresses repeats, pauses and restarts.
- **Limitations:**
  - hard decisions are discarded before matching, so it loses the acoustic probabilities that forced alignment keeps;
  - errors compound across the two stages;
  - confidence comes from string similarity, not acoustics.
- **Streaming suitability:** inherits the recogniser's suitability.
- **Role:** a strong **ablation** against direct posterior alignment, and a fallback.

**F. Classical forced alignment (HMM-GMM / Kaldi-style, Montreal Forced Aligner)**
- **Use:** offline alignment of known text to audio with a pronunciation lexicon.
- **Word timing:** yes, and often sharper boundaries than CTC.
- **Compute:** CPU and fast, but offline.
- **Strengths:** produces candidate word timestamps for annotation and evaluation tooling.
- **Limitations:**
  - needs a Quranic lexicon or phonetiser;
  - not designed for real-time tracking;
  - the licence and suitability of pretrained Arabic acoustic models are UNKNOWN.
- **Streaming suitability:** no.
- **Role:** possible **pre-annotation tool** for the word-timestamp evaluation subset (§5.6), always hand-corrected. Not the tracker.

**G. Utterance-level classification (P3)**
- **Use:** classifies a ≤4 s isolated phoneme recording by fusing UniSpeech-large embeddings with BERT over Whisper text.
- **Assessment:**
  - not an alignment method;
  - pooled embeddings discard timing;
  - P3 warns that Whisper output is not an expert phoneme transcription.
- **Role:** not suitable for position tracking. Recorded for completeness only.

**H. Reference-audio template matching (DTW over acoustic features against a qari recording)**
- **Use:** align the user's audio to a reference recitation of `P` whose word times are known.
- **Assessment:**
  - needs reference audio with commercial rights and word timings, which we do not have;
  - sensitive to speaker, pace and maqam differences.
- **Role:** not proposed.

**Architecture note (P4, H-QRF):** P4 separates detection from knowledge-based reasoning and expert validation. The recommended design keeps the same separation:
- **acoustic model** → frame posteriors;
- **aligner/tracker** → position, status, confidence;
- **application** → display and logging.

Future pronunciation feedback stays behind expert validation (D-007).

### 2.2 Summary table

| | Word timing | Streaming | Train needed | Fits RTX 4060 for training | CPU inference | Role |
|---|---|---|---|---|---|---|
| A. SSL encoder + CTC + forced alignment | from alignment | pseudo | fine-tune | expected for base/300M, 0.6B tight; **unverified** (VRAM UNKNOWN, D-010) | plausible, measure | **initial experiment (letter CTC)** |
| B. Streaming Conformer/Zipformer CTC | from alignment | **yes** | full train or distil | UNKNOWN | designed for it | follow-up target |
| C. Off-the-shelf Arabic CTC + alignment | from alignment | pseudo | none | n/a | plausible | zero-training control |
| D. Whisper (base…large) | no (heuristic/extra aligner) | no | optional | base/small yes | base plausible, large no | comparison / recovery |
| E. ASR → text alignment | only via recogniser | inherits | inherits | inherits | cheap | ablation / fallback |
| F. HMM-GMM / MFA | yes | no | lexicon + model | n/a | yes | annotation aid only |
| G. Utterance classification (P3) | no | no | yes | — | — | not suitable |
| H. Reference-audio DTW | via reference | partial | no | — | yes | not proposed (no rights) |

---

## 3. Recommended baseline architecture and rationale

### 3.1 Recommendation

**Recommended initial experiment: a letter-based CTC model (approach A).** Direction confirmed by D-028.
1. A pretrained self-supervised speech encoder;
2. plus a single linear CTC head over **Arabic letter units derived from the Tanzil text**, with a word-separator token;
3. plus constrained alignment against the selected passage (§4.3–4.4);
4. plus a margin-based abstention rule.

Run it offline first (clip localisation), then in pseudo-streaming simulation.

**Encoder: candidates only, none selected (D-028).** None of these is approved.
- Their licences, the terms of their pretraining data and their hardware needs on this machine have **not been verified**.
- Sizes are approximate figures from the papers and templates.

| Candidate | Reported size | Why it is a candidate | Unverified items |
|---|---|---|---|
| XLS-R-300M (**preferred technical candidate**, §3.5) | ~300M | multilingual pretraining including Arabic; CTC fine-tuning widely used (P2: Hafs2Vec used the 1B variant) | **weight licence UNRESOLVED** (Apache-2.0 metadata tag, no licence file; upstream fairseq repository MIT), the pretraining-data terms, VRAM and throughput on the RTX 4060, CPU latency |
| Wav2Vec2-BERT 2.0 (**comparison candidate**, §3.5) | ~0.6B | encoder of P1 (Muaalem) and of the best P2 system (BAIC); displayed licence MIT (metadata tag; no licence file in the repository) | the same, plus whether it fits at all in the unconfirmed VRAM (D-010) |
| wav2vec2-base class | ~95M | small; useful to debug the pipeline and to get a CPU-latency reference | the same; English-only pretraining may hurt accuracy |

**XLS-R-300M is the preferred technical candidate** for the first letter-based CTC experiment, and Wav2Vec2-BERT 2.0 is kept as a comparison candidate. This is a recommendation, not a selection (D-028). **XLS-R's weight licence is UNRESOLVED** (§3.5.2) and must be resolved before download.

It remains subject to:
- dataset permission (D-025 as revisited by D-029; no training data is approved);
- the VRAM and hardware checks (D-010, §6);
- the unresolved licence items in §3.5;
- a measured pilot once training is authorised.

The displayed licences of the encoders do not cover the training data or the resulting project (§3.5).

**Single-head simplification.** Train one phoneme-or-grapheme CTC head only. P1's 10 sifat heads are not needed for position tracking, and the sifat labels sit under the same NOT APPROVED dataset.

### 3.2 Why this baseline

1. **Word positions fall out of the alignment.** Word boundaries are explicit in the reference sequence built from Tanzil `word_ids`. The aligned path gives the current word, and a per-word timing *estimate*, without a second aligner. Whisper needs one.
2. **Constrained by construction.** The decoder can only produce the passage, satisfying R1. Abstention uses real acoustic evidence: path score, best-vs-second margin, blank ratio.
3. **Best evidence in the papers.**
   - P1 (Wav2Vec2-BERT + CTC, no LM) and the strongest P2 teams (BAIC: Wav2Vec2-BERT; Hafs2Vec: XLS-R-1B CTC) all use SSL encoders with CTC.
   - P2's Whisper-large system underperformed the CTC baselines.
4. **Likely feasible on this hardware, not verified.**
   - Fine-tuning encoders of ~95M–300M with mixed precision and gradient checkpointing is commonly done on 8 GB cards. Whether that holds here is unmeasured (§6).
   - Inference is one encoder pass per window, with no autoregressive decoding.
5. **Clean upgrade path.** The aligner, tracker and evaluation harness are encoder-agnostic. A streaming encoder (approach B) can replace A later without changing them.

### 3.3 Why letters (graphemes) rather than phonemes for the first baseline

| | Graphemes from Tanzil (recommended first) | QPS phonemes (P1) |
|---|---|---|
| Reference for any passage | direct from canonical text; word boundaries exact | needs a phonetiser (`quran-transcript`); licence not yet documented |
| Word segmentation of the reference | trivial | hard: idgham/ikhfaa cross word boundaries; hamzat al-wasl disappears in connected reading (template, Step 1) |
| Pronunciation fidelity | lower: Uthmani orthography includes silent letters and small signs; the model must learn the mapping | higher; matches what is heard |
| Training labels | Tanzil text of each clip's `word_ids` (already verified by the adapter) | dataset `phonemes` field (NOT APPROVED data) or phonetiser output |

Run the phoneme variant as experiment **E2** once the phonetiser licence is documented. The choice of unit is an open decision for the user (§7.2).

The grapheme inventory and normalisation must reuse the documented normalisation findings (`reports/eda/unicode_normalization_audit.md`, D-013). Whether diacritics are kept as separate CTC units is part of E1's design: ablate "letters only" against "letters + diacritics".

### 3.4 Experiment ladder

| ID | What | Training | Purpose |
|---|---|---|---|
| **E0** | approach C: off-the-shelf Arabic CTC + same aligner/tracker | none | validate harness; lower bound |
| **E1** | approach A, letter (grapheme) CTC, fine-tuned on the train split; encoder chosen from the §3.1 candidates | yes | **primary baseline** |
| E1-abl | E1 with text-level alignment (approach E) instead of posterior alignment | none extra | does posterior alignment beat string matching? |
| E2 | approach A, phoneme (QPS) CTC | yes | unit comparison |
| E3 | Whisper-base-class model (D) for clip identification only | none or light | comparison / recovery component |
| E4 | approach B streaming encoder | yes | after E1 meets targets; separate approval |

Only E0 runs without training, and even E0 needs its checkpoint's licence documented before download. E1 onward need training authorisation **and** P-T rights for the training data (§0, §8). This document grants neither.

### 3.5 Model-licence register (checked 2026-12-17)

**What was checked.** For each model, these sources were read on 2026-12-17 (repository revision shown):
- the official Hugging Face API metadata: licence tag, gating, file list;
- the model card;
- where present, the repository's LICENSE file;
- for the two Meta encoders, the licence statements of their original GitHub releases.

No weights were downloaded, no access was requested and nothing was installed.

**Displayed licence ≠ legal review.**
- "Displayed licence" means what the repository shows: its metadata tag and, where present, its licence file.
- The "Reading" entries below are a plain reading of that licence text for this project's intended uses.
- **No complete legal review has been done.** Nothing here is legal clearance.

**An encoder's licence covers only the encoder.** It does **not** cover:
- our training data or audio (Muaalem stays INVESTIGATE — NOT APPROVED; D-025 as revisited by D-029);
- the outputs of our fine-tuning;
- the Noor-Al-Mushaf project.

A model fine-tuned from a permissively licensed encoder is still limited by the rights in the data it was fine-tuned on (§0).

#### 3.5.1 Summary

| Model | Repository (revision) | Displayed licence | Gated | Repository size | Role in this design |
|---|---|---|---|---|---|
| XLS-R-300M | https://huggingface.co/facebook/wav2vec2-xls-r-300m (`1a640f32ac3e39899438a2931f9924c02f080a54`, last modified 2022-08-10) | `apache-2.0` card metadata tag only; no licence file. **Governing weight licence: UNRESOLVED** (upstream fairseq repository is MIT) | no | 1,269,743,846 bytes (≈1.27 GB; one weight file, `pytorch_model.bin`) | **Preferred technical candidate** for E1 (letter-based CTC). This is subject to resolving the weight licence, dataset permission (D-025/D-029) and hardware checks (D-010). Not selected or approved; D-028 still applies |
| Wav2Vec2-BERT 2.0 | https://huggingface.co/facebook/w2v-bert-2.0 (`da985ba0987f70aaeb84a80f2851cfac8c697a7b`, last modified 2024-01-25) | `mit` card metadata tag; no licence file in the repository; the upstream Seamless release states MIT for this encoder | no | 4,651,204,179 bytes (≈4.65 GB; two copies of the weights: `model.safetensors` 2.32 GB and `conformer_shaw.pt` 2.33 GB) | **Comparison candidate.** Not selected. Language-count discrepancy unresolved (§3.5.3) |
| Quran-Lab Zipformer (`zipformer_p-arabic-v3`, v3 / v3.1) | https://huggingface.co/Quran-Lab/zipformer_p-arabic-v3 (`db89c0fc8e44c61b71caa920d44347ee233a5bd8`, last modified 2026-11-24) | `other`, `license_name: quran-lab-npl-1.3`: **Quran-Lab No-Profit License 1.3 (NPL-1.3)**, LICENSE file in the repository | **yes, manual approval** | 2,401,690,924 bytes (≈2.40 GB; many export formats) | **EXCLUDED from all Noor-Al-Mushaf experiments (2026-12-18).** Documented research reference only: no access request, download, inference, comparison against it, or use of its outputs (§3.5.4) |
| wav2vec2-base class | — | not reviewed | — | — | candidate; licence not yet reviewed |
| E0 checkpoint C1: `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` (added 2026-12-26) | https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-arabic (`ae71c69fe9d7915f59ead525811e2e2b27e925b7`, refs/pr/1, `model.safetensors` only, 1,262,016,532 B, SHA-256 `cd27beae…be8a`) | `apache-2.0` card metadata tag only; no licence file; **no explicit weight licence**; the XLSR-53 base's BABEL pretraining terms are undetermined (E0 review §13) | no | ≈1.26 GB weight file | **Approved for non-commercial research inference only (`D-044`, G1 and G2).** Not for fine-tuning, redistribution or commercial use. Pickle weights refused. Download (G9) and runtime (G8) not approved. Matches `ml/acoustic/model_loader.py` |

#### 3.5.2 XLS-R-300M (`facebook/wav2vec2-xls-r-300m`)

**Facts from the card:**
- multilingual wav2vec 2.0 encoder, 300M parameters, 128 languages;
- pretrained on 436k hours (VoxPopuli, MLS, CommonVoice, BABEL, VoxLingua107);
- expects 16 kHz input;
- "should be fine-tuned on a downstream task, like Automatic Speech Recognition".

**Licence evidence:**
- The Hugging Face repository shows the metadata tag `apache-2.0`. It contains **no LICENSE or NOTICE file**.
- The original release is fairseq (`facebookresearch/fairseq`). That repository's LICENSE is **MIT** ("Copyright (c) Facebook, Inc. and its affiliates.").
- fairseq's XLS-R README states no separate licence for the checkpoints.
- **Governing licence of the pretrained weights: UNRESOLVED.**
  - The Hugging Face metadata tag (Apache 2.0) is not backed by a licence file.
  - The original fairseq repository carries a different licence (MIT).
  - Apache 2.0 is **not** treated as conclusively governing the weights.
  - The readings below show what each candidate licence would say. They are not a conclusion.

| Use | If Apache 2.0 (HF metadata tag) governed | If MIT (upstream fairseq repository) governed | Status |
|---|---|---|---|
| Academic research and inference | permitted (§2 grant) | permitted | **UNRESOLVED** (governing licence unconfirmed); not legally reviewed |
| Fine-tuning or adaptation | permitted (derivative works, §2) | permitted | **UNRESOLVED**; in any case **the data used for fine-tuning needs its own rights** (§0) |
| Redistribution of original weights | permitted, with the §4 conditions | permitted, with the copyright and permission notice | **UNRESOLVED**; conditions differ between the two licences |
| Redistribution of modified weights | permitted, with the §4 conditions; modifications may carry added terms | permitted, with the notice | **UNRESOLVED**; also limited by the fine-tuning data's rights |
| Use of model outputs to train another model | no restriction on outputs | no restriction on outputs | **UNRESOLVED** (not addressed by either text) |
| Commercial deployment | not restricted | not restricted | **UNRESOLVED**; also **outside FYP scope (D-029)** and dependent on training-data rights |

**Notice and attribution: depends on the unresolved governing licence.** Under MIT, the copyright notice and the permission notice must be included in all copies or substantial portions. Under Apache 2.0 (§4), the following are required if the weights or a modified version are redistributed:
- give recipients a copy of the Apache 2.0 licence;
- mark modified files with prominent notices of the change;
- keep all copyright, patent, trademark and attribution notices;
- pass on the contents of any NOTICE file. There is none in this repository.

Citing the XLS-R paper (arXiv:2111.09296) is academic practice, not a licence condition.

**Unresolved:**
- (a) **Which licence governs the pretrained weights: UNRESOLVED.**
  - The Hugging Face repository has only an `apache-2.0` metadata tag and no licence file.
  - The original fairseq repository is MIT, and the upstream XLS-R README states no checkpoint licence.
  - The conditions differ: Apache 2.0 has a patent grant and change notices; MIT has a copyright-notice condition.
  - Resolution needs an authoritative statement from the publisher (Meta / fairseq) or a qualified legal review. It must be resolved before download.
- (b) **Pretraining-data terms.** These are not reviewed. For example, BABEL is distributed under its own licence. It is not established whether any of them bears on use of the weights.

#### 3.5.3 Wav2Vec2-BERT 2.0 (`facebook/w2v-bert-2.0`)

**Facts from the card:**
- Conformer-based W2v-BERT 2.0 encoder, 600M parameters;
- pretrained on 4.5M hours of unlabelled audio;
- **language count: discrepancy, UNRESOLVED:**
  - the Hugging Face card metadata (`language:` list, also exposed as tags by the API) lists **96** language codes;
  - the card text says the model covers "**more than 143 languages**";
  - neither figure is treated as correct.
  - (Revision 5 said the 96 figure was not on the card. That was wrong: it is the metadata language list.)
- "requires finetuning to be used for downstream tasks such as Automatic Speech Recognition (ASR)".

**Licence evidence:**
- The Hugging Face repository shows the metadata tag `mit`. It contains **no LICENSE file**.
- The original release, `facebookresearch/seamless_communication`, states in its README licence section that the "W2v-BERT 2.0 speech encoder" is MIT-licensed, under `MIT_LICENSE` ("Copyright (c) Meta Platforms, Inc. and affiliates.").
- The same repository licenses the SeamlessM4T and SeamlessStreaming **models** under CC-BY-NC 4.0, and Seamless/SeamlessExpressive under a separate Seamless licence. Those terms do **not** apply to the encoder, but they must not be confused with it.

| Use | Reading under the displayed licence (MIT) | Status |
|---|---|---|
| Academic research and inference | permitted | permitted by displayed licence; not legally reviewed |
| Fine-tuning or adaptation | permitted | permitted by displayed licence; **the data used for fine-tuning needs its own rights** (§0) |
| Redistribution of original weights | permitted, with the notice condition | permitted by displayed licence, with conditions |
| Redistribution of modified weights | permitted, with the notice condition | permitted by displayed licence, with conditions; **also limited by the fine-tuning data's rights** |
| Use of model outputs to train another model | MIT places no restriction on outputs | no restriction stated; not separately addressed |
| Commercial deployment | not restricted by MIT | permitted by displayed licence, but **outside FYP scope (D-029)** and dependent on training-data rights |

**Notice and attribution (MIT):** the copyright notice ("Copyright (c) Meta Platforms, Inc. and affiliates.", from upstream `MIT_LICENSE`) and the MIT permission notice must be included in all copies or substantial portions.

**Unresolved:**
- (a) The Hugging Face repository has no licence file. The copyright line above comes from the upstream repository and is assumed to apply to these weights.
- (b) The pretraining data's composition and terms are not stated on the card and were not reviewed.
- (c) The language-count discrepancy: 96 language codes in the Hugging Face metadata vs "more than 143 languages" in the card text. Not resolved; whether Arabic is in the pretraining data is the relevant point, and the metadata list was not used to decide it.

#### 3.5.4 Quran-Lab Zipformer (`Quran-Lab/zipformer_p-arabic-v3`)

**Project decision (2026-12-18): EXCLUDED from all Noor-Al-Mushaf experiments.**
- The project does **not** request access, download it, run inference, compare against it, or use its outputs.
- It is kept only as a **documented research reference**: its published results and design may be cited from the card and papers.
- **Reason:** NPL-1.3 §15 may impose licensing obligations on our own model if we evaluate or compare against the Zipformer. The project does not accept that restriction.
- The licence analysis below is kept as the record that supports this decision.

**Facts from the card:**
- 65.5M-parameter streaming phoneme recogniser for Qur'an recitation (Hafs 'an 'Asim);
- Zipformer2 with a CTC head, 251-symbol Qur'anic phonetic alphabet, no language model;
- latest version v3.1 (a madd fine-tune).

**Licence evidence:**
- The licence is the LICENSE file in the repository, "Quran-Lab No-Profit License Version 1.3 (NPL-1.3)", Copyright (c) 2026 Muno459 / Quran-Lab.
- The project's planning templates cite NPL-1.2. The repository now carries NPL-1.3, and NPL-1.3 says every new release is offered only under the latest version (§7).

**Gated access (manual approval).** Requesting access requires:
- Name, Affiliation/project, Intended use;
- a checkbox agreeing to the NPL;
- agreement to three conditions:
  1. never charge for the model, for access to it, or for any feature it powers;
  2. not present its output as an authoritative religious ruling on anyone's recitation;
  3. not use the model or its outputs to train, fine-tune or distil any other model without Quran-Lab's written permission.

Under NPL-1.3 §1, **approval of an access request is not permission**. Only a written statement from Quran-Lab that names the licensee and what it permits counts.

| Use | Reading under NPL-1.3 | Status |
|---|---|---|
| Academic research and inference | **Allowed:** Local Use (§4, §19(b)), i.e. running on one's own personal device, not on a server, not in bulk or batches; measuring how well the Work itself performs, where no other model is compared (§19(d)); batch processing is allowed only for that purpose (§17(b)). **Needs written approval:** running it on a server for other people (a "Hosted Service", §5). Our planned FastAPI server inference would count as one. **Outputs** may be used only for the feature, for measuring the Work, or for a §15 evaluation (§16), and may not be collected in bulk or turned into datasets | **restricted**; gated access with manual approval |
| Fine-tuning or adaptation | Training of any kind (train, fine-tune, distil, align, adapt) is **prohibited without prior written permission** (§2, §14). Modifying, porting, converting, quantising or re-exporting the Work **without training** is permitted (§19(c)) | **not permitted** without written permission |
| Redistribution of original weights | Copying is granted (§2). Distribution must be under NPL-1.3 with the LICENSE file kept (§6, §7), and never for a charge (§3) | permitted by the licence text, with conditions. **Unresolved:** whether redistributing files obtained through the gate matches Quran-Lab's access terms |
| Redistribution of modified weights | Modifications **without training** may be distributed under NPL-1.3 only, share-alike, no other licence (§7, §19(c)). Trained models need written permission, and must then be available to everyone free of charge under NPL (§14, §15) | restricted (share-alike, no charge) |
| Use of model outputs to train another model | **Prohibited** without written permission (§14, §16, §17(a), §17(g); gate condition 3) | **not permitted** |
| Commercial deployment | **Prohibited.** No charge for the Work or any feature it powers (§3), and "there is no license to Charge for this Work, and none will be granted" (§9) | **not permitted, ever** (also outside FYP scope, D-029) |

**Further NPL-1.3 terms that affect this project:**
- **Evaluation makes our model a Derivative (§15).**
  - Any model *we* develop that is evaluated, benchmarked, ranked or compared using the Zipformer or its outputs (as a reference, judge, baseline or source of scores) becomes a Derivative.
  - It must then be made available to everyone, free of charge, under NPL-1.3. This must happen no later than the first sharing of results, and in any case within 30 days.
  - If that cannot be done, the comparison is not allowed.
  - **Consequence:** the project does not accept this, and the Zipformer is excluded from all experiments (decision above). It is not used in E0–E4 (§3.4).
- **Revocable licence (§10).** The licence can be revoked at any time. Within 14 days of revocation, the Work, its Outputs and every dataset and model made from them must be deleted.
- **Unilateral changes (§7).** The licence can change at any time; continued use means acceptance.
- **Indemnity (§20).**
- **No attribution required (§6),** but the LICENSE file must be kept with distributed copies.
- **Card vs licence.** The model card's short summary ("free to use, study, adapt and redistribute") is broader than the licence text, which restricts training, adaptation by training, outputs, evaluation and server use. The **LICENSE text governs**, and the card itself links to it.

**Unresolved:**
- ~~(a) whether any FYP use is wanted~~: **closed** by the 2026-12-18 exclusion. No use.
- (b) Written permission from Quran-Lab: not being sought.
- (c) The redistribution of gated files, and (d) the upstream components (NPL-1.3 §8 says they are identified in the README; none were found by searching the card). Both are moot while the model is excluded, and recorded for reference only.

#### 3.5.5 Still to be registered (§8, item 3)

- E0's off-the-shelf Arabic CTC checkpoint;
- wav2vec2-base class;
- any Whisper checkpoint;
- the dependency licences (§8, item 4).

Each needs the same six-use table before download.

---

## 4. Preprocessing and alignment pipeline

### 4.1 Audio preprocessing

The training and inference paths are kept identical wherever possible.

1. **Input validation**, at inference:
   - decodable audio;
   - duration > minimum (a value to tune);
   - not all-silence;
   - clipping fraction recorded.

   Invalid input returns a validation error, never a position (SRS inference flow: capture → validation → preprocessing → …).
2. **Format:**
   - resample to 16 kHz with a high-quality resampler;
   - downmix to mono;
   - float32 in [-1, 1].

   Muaalem audio is already 16 kHz mono PCM_16 (verified), so this step is a no-op for training data but required for user audio, e.g. 44.1/48 kHz stereo phone audio.
3. **Feature front end** comes from the chosen encoder's own feature extractor:
   - wav2vec2/XLS-R: raw waveform, zero-mean unit-variance;
   - Wav2Vec2-BERT: 80-dim log-mel fbank.

   The template reports that the wrong front end can silently double error rates. The front-end configuration is therefore pinned and unit-tested.
4. **No denoising or VAD in the baseline:**
   - P1 found SileroVAD and PyAnnote performed poorly on Quran recitation;
   - pause detection uses the CTC blank ratio inside the tracker (§4.3);
   - a dedicated waqf segmenter is a later option (licence to document first).
5. **Training-only steps:**
   - **duration cap:** P1 used ≤30 s. The manifest's mean clip length is about 11 s (635.64 h / 208,573 train clips). The distribution's tail must be checked from manifest metadata, with no audio needed.
   - **augmentation:** gain, additive noise, small time-stretch, following P1. Any noise corpus needs its licence documented first. Until then, use only signal-processing augmentation with no external data. SpecAugment is an ablation: P1 reports it degraded results.
6. **Data path:**
   - the audio was deleted after the verification pass (process-then-delete);
   - training would need the shards again, about 97 GB, or a streamed or subset approach;
   - C: currently has ~4.2 GB free. This is a hard prerequisite (§8).

### 4.2 Text and reference preprocessing

1. Build the reference **only from Tanzil Uthmani v1.1** through the Phase 1 passage and word APIs. Dataset text is never used as a reference.
2. For a training clip, the target is the Tanzil text of the manifest `word_ids`, joined with the word separator.
3. Basmala (D-022):
   - Basmala clips are non-Quran and are not in the manifest;
   - passage words S:1:1–S:1:4 (Surahs other than 1 and 9; 148 of 2,456 Juz 30 passage words) have **no** audio and are **excluded from scoring**;
   - at inference, the reference may include an optional Basmala prefix the tracker can skip.
4. 109:1 is unavailable for MVP evaluation (D-023). Its words are excluded from scoring and reported as "unscored".
5. Tokeniser:
   - deterministic, versioned, with unit tests on the canonical text, including round-trip of word boundaries;
   - no dependence on the dataset's `phonemes` or `sifat` fields for E1.

### 4.3 Alignment and tracking pipeline (inference)

```
passage P (Phase 1)  ──► reference tokens  t_1..t_M  with word index per token
audio chunks (hop h) ──► ring buffer (window W, left context) ──► encoder ──► log-posteriors (T×V)
                                                                      │
                     search window: words [k_last − b , k_last + f]   ▼
                     constrained Viterbi (free start/end) over candidate spans
                                                                      │
                     best path → end word k*, path score s1;  second-best distinct end → s2
                                                                      ▼
                     decision: confirm / uncertain / paused / off_passage
                                                                      ▼
                     emit (position, word_id, status, confidence) ──► API → UI (keep last valid on uncertain)
```

1. **Search window.**
   - Words from `k_last − b` (back-off for restarts) to `k_last + f` (look-ahead).
   - Ayah starts inside `[0, k_last]` are always allowed as restart points.
   - Short windows protect against repeated text (§1.4); larger jumps need a stricter threshold.
   - `b`, `f`, the hop `h` and the window `W` are tuned on validation only.
2. **Constrained alignment.**
   - A CTC Viterbi pass that may begin and end at any token inside the window: a segmental, local form of forced alignment.
   - The result is the best end token, hence the end word, plus per-word aligned frame spans.
3. **Confidence features** (combined into a calibrated score fitted on validation data):
   - length-normalised path log-likelihood;
   - margin to the best path ending at a *different* word (and at the repeated-text copy if there is one);
   - ratio of the constrained path score to the unconstrained best path (a "goodness-of-match" signal);
   - blank-frame ratio in the newest audio;
   - jump size from `k_last`.
4. **Decision rule:**
   - `paused`: blank ratio above threshold. Hold the position and do not decay confidence (template).
   - `tracking`: confirm `k*` if the calibrated confidence ≥ τ and the margin ≥ μ.
   - `off_passage`: the best constrained score is far below the unconstrained score for a sustained period.
   - `UNCERTAIN` otherwise, keeping the last valid highlight (D-006).
5. **Offline variant** (clip localisation, §5.2): one alignment of the whole clip against the whole Surah passage, with free start/end. Report the best span, the second-best span and both scores.

The tracker is a pure function of posterior frames and the reference. It is unit-testable with synthetic posteriors before any model exists. This is listed as a prerequisite in §8.

**Integration with Implementation Phase 1 (`D-031`).** Implementation Phase 1 builds the `PassageAligner`/`WordTracker` contracts and a text-token aligner behind a model-independent `RecognitionResult` (`docs/PHASE1_APPLICATION_PLAN.md` §3). That result already allows optional frame-level probabilities (`frame_posteriors`). The posterior aligner described here must plug into that same interface, so the trained model needs no frontend or API change.

### 4.4 From CTC output to canonical word IDs

**Step 1: model output (the Arabic character sequence).**
- For every ~20 ms frame, the CTC head gives log-probabilities over the unit set. The set contains:
  - `blank`;
  - the word separator `|`;
  - the Arabic letter units of the versioned letter inventory;
  - in the diacritics variant only, diacritic units.
- A free (greedy) decoding of these frames gives an Arabic character sequence. That sequence is used **only** to evaluate transcript quality (§5.4). It is **never** used directly to decide position, because a decoding that ignores the reference throws away the evidence the aligner needs.

**Step 2: reference token sequence with an exact word map.**
- Each word `w_i` of the selected passage `P` is converted to letter tokens by the same versioned tokeniser used in training. Words come from the Phase 1 passage, so each carries its passage index `i` and global ID `g_i`.
- The tokens are joined with `|`, giving `R = r_1 … r_M`, plus a lookup `word_of[j] = i` for every letter token.
- Word boundaries come from the canonical word list, never from the audio or the transcript. The token-to-word mapping is therefore exact by construction.
- Basmala prefix words and unscored words (109:1) remain in `R`, so alignment stays faithful to the text, but they are flagged as unscored.

**Step 3: constrained alignment graph over the search window.**

Over the tokens of words `k_last − b … k_last + f`, build the standard CTC structure: optional blanks between tokens, and a blank required between two identical consecutive tokens. Then add:

| Arc / state | Purpose | Cost |
|---|---|---|
| free entry at the first token of any word in the window (Ayah starts always included) | the reader may start or resume anywhere nearby | entry penalty growing with distance from `k_last` |
| free exit after any token | the buffer may end mid-word | none |
| **skip arc**: end of word `i` → start of word `i+1+s`, `1 ≤ s ≤ S_max` | skipped words | penalty × `s` |
| **back arc**: end of word `i` → start of word `j`, with `i − b ≤ j ≤ i` or `j` an Ayah start in the window | repeated words or restarts | restart penalty |
| **filler state**: an unconstrained any-unit loop entered and left at word boundaries | speech not in the passage: isti'adha, an unselected Basmala, coughs, talking | per-frame penalty |

- A Viterbi search over the buffered log-posteriors gives the best path.
- The **runner-up** is the best path whose end word differs from the winner's. For identical Ayahs (§1.4) it is the best path through the other copy, which is always kept as a candidate (the window is widened to include it).
- The scores of both are kept.

**Step 4: map the aligned path to word positions.**
- Every frame on the path is labelled with a reference token index `j`, `blank` or `filler`. Through `word_of[j]`, each frame maps to a word.
- Word `i`'s aligned span runs from its first to its last token frame. This is the word-timing *estimate* (accuracy unverified, §5.6).
- Word `i` is **covered** when the path has passed through all its letter tokens.
- Word `i` is **confirmed** only when it is covered **and** the path has reached the next word's first token, a separator followed by a pause, or the end of the passage followed by a pause.

  CTC emits a token only after hearing it, so the end of a word can be known only once later evidence arrives. This waiting time is the **decision delay** (§5.5).
- **Per-word match score:** the mean log-posterior of the word's aligned frames under the reference path, minus the mean log-posterior of the unconstrained best units over the same frames.
- **Output position:** `k` = the latest confirmed word. **Output ID:** `word_id = g_k`, taken from the Phase 1 passage and never recomputed.

**Step 5: event handling.**

| Event | How it shows in the path | Output |
|---|---|---|
| Normal reading | consecutive words, good scores | `tracking`; position advances |
| **Repeated words / restart** (normal after waqf) | back arc to a unique target within `b`, or to an Ayah start, with a margin ≥ μ | `tracking`; position **moves back** to the word being recited; event `restart` logged; the furthest confirmed position is also kept in the log |
| Ambiguous restart target (e.g. identical text behind) | two back targets with similar scores | `UNCERTAIN` (§1.4, U5) |
| **Skipped words** | skip arc with `s ≤ S_max` and a margin above a stricter skip threshold | `tracking`; position jumps; skipped word IDs logged as *not detected*. This is not judged a mistake (D-007): a quiet but recited word looks the same |
| Skip beyond `S_max` or with a weak margin | no confident in-window path | `UNCERTAIN`; after a sustained uncertain period, a wider *recovery* window is searched with a higher threshold |
| **Substitution or mispronounced word** (different audio where `w_i` is expected) | the path is forced through `w_i`, the filler or a skip, but `w_i`'s match score is below `θ_word` | `w_i` is **not confirmed**. If at least `n_resync` following words then match confidently, the position advances past `w_i` and `w_i` is logged *low match*; otherwise `UNCERTAIN`. A word not in the passage is never output |
| Inserted speech | filler state | position held; if the filler lasts longer than `T_off`, `off_passage` |
| Pause or silence | blank-dominated frames | `paused`; position held; confidence not decayed |
| **Uncertain match** | confidence < τ, margin < μ, or an identical-Ayah rule (§1.4) | `UNCERTAIN`; last valid highlight kept (D-006) |

All the parameters above are tuned **only on validation** (§5.1). Good values are UNKNOWN:
- the window limits `b` and `f`, and `S_max`;
- the entry, skip, restart and filler penalties;
- `θ_word`, `n_resync`, `T_off`, τ and μ.

**What can be tested with existing data.** Muaalem contains expert recitation, so real learner skips and substitutions are absent. They can be tested only partly, by **stream construction from manifest rows of the same split** (T2 variants, §5.3):
- dropping a clip simulates a skip;
- inserting a clip from another Ayah simulates a wrong-Ayah substitution;
- repeating a previous clip simulates a restart.

Word-level substitutions and mispronunciations **cannot** be simulated from this data. Testing them needs the future user-condition data (§5.8).

---

## 5. Evaluation protocol and metrics

### 5.1 Data usage (approved split, unchanged)

The manifest `mualem_split_v1.jsonl` (SHA-256 `1578140a…`) is used **as is**. Every run records its SHA-256 and the dataset revision `8e3fe50e…`.

| Split | Reciters | Clips | Hours | Use |
|---|---|---|---|---|
| Train | 0, 2, 3, 6, 7, 9, 11, 13, 19, 22, 25, 26, 28, 29, 30 | 208,573 | 635.64 | fine-tuning only |
| Validation | 4, 12, 27 | 31,730 | 90.03 | early stopping, all hyper-parameters, `b/f/h/W`, thresholds τ/μ, calibration |
| Test | 1, 5, 8, 24 | 42,145 | 115.10 | final report only |

Rules:
- **Reciter-disjoint** (D-021): no test or validation reciter's audio is used for training, tuning or calibration.
- **Test access:** the test split is evaluated **once per frozen configuration**. Each test run is logged with its configuration hash. No threshold or model choice may be made after looking at test results.
- **Fixed validation** (D-024): no k-fold.
- Excluded data (non-Quran clips, quarantined clips) stays excluded. If off-passage negatives are later wanted from the 3,454 non-Quran clips, that needs a separate approved decision, because they are outside the manifest.

### 5.2 Passage selection

- **MVP passages:** Al-Fatiha, plus each Surah of Juz 30 (78–114) as its own passage. Every validation and test reciter covers Al-Fatiha and 563/564 Juz 30 Ayahs. The missing Ayah is 109:1 (D-023).
- **Secondary:** the whole Juz 30 as one long passage, to stress the search window and repeated text.
- **Off-passage negatives:** clips from the **same split's reciters** fed with a *different* passage selected. Example: a validation clip from Surah 112 against passage 113. Built from manifest rows only.
- **Full-Quran (non-MVP) clips:** used as an extra in-distribution check of offline localisation, with the Surah as passage. Reported separately from the MVP numbers.

### 5.3 Evaluation tasks

| Task | Input construction | What is scored |
|---|---|---|
| **T1 offline clip localisation** | each clip alone + its Surah as `P` | predicted start/end word vs manifest `start_word_id`/`end_word_id`; abstention. Clips entirely inside an identical-Ayah copy must give `UNCERTAIN` with both candidates (§1.4, U4) |
| **T2 simulated continuous recitation** | a reciter's clips of one Surah concatenated in `segment_index` order, with short inserted silences, fed at real-time pace | position at each clip boundary (the only times where truth is known); restarts where clips overlap; identical-Ayah resolution with context |
| T2-skip / T2-sub / T2-restart | T2 stream with one clip dropped / replaced by a clip of a different Ayah (same reciter) / a previous clip repeated; built from manifest rows of the same split only | skip, wrong-Ayah substitution and restart handling (§4.4, step 5) at the clip level |
| **T3 off-passage rejection** | clips with the wrong passage selected (§5.2) | must output `UNCERTAIN`/`off_passage`, never `tracking` |
| **T4 latency / throughput** | T2 streams at real-time pace through the backend inference path, on each hardware target | all latency components of §5.5 |
| **T5 word-level timing** *(future)* | annotated subset (§5.6) | per-word boundary error and highlight latency |

**T2 caveat.** Concatenation removes real between-clip context: breath, room tone, natural pause lengths. T2 therefore approximates continuous recitation and does not replace testing with real full-length recordings. Whether `source_time_s` can be used to reconstruct true gaps must first be confirmed from the schema documentation; no audio is needed for that.

### 5.4 Transcript quality vs position-tracking quality (evaluated separately)

These are **two different questions**, and they get separate metrics, tables and conclusions:
- transcript quality: *does the model hear the right characters?*
- tracking quality: *does the system report the right word, at the right time, and abstain when it should?*

**A good transcript score is never presented as evidence of correct word positioning.**

#### 5.4.1 Transcript quality (diagnostic)

| Metric | Definition | Use |
|---|---|---|
| CER (letters only) | edit distance between the **free greedy** decoding and the Tanzil letter sequence of the clip's `word_ids`, divided by the reference length | model training health; comparing encoders and units |
| CER (letters + diacritics) | as above, diacritics variant only | unit ablation |
| WER | word-level edit distance after the same normalisation | comparability with ASR literature (e.g. the 5.75% reported for the Tarteel Whisper model in P1) |
| PER | as CER, for the phoneme variant E2 | E2 only |

All are reported per reciter and per Surah on validation, and once on test.

#### 5.4.2 Position-tracking quality (primary)

These are computed **only from the tracker's outputs** (position, status, confidence), against the manifest ranges.

| Metric | Definition | Target / note |
|---|---|---|
| **Segment alignment accuracy** (NFR-07) | share of evaluated non-ambiguous clips whose predicted word range equals the manifest range; an `UNCERTAIN` output counts as **not aligned** | SRS: ≥ 85% on held-out test against manually verified reference positions. Manifest ranges are dataset-derived and adapter-verified, not manual; a manual spot-check of a test sample is a prerequisite for claiming NFR-07 |
| Identical-Ayah handling (§1.4, D-027) | premature confirmations (must be 0); wrong-copy confirmations; T1 share returning `UNCERTAIN` with both candidates; T2 resolution rate, resolution delay and unresolved-at-end rate | reported separately, not pooled into NFR-07 |
| End-word accuracy | predicted end word = true end word | primary tracking proxy |
| End-word error distribution | signed and absolute error in words; % within ±0, ±1, ±2 | near-misses vs gross errors |
| Range IoU | word-level intersection-over-union of the predicted vs true range | partial credit |
| Coverage / abstention rate | share of decisions that are not `UNCERTAIN` | always reported with accuracy |
| **False-confirmation rate** | share of `tracking` decisions that are wrong, including any confirmation of a repeated Ayah before §1.4 evidence; in T3, share of negatives confirmed | **safety metric**. The operating point is chosen on validation to keep this low first, then maximise coverage |
| Selective accuracy, risk-coverage curve, AUROC of confidence | accuracy among confirmed decisions; quality of the confidence ranking | needs no extra labels |
| Calibration (ECE, reliability diagram) | confidence vs observed accuracy | fitted on validation, reported on test |
| Clip-boundary position accuracy (T2) | position at each simulated clip end = that clip's end word | online analogue of end-word accuracy |
| Skip / substitution / restart handling (T2 variants) | correct position after the event; no false forward jump | clip-level only (§4.4) |

#### 5.4.3 Why the two can disagree, and the reporting rule

**Low character error, wrong position:**
- identical or near-identical text (§1.4);
- errors concentrated in the last word of a buffer;
- miscalibrated confidence that confirms too early.

A clip-level CER of a few percent says nothing about whether the end word was placed correctly.

**High character error, right position:** the constrained aligner only needs the reference to be the *best-scoring* path in the window. It can track correctly through a noisy transcript.

**Reporting rule:**
- Model selection and threshold tuning use the position metrics on validation:
  - primary: segment alignment accuracy and false-confirmation rate at the chosen coverage;
  - secondary: the latency of §5.5.
- CER/WER/PER appear in a separate table labelled *diagnostic*.
- Any per-reciter correlation between CER and tracking accuracy is labelled exploratory.

### 5.5 Latency: components, measurement and the 2.5 s acceptance criterion

**Acceptance criterion (D-026, adopted 2026-12-17):** end-to-end **chunk** latency, p95 **≤ 2.5 s**. It includes:
- audio buffering;
- model inference;
- alignment and decision;
- the interface update.

Clip-end user-perceived delay is reported **separately**, with **no acceptance threshold** until one is formally established. Results must not say it "passes".

**Timestamps.** Each chunk gets monotonic-clock stamps.
- `t_c0`: the playback time of the **first new audio sample** of the chunk, i.e. when buffering of that chunk begins. In simulation, this is the real-time pacing clock.
- `t_c1`: the playback time of the chunk's last sample.
- `t_r`: the server **receives** the chunk.
- `t_m`: model inference finishes (includes queueing and feature extraction).
- `t_al`: alignment and the decision finish.
- `t_s`: the response is sent.
- `t_ui`: the interface is updated.

| Component | Definition | Depends on | Needs word timestamps? |
|---|---|---|---|
| **Audio buffering time** | `t_r − t_c0`: accumulating the chunk (≈ hop `h`) + transport, plus any wait for right-context audio before the chunk's frames are processed | chunk size, hop, right context, network | no |
| **Model inference time** | `t_m − t_r` | encoder size, hardware, precision, queue length | no |
| **Alignment time** | `t_al − t_m` | search-window size, graph size | no |
| **Interface update time** | `t_ui − t_al` (transport, client handling, render) | network, frontend | no |
| **End-to-end chunk latency** (acceptance metric) | `t_ui − t_c0` = buffering + inference + alignment + interface update | all of the above | no |
| Decision delay (reported, not in the acceptance metric) | time from the end of a word's audio until the first chunk whose processing confirms it: waiting for next-word evidence, margins, and identical-Ayah evidence (§1.4, §4.4 step 4) | algorithm and thresholds; not hardware | yes, for per-word values; clip-level proxy below |
| Complete-clip latency (offline, T1) | time from a whole clip being available to its result; reported with clip duration and real-time factor (RTF) | hardware, clip length | no |
| **Clip-end user-perceived delay** (live, T2; reported separately, no threshold) | time from the end of a clip's audio in the stream to the first correct confirmation of its end word: buffering + inference + alignment + interface + decision delay | everything above | no (computable now) |
| Per-word highlight latency | `t_ui − true word end`, for every word | everything | **yes** (§5.6) |

Notes on the definitions:
- Measuring from `t_c0` instead of from receipt (`t_r`) makes the criterion **stricter** than the SRS wording ("from receipt of a processable audio segment"). The receipt-based figure `t_ui − t_r` is also reported, for SRS traceability.
- Decision delay is excluded from the chunk metric because it is a property of how much evidence the tracker waits for, not of processing speed. It appears in the clip-end delay.

**How the criterion is evaluated for live tracking:**
1. **Real-time playback, deployment path.**
   - T2 streams from validation (for tuning) and then test reciters (final check) are played at 1× wall-clock pace.
   - The chunk size and hop are fixed as in deployment, through the actual backend inference and alignment code **and** the interface, not an offline batch script.
   - Run separately for each hardware configuration: GPU fp16; CPU (best measured runtime); CPU at reduced thread count.
2. **Sample size.**
   - At least 100 segments, as the SRS requires.
   - In practice, every chunk of the streams.
   - Warm-up chunks are excluded from the main figures and reported separately.
3. **Acceptance.**
   - p95 of `t_ui − t_c0` **≤ 2.5 s** on the hardware configuration under test.
   - Also report p50, p99 and the maximum, plus a per-component breakdown.
   - Until frontend timing exists, a backend-only figure (`t_s − t_c0`) may be reported, labelled **partial**. The criterion is **not** claimed as met from a partial figure.
4. **No growing backlog** (required).
   - Sustained RTF below 1.
   - No upward trend in chunk latency over a long stream (e.g. a full Surah or a 10-minute concatenation). The trend is tested as a regression slope over the stream, and queue length is logged.
   - A run with a growing backlog fails, whatever its p95.
5. **Clip-end delay.** Report p50, p95 and the maximum of the clip-end user-perceived delay per reciter, with **no pass/fail statement**, until a threshold is formally set (§7.2).
6. **Later.** Per-word highlight latency, once word timestamps exist (§5.6).

**Working budget for the chunk metric** (targets to be checked by measurement, not results):

| Component | Budget |
|---|---|
| buffering: hop `h` + transport | ~0.5 s |
| right-context wait | ≤ 0.5 s |
| inference | ≤ 0.3 s |
| alignment | ≤ 0.05 s |
| interface update | ≤ 0.2 s |
| **total** | **≈ 1.55 s ≤ 2.5 s** |

### 5.6 Metrics that need word-level ground-truth timestamps (cannot be computed now)

| Metric | Definition |
|---|---|
| Word boundary error | absolute difference between predicted and true word start/end times (ms), median and p90 |
| Per-word highlight latency | time from the true end of word `i` to the first confirmation of `i` |
| Time-fraction correct | share of speech time during which the highlighted word is the one being recited (template's "word accuracy") |
| Early-highlight rate | confirmations made before the word was actually spoken |
| Within-clip position accuracy | correctness of position at arbitrary times, not just clip ends |

Requirements:
- These need a **manually annotated subset**: word start/end times by a qualified annotator (hafiz), with guidelines, an annotation tool and inter-annotator checks.
- Forced-alignment output (approach F or the model itself) may *pre-fill* annotations but is **not ground truth**. It must be labelled "silver" and never reported as accuracy.
- The subset should come from **test or validation reciters only**, with a fixed list of passages.
- Its rights are the same as the source audio's (NOT APPROVED, §0). A user-condition set (§5.8) would need its own consent and rights.

### 5.7 Error analysis

Every report includes the following.
- **Per reciter:** each validation and test reciter separately. There are only 4 test reciters, so a pooled number alone is not acceptable. Also report the worst-reciter value.
- **Per passage:** each Surah in MVP, plus Al-Fatiha separately.
- **Categories:**

  | Category | What it covers |
  |---|---|
  | identical-Ayah | §1.4 pairs |
  | near-repeat | e.g. 94:5/94:6; the shared opening of 83:8/83:19 |
  | Ayah-boundary | error at the first or last word of an Ayah |
  | restart | overlapping clips; T2-restart |
  | skip / substitution | T2 variants |
  | two-Ayah clips | clips spanning two Ayahs |
  | short-clip | below a duration threshold |
  | long-clip | above a duration threshold |
  | off-passage | T3 |

- **Recitation style and pace:** where Mushaf metadata provides them. For example, reciter 25 (hadr) is in train only, so pace effects can be studied on validation and test only if those reciters differ in pace. Measuring that is an open check.
- **Uncertainty:** bootstrap 95% confidence intervals, resampling **clips within reciter** and also **reciters** (with only 4 test reciters this CI will be wide, and that must be stated).
- **Confusions:** a confusion listing of predicted vs true word for the top error words.

### 5.8 Limits of the four-reciter test set, and a future user-condition evaluation plan

#### 5.8.1 What the approved test set can and cannot show

The test split has **4 reciters** (1, 5, 8, 24), 42,145 clips and 115.10 h (D-021).

**Few independent speakers.**
- The clip count is large, but there are only four independent speakers.
- Clip-level confidence intervals overstate how far results generalise across speakers. Each reciter is 25% of the speaker evidence.
- Reciter-level confidence intervals will be wide and must be shown.

**One population.** Like the rest of the dataset, the test reciters are **adult male expert reciters**. P1 describes the dataset as male experts, recorded from public recitation sources (IslamWay, MP3Quran, Zekr). The recordings therefore lack:
- recitation mistakes and learner-style hesitations;
- female and child voices;
- phone microphones;
- untreated rooms and background noise.

**Shared sources.** The audio comes from the same sources as the training reciters, so recording-chain similarity may make the results optimistic.

**Labels.** Reference positions are dataset ranges verified against Tanzil by the adapter. They are not manually verified (§5.4.2).

**Consequence:** results are reported as **"Muaalem expert test, 4 reciters"**. They are not presented as product accuracy. P1 shows how large the gap can be: 0.21% average PER on the expert test vs 5.8% on qdat_bench learners. That is P1's result, not ours.

#### 5.8.2 Future user-condition evaluation plan (NOT STARTED; no data exists)

This plan is a proposal only. No recordings, participants, sizes or results exist. Nothing here has been approved.

**Purpose.** Estimate tracking accuracy, false-confirmation rate and latency for the intended users, separately for each group.

**Groups:**
- adult **learners** at several proficiency levels;
- **women**;
- **children**, in age bands;
- adult male learners as a reference group.

Each group is crossed with **recording conditions**:
- **phone microphones**: several Android and iOS devices;
- typical home rooms;
- background-noise levels;
- recorded with metadata.

**Consent, rights and ethics** (before any recording):
- informed consent covering recording, storage, access, retention and withdrawal;
- **separate optional consents** for evaluation (P-R), training (P-T) and commercial use (P-C) (§0);
- for minors: guardian consent and child assent;
- institutional ethics approval;
- pseudonymous speaker IDs;
- self-reported gender and age band only;
- the rights entry recorded in `docs/DATASETS.md` before the data is used.

**Recording protocol:**
- **Passages:** fixed MVP passages, including Surahs 83, 84 and 109 to exercise identical-Ayah handling.
- **Natural recitation**, plus scripted conditions:
  - long pauses;
  - a restart;
  - one skipped Ayah;
  - a short off-passage utterance.

**Annotation:**
- Word ranges per pause segment for all recordings.
- Word timestamps for a subset.
- A qualified annotator (hafiz), with a second-annotator check on a sample.
- Recitation errors are labelled only as **position events**: skip, substitution, repeat. No Tajweed judgement (D-007).

**Size:** UNKNOWN. It will be set from recruitment feasibility and the confidence-interval width wanted per group. The set must be speaker-disjoint from any data used for training.

**Metrics:** the same as §5.4.2, §5.5 and §5.6, **reported per group and per device**, never only pooled.

**External sets:**
- Public learner sets mentioned in P1 and the templates (e.g. qdat_bench, the Quranic ASR benchmark) are **not in use**.
- They may be considered only after their licensing is documented in `docs/DATASETS.md`.

**Use restriction:** evaluation only, unless participants gave the separate training or commercial consents.

**Readiness claim:** no claim about product accuracy for these groups is made until this evaluation has been carried out and reported.

---

## 6. Hardware considerations

### 6.1 Available hardware

> **Note (2026-12-25, Phase 2 readiness review): the hardware listed below is out of date.** The confirmed development machine is a Dell Latitude 3470 (Intel Core i5-6300U, 2 cores / 4 threads, 15.74 GB RAM, no NVIDIA GPU; 9.0 GB free on C: on 2026-12-25), as recorded in `docs/PROJECT_STATE.md` and `docs/PHASE1_APPLICATION_PLAN.md` §7. The hardware decision `D-032` is still reserved and not approved, so this section is not rewritten yet. Everything in §6 that assumes an RTX 4060 or an i7-14700 is unverified for this project. Readiness: `docs/PHASE2_READINESS_REVIEW.md`.

- **CPU:** Intel Core i7-14700 (20 cores, 28 threads).
- **GPU:** NVIDIA RTX 4060. **VRAM is unconfirmed, 8 or 16 GB (D-010).** The desktop RTX 4060 ships with 8 GB, and 16 GB is a 4060 Ti configuration. Confirm with `nvidia-smi`.
- **RAM:** ~16 GB.
- **Disk:** C: has 4.2 GB free (measured 2026-12-17).

### 6.2 Model size

**Everything in this table is an unverified expectation, not a measured or confirmed requirement.**
- Parameter counts are approximate, from P1/P2 and the templates.
- "Train on 8 GB?" assumes fp16/bf16 mixed precision, gradient checkpointing and accumulation.
- No candidate has been run on this hardware.
- Real requirements come only from the pilot measurement in §6.3, after authorisation.

| Encoder (candidate, not selected) | Reported params | Train on 8 GB? (expectation) | Train on 16 GB? (expectation) | CPU real-time inference? (expectation) |
|---|---|---|---|---|
| wav2vec2-base class | ~95M | expected yes | expected yes | likely; must measure |
| XLS-R-300M class | ~300M | expected yes, small batches, ≤ ~15–20 s clips | expected yes | uncertain; measure, try INT8 / ONNX Runtime |
| Wav2Vec2-BERT 2.0 | ~0.6B | expected tight; partial freezing / 8-bit optimiser | expected likely | expected not real-time on CPU |
| XLS-R-1B | ~1B | expected no | expected marginal | expected no |
| Whisper-base / small / medium / large-v3 | 74M / 244M / 769M / 1.55B | expected base, small | expected up to medium (decoder-only fine-tune as in P2) | base plausible; others not expected real time |

### 6.3 Training throughput (UNKNOWN)

- P1 trained 1 epoch over ~848 h on an H200 in ~7 h. That does not transfer to an RTX 4060.
- Before any full run, measure on a **pilot**: a few hundred train clips, used only after training is authorised. Measure samples/s, peak VRAM and data-loader throughput, then extrapolate epoch time.
- Data loading:
  - must stream from disk;
  - must never buffer the dataset or `sifat` in RAM (the earlier adapter run exhausted memory and page file this way).
  - Use ≤ 4–6 loader workers to stay within 16 GB RAM, and measure.

### 6.4 Inference

**GPU (fp16):**
- the expected per-window compute for base or 300M encoders is small compared with the 2.5 s budget, but this must be measured;
- the first-call warm-up and CUDA context memory (~0.5–1 GB) count against VRAM.

**CPU (i7-14700):**
- measure PyTorch eager vs ONNX Runtime;
- measure fp32 vs dynamic INT8;
- measure thread counts 4/8/16.

Report RTF and p95 chunk latency. CPU-only inference matters because the SRS leaves CPU vs GPU "to be decided by testing" and a commercial deployment may not have a GPU.

**Latency:** the components, the measurement procedure, the working budget and the evaluation of the 2.5 s target are all in §5.5. Hardware choice affects only inference and alignment time. Buffering time and decision delay depend on the chunking and the tracker settings.

**Long passages:**
- alignment cost grows with window size × reference window, not with passage length;
- keep the search window bounded and re-anchor on `k_last`.

---

## 7. Risks and unresolved questions

### 7.1 Risks

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| R1 | Muaalem **NOT APPROVED** at levels P-R, P-T and P-C (§0); its `mit` tag is uploader metadata, not evidence of audio rights | no training on Muaalem until research-training permission and audio rights are verified (D-025, revisited by D-029); the project depends on licensing clarification or an alternative dataset | keep the encoder and tracker swappable; build and test everything that needs no audio first (§8, item 8); continue licensing work (`AUDIO_DATASET_INQUIRY.md`, not sent); investigate alternative datasets with verified research-training rights (D-029), documenting each at every permission level in `DATASETS.md` before any download |
| R2 | Third-party model weights reported under restrictive or unknown licences (e.g. Quran-Lab Zipformer under NPL-1.3: no charge ever, no training on it or its outputs without written permission, evaluation against it makes our model an NPL Derivative, so it is **excluded from all experiments** (§3.5.4); XLS-R-300M weight licence UNRESOLVED (§3.5.2); Muaalem-derived models trained on NOT APPROVED data; Arabic CTC and Whisper derivatives with unknown cards) | cannot use until verified; research-only weights or data cannot be shipped commercially | document each at levels P-R/P-T/P-D/P-C before download; prefer encoders whose own licence and pretraining-data terms are verified |
| R3 | Domain gap: expert male studio audio vs real users | high accuracy on test, poor in product | user-condition evaluation plan (§5.8.2); report the gap honestly |
| R4 | No word-level timestamps | timing metrics unavailable; latency only via clip-completion proxy (§5.5) | annotated subset (§5.6) |
| R5 | Identical / near-identical text (four identical-Ayah pairs; 84:2/84:5 and 109:3/109:5 only 5–7 words apart) | wrong-copy jumps | §1.4 context and `UNCERTAIN` rules; separate reporting; strict jump thresholds |
| R6 | Only 4 test reciters, one population | wide confidence intervals; one atypical reciter dominates; no evidence for learners, women, children or phones | per-reciter reporting; reciter-level bootstrap; results named "Muaalem expert test" (§5.8.1) |
| R7 | Threshold leakage from test | optimistic results | tune only on validation; single logged test run per frozen config |
| R8 | Pseudo-streaming edge effects with full-attention encoders | unstable posteriors at window edges | overlapping windows; only trust frames away from edges; move to approach B later |
| R9 | CTC peaky alignment | imprecise word boundaries | evaluate with T5 when available; consider boundary refinement later |
| R10 | Uthmani orthography ≠ pronunciation (grapheme units) | harder learning; alignment errors at special signs | letters-only vs diacritics ablation; phoneme variant E2 |
| R11 | Storage: audio deleted; ~97 GB needed; 4.2 GB free on C: | training impossible as-is | external/secondary drive, streaming from the Hub, or an approved subset |
| R12 | VRAM unknown (D-010) | encoder choice blocked | confirm before design freeze |
| R13 | Basmala words uncovered (148 Juz 30 words) and 109:1 unavailable | incomplete passage coverage | exclude from scoring; report "unscored" counts; Basmala skip at inference |
| R14 | Learner errors (skips, mispronunciations) look like off-passage or wrong position | false advances | event handling and abstention (§4.4); clip-level T2 variants now; word-level only with user-condition data (§5.8.2) |
| R16 | Good transcript score mistaken for tracking quality | over-claiming | separate metrics and reporting rule (§5.4) |
| R15 | Inconsistency in the project's planning templates: they describe the dataset as "MIT" and name the project "Tilawat Saathi" | confusion about licence status | `DATASETS.md` remains authoritative: NOT APPROVED |

### 7.2 Unresolved questions (user decisions)

1. ~~Training data path~~ **Decided (D-025, 2026-12-17); revisited by D-029 (2026-12-17).**
   - D-025: no research-only or commercial training on Muaalem is authorised. Muaalem stays NOT APPROVED.
   - D-029: the FYP is an academic research prototype. Research-only training on Muaalem may be considered, but only after its research-training permission and underlying audio rights are verified. Until then, there is no training, and Muaalem stays INVESTIGATE — NOT APPROVED.
   - The project waits for licensing clarification and investigates alternative datasets with verified research-training rights. Commercial rights are needed only for any future commercial use.
   - No additional dataset or audio is downloaded or processed in the meantime.
   - Still open: which alternative datasets to investigate, and when to send the drafted inquiry (`AUDIO_DATASET_INQUIRY.md`, not sent).
2. **Units:** letters first (recommended), or phonemes (QPS) first, or both?
3. **Encoder:**
   - Licences checked 2026-12-17 (§3.5). XLS-R-300M is the preferred technical candidate and Wav2Vec2-BERT 2.0 the comparison candidate. None is selected (D-028).
   - Still open: who resolves the **UNRESOLVED** XLS-R weight licence (Apache-2.0 tag vs upstream MIT), and how; the pretraining-data terms; and the Wav2Vec2-BERT language-count discrepancy.
   - The Quran-Lab Zipformer is **excluded** (2026-12-18; §3.5.4).
4. **GPU VRAM:** 8 or 16 GB (D-010)?
5. **Experiment tracking:** MLflow or W&B (D-009)?
6. **Storage:** where will ~100 GB of training audio live, or should training use a subset?
7. **Word-level annotation:** who annotates (qualified hafiz)? How many test-reciter minutes? Which tool?
8. **User-condition (learner / phone) evaluation data:** what source, and with what consent and rights? qdat_bench is mentioned in P1 and the templates, but its licence is undocumented in `DATASETS.md` and it is **not** proposed for use until documented.
9. **Off-passage negatives from non-Quran clips** (outside the manifest): allowed as an additional test, or not?
10. **NFR-07 "manually verified reference positions":** is a manual spot-check of a sample of test clips accepted as the verification?
11. ~~Latency acceptance criterion~~ **Decided (D-026).** The acceptance criterion is end-to-end chunk latency p95 ≤ 2.5 s, including buffering, inference, alignment and the interface update. Still open: a formal threshold for the clip-end user-perceived delay. Until one is set, that delay is reported without pass/fail.
12. ~~Identical-Ayah policy~~ **Decided (D-027).** Strict policy: no confirmation from continuity alone; `UNCERTAIN` until the following Ayah, or independently matched preceding words from the same continuous breath, give sufficient evidence (confidence and the stricter margin; clarified 2026-12-17); no display-then-correct (§1.4). Still open: the value of `μ_rep`, tuned on validation once training is authorised.

---

## 8. Exact prerequisites before training can begin

Training starts only after **all** of items 1–9 are satisfied. Items 10–12 are required before the corresponding claims are made, not before the first training run.

1. **Explicit user authorisation** for a training task. This document does not authorise training.
2. **Training-data rights at level P-T (§0)** documented in `DATASETS.md`, with the decision in `DECISIONS.md`.
   - Muaalem currently does not meet this. Its `mit` tag is not evidence of audio rights.
   - Muaalem stays NOT APPROVED until sufficient rights evidence is obtained.
   - D-025, as revisited by D-029: no training on Muaalem until its research-training permission (P-T) and underlying audio rights are verified.
   - FYP training therefore requires one of:
     - licensing clarification establishing P-R and P-T rights for Muaalem;
     - an alternative dataset with P-R and P-T rights documented in `DATASETS.md`.
   - P-D is also needed if data or weights will be shared.
   - P-C is out of FYP scope. It is needed only for any future commercial use.
3. **Model-weight licence register:** for each candidate encoder or model (E0's Arabic CTC model, the XLS-R / Wav2Vec2-BERT / wav2vec2-base checkpoints, any Whisper checkpoint), document:
   - the licence;
   - the pretraining-data terms;
   - the exact revision;
   - status at P-R / P-T / P-D / P-C.

   - **Recorded (2026-12-17, displayed licences only, no legal review; §3.5):**
     - XLS-R-300M: weight licence **UNRESOLVED**; must be resolved before download;
     - Wav2Vec2-BERT 2.0;
     - Quran-Lab Zipformer: **excluded**, 2026-12-18.
   - **Still pending:** E0's Arabic CTC model, wav2vec2-base, any Whisper checkpoint.

   Do this **before download**, in the same way as `DATASETS.md`.
4. **Dependency licences documented:** phonetiser for E2, alignment and segmentation libraries, ONNX Runtime, audio I/O and augmentation libraries. No new dataset (including noise corpora) without a `DATASETS.md` entry.
5. **D-010 resolved:** VRAM confirmed with `nvidia-smi`. The user selects an encoder from the §3.1 candidates after the licence checks (item 3) and an authorised pilot measurement (§6.3).
6. **D-009 resolved:** experiment-tracking tool chosen. Run metadata to be logged:
   - manifest SHA-256;
   - dataset revision;
   - code commit;
   - config hash;
   - seed.
7. **Storage plan in place:** the training audio location, with enough free space verified before download. The re-download itself is a separately authorised step.
8. **Reference, tokeniser and tracker implemented and tested without audio.** Expected to be delivered largely by Implementation Phase 1 milestones A1, A4 and A7 (`docs/PHASE1_APPLICATION_PLAN.md`). The posterior aligner and the letter tokeniser for CTC targets remain Implementation Phase 2 work. Items:
   - grapheme (and optionally phoneme) tokeniser from Tanzil, with unit tests;
   - passage reference builder using the Phase 1 APIs (no Phase 1 changes);
   - constrained aligner and tracker tested on **synthetic posteriors**, including repeats, restarts, pauses and off-passage cases;
   - metric functions (§5.4–5.5) tested on synthetic predictions;
   - T1/T2/T3 input builders reading only the manifest.
9. **Evaluation protocol frozen in writing:**
   - which metrics are primary (segment alignment accuracy, false-confirmation rate, p95 latency);
   - validation-only tuning;
   - the test-access rule and the reporting template (per reciter, per passage).
10. *(before NFR-07 claims)* Manual spot-check of a sample of test-clip ranges by a qualified reviewer.
11. *(before timing claims)* Word-level annotated subset (§5.6), with annotator guidelines.
12. *(before any product or readiness claim)* The user-condition evaluation of §5.8.2 (learners, women, children, phone microphones), carried out with consent, ethics approval and documented rights. Not started.
