# E0 model readiness review: off-the-shelf Arabic CTC

Written 2026-12-25 for Implementation Phase 2, experiment E0. **Research and readiness only. No model weights or audio were downloaded, nothing was installed, and no inference or training was run.**

Implementation Phase 1 remains **Implementation Complete — Manual Verification Pending** (`docs/PHASE1_APPLICATION_PLAN.md` §6.10). This review does not change that status, the E0 → E1 → E1-abl → E2 → E3 → E4 order, the 85% target, the `D-026` latency definition, `D-040`, or any other decision.

**Sources and their limits:**
- **What was read:** public Hugging Face model and dataset cards, file trees and small JSON files (`vocab.json`, `config.json`, `tokenizer_config.json`), on 2026-12-25.
- **What the licence entries mean:** each is the **displayed** licence (repository metadata or card text). None is a legal review, and none is evidence about the training audio (design doc §0, `D-029`).
- **Commit times:** recorded as the Hub showed them, which was in relative form only.

---

## 1. What E0 is (unchanged)

Design doc §3.4: *approach C: an off-the-shelf Arabic CTC model plus the same aligner and tracker; no training; validates the harness and gives a lower bound.*

So E0 asks two things:
1. Does the full harness work end to end on real model output (posteriors → aligner → tracker → `D-040` metrics)?
2. How well does a model **not** trained by this project track Quran word positions?

A good E0 result is welcome, but E0 does not need to reach the 85% target. A weak result is still a valid lower bound.

## 2. Candidate comparison

Candidates were searched for (no download) among Arabic or Quran CTC checkpoints. Only the models listed here were read in detail.

### 2.1 Technical summary

| # | Checkpoint (revision seen) | Architecture and output | Units and Arabic coverage | Diacritics | Training data (as stated) | Size | 16 kHz mono |
|---|---|---|---|---|---|---|---|
| **C1** | `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` (head `af46c2d8…`, "about 4 years ago") | Wav2Vec2ForCTC, 24 layers, hidden 1024 (≈ 315M parameters, an XLSR-53 large) | **Characters**, 51 tokens: `<pad>` (CTC blank, id 0), `|` word delimiter, `-`, 36 Arabic letters including ء آ أ ؤ إ ئ ة ى and tatweel | 8 harakat in the vocabulary (U+064B–U+0652), but the card's example output drops them | Fine-tuned from `facebook/wav2vec2-large-xlsr-53` on Common Voice 6.1 Arabic (train and validation) and the Arabic Speech Corpus | `pytorch_model.bin` 1.26 GB (pickle) plus an optional Flax copy of 1.26 GB; no safetensors | Yes ("sampled at 16kHz") |
| C2 | `elgeish/wav2vec2-large-xlsr-53-arabic` (head `b5e6df14…`, "over 4 years ago") | Wav2Vec2ForCTC, ≈ 315M parameters | **Buckwalter transliteration**, 56 ASCII tokens; delimiter `/`; `|` means آ | Buckwalter vowel symbols (a, u, i, F, N, K, o, ~) | Same base; Arabic Speech Corpus then Common Voice 6.1 | 1.26 GB `.bin` (pickle) | Yes |
| C3 | `rabah2026/wav2vec2-large-xlsr-53-arabic-quran-v_final` (head `4fa02a03…`, "15 days ago") | Wav2Vec2ForCTC, ≈ 0.3B parameters | **Characters**, 56 tokens: C1's set plus Uthmani ٱ, ٰ, ٓ, ۥ, ۦ | Harakat and Uthmani signs | Fine-tuned from C1 on `rabah2026/Quran-Ayah-Corpus` (audio from Al-Quran.cloud and EveryAyah.com, 44 reciters) | `model.safetensors` 1.26 GB | Yes (card code) |
| C4 | `mostafanewir70/quran-recitation-ctc-onnx` | ONNX export of C3 ("no weights were changed") | As C3 (not read) | Card: "with harakat" | Inherited from C3 | ≈ 240 MB; the card says both 4-bit and int8 | Not stated |
| C5 | `Nuwaisir/Quran_speech_recognizer` (head `17d580ab…`, "over 4 years ago") | Wav2Vec2 CTC from C2 | Buckwalter, 56 tokens | Buckwalter vowels | Kaggle "Quran ASR challenge" data; the terms could not be read | 1.26 GB `.bin` | Not stated |
| C6 | `nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0` (latest commit `7f32349`) | FastConformer hybrid Transducer + **CTC**, ≈ 115M parameters, NeMo 2.0 | **SentencePiece Unigram subwords (1,024)**, not characters | Yes ("diacritical marks"), plus punctuation | MASC 690 h (automatically labelled), Common Voice 17.0 65 h, FLEURS 5 h, **EveryAyah 390 h** | `.nemo` 459 MB | Yes ("16000 Hz Mono-channel") |
| C7 | `nvidia/stt_ar_fastconformer_hybrid_large_pc_v1.0` (latest commit `3e748b4`) | As C6 | Subwords (1,024) | **No** diacritics | MASC, Common Voice 17.0, FLEURS (≈ 760 h); no Quran | `.nemo` 424 MB | Yes |
| C8 | `facebook/mms-1b-all` (head `3d33597e…`) | Wav2Vec2 with language adapters, ≈ 1B parameters | Characters from the `ara` adapter tokenizer (not read); the frequency list also contains Persian and Urdu letters and digits | Rare in the frequency list | Card names FLEURS only; the full MMS training corpora aren't described on the card | ≈ 3.9 GB fp32 plus a 9 MB `ara` adapter | Yes |

Looked at and **not E0 candidates:**
- `uabbas79/quran-phoneme-w2v-bert` and `uabbas79/mutqin-phoneme`, and the `quranic-orgz/omni-ctc-ipa-*` models, output phonemes or IPA. Phoneme units belong to E2's question (unit choice, design §7.2 item 2), not to a letter-based E0.
- `obadx/recitation-segmenter-v2` segments recitations at pauses; it doesn't recognise speech.
- Quran-Lab Zipformer stays excluded (`D-030`) and was not looked at again.

### 2.2 Licence and permission summary (displayed licences, not a legal review)

Uses (design doc §3.5 six-use table):
- **(a)** academic research inference;
- **(b)** fine-tuning or adaptation;
- **(c)** redistribution of the original weights;
- **(d)** redistribution of modified weights;
- **(e)** using the outputs to train another model;
- **(f)** commercial deployment (outside the FYP scope, `D-029`).

| # | Displayed weight licence | LICENSE file? | (a) | (b) | (c) / (d) | (e) | (f) | Training-audio rights (the model inherits these, §0) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **C1** | Apache-2.0 (metadata) | No | Allowed by the displayed licence | Allowed by the displayed licence | Allowed with the Apache notice | Not restricted by the displayed licence | Allowed by the displayed licence (out of scope) | **Arabic Speech Corpus:** CC BY 4.0 on its card, with written consent from the voice talent. **Common Voice:** generally published as CC0; not re-verified here. **Base XLSR-53 pretraining data and weight licence:** not reviewed (see §4.2) | **Best-documented chain. Recommended, subject to §4.2** |
| C2 | Apache-2.0 (metadata) | No | As C1 | As C1 | As C1 | As C1 | As C1 | As C1 | Usable, but the Buckwalter vocabulary adds a mapping step and gives no advantage over C1 |
| C3 | **CC BY-NC 4.0** (metadata) | No | Non-commercial use only; academic research fits `D-029` | Allowed for non-commercial use, with attribution (NC also binds derivatives) | NC, with attribution | Not stated | **Not allowed** | **Not established.** Quran-Ayah-Corpus has a conflicting licence (apache-2.0 metadata vs CC BY-NC-SA 4.0 card) and audio from EveryAyah and Al-Quran.cloud. `docs/DATASETS.md` #4: **INVESTIGATE — NOT APPROVED** | **INVESTIGATE — NOT APPROVED.** Domain-matched, but its training-audio rights are unresolved |
| C4 | Apache-2.0 (metadata) | Not read | — | — | — | — | — | As C3 | **Rejected.** It claims Apache-2.0 for a derivative of a CC BY-NC 4.0 parent, so the licence conflicts |
| C5 | **None** | No | **Not granted.** With no licence, no permission is given | No | No | No | No | Kaggle terms unreadable | **Rejected** (no licence) |
| C6 | CC BY 4.0 (metadata) | No | Allowed by the displayed licence, with attribution | Allowed, with attribution | Allowed, with attribution | Not restricted | Allowed by the displayed licence | **EveryAyah 390 h:** its card says "Licensing of the individual recordings is not documented. Use at your own risk" (`DATASETS.md` #2: NOT APPROVED). **MASC** licence not reviewed | **INVESTIGATE — NOT APPROVED** (EveryAyah recordings) |
| C7 | CC BY 4.0 (metadata) | No | As C6 | As C6 | As C6 | As C6 | As C6 | MASC licence not reviewed; Common Voice; FLEURS | **INVESTIGATE.** No Quran data and no diacritics; subword units (§3.4) |
| C8 | **CC BY-NC 4.0** (metadata and card) | Not confirmed (listing truncated) | Non-commercial use only | Non-commercial use only | NC, with attribution | Not stated | **Not allowed** | MMS training corpora not described on the card | **Not recommended.** NC, ≈ 3.9 GB, and undocumented training data |

**A permissive weight licence is not evidence about the training audio.** For example, C6 shows CC BY 4.0 on its weights, but 390 h of its training audio come from recordings whose licensing its own source card calls undocumented.

## 3. Evaluation readiness

### 3.1 What already exists (checked in code)

| Part | Status | Where |
|---|---|---|
| Letter inventory `ar-letters-v1` (and the diacritic variant) | Implemented (S1) | `ml/acoustic/letter_units.py` |
| CTC targets with word-ID mapping | Implemented (S2) | `ml/acoustic/ctc_targets.py` |
| Posterior aligner with D-027 handling, tested on synthetic posteriors | Implemented (S3) | `ml/acoustic/posterior_aligner.py` |
| Metric functions (transcript quality separate from position quality) | Implemented (S4) | `ml/acoustic/metrics.py` |
| Evaluation inputs built from metadata only (no audio) | Implemented (S5) | `ml/acoustic/eval_inputs.py` |
| Evaluation protocol | Adopted (`D-040`; S6) | `docs/S6_EVALUATION_PROTOCOL.md` |
| `RecognitionResult.frame_posteriors`, `ProviderCapabilities.emits_frame_posteriors`, `ProviderKind.TRAINED_ACOUSTIC`, `licence_ref` | In the A1 contracts | `ml/tracking/contracts.py` |
| Text aligner for decoded text (the E1-abl route) | Implemented (A4) | `ml/tracking/text_aligner.py` |

### 3.2 What is missing

1. **Mapping the model's vocabulary onto `ar-letters-v1`.**
   - **The problem:** `PosteriorAligner.accepts()` requires posteriors over an S1 inventory (`unit_inventory_id == "ar-letters-v1"`). No off-the-shelf model uses that inventory.
   - **Design: see §8.** The first proposal here (merge diacritic, tatweel and special-token columns into the blank, then renormalise) was **withdrawn on 2026-12-25 at the user's instruction**. The CTC blank must keep its original decoding meaning. §8 replaces it.
   - **Status:** implemented and tested synthetically (§8).
2. **An E0 provider and an offline evaluation runner.**
   - The provider follows the `RecognitionProvider` interface, declares `emits_frame_posteriors` and has a `licence_ref` to the register entry.
   - The runner reads clips, gets posteriors, runs S3 and the tracker, and computes S4 and `D-040` metrics.
   - A second route, greedy decoding into the A4 text aligner, gives the E1-abl-style comparison.
   - The live recitation service is **not** changed for E0.
3. **The metric code still missing from S6 §14 (F-11):**
   - chunk-level word-position accuracy;
   - the outcome classes (correct, near, false confirmation, uncertain, missed);
   - grouping by reciter, Surah, Mushaf and split;
   - confidence intervals;
   - latency statistics.
4. **Open S6 parameters that must be fixed before that code:**
   - the scoring-time schedule;
   - the **near** tolerance (Q15; not to be chosen by Claude);
   - the false-confirmation limit (`D-040`, D-S6-4 left open);
   - the remaining S6 questions.
5. **Manual word references: required.** The `D-040` headline (chunk-level word-position accuracy) compares the tracker's word against a **manually verified reference word** at predefined scoring times.
   - Muaalem has no word timings (`word_timing` is empty for every record; F-09).
   - Without manual references, E0 can report only **diagnostics**: CER and WER against the dataset transcripts, coverage, the UNCERTAIN rate and timing. These must not stand in for manual references (S6, point 3 of the user's four points).
   - **No 85% claim is possible without them.**
6. **Evaluation audio with P-R: none exists. This is the hard blocker.**
   - The approved split is entirely Muaalem audio, which is **INVESTIGATE — NOT APPROVED**.
   - The retained 3.65 GB subset holds all four test reciters and **no validation reciter**, so even with permission it would not support the D-040 rule that thresholds are tuned on validation only.
   - Holding the audio is not permission to use it (S7 §9 Q1).
7. **ML runtime: not installed (F-03).** E0 with C1 needs PyTorch (CPU build) and `transformers`, and probably `safetensors`. Installing them needs approval, and their licences go into the dependency register (design §8 item 4).
8. **A register entry for the chosen checkpoint**, before download:
   - a pinned revision (for C1, `af46c2d8531b8dcbb5e23b952f739b372c2e5d2d`);
   - the six-use table;
   - the training-data terms;
   - the base-model question in §4.2.
9. **The storage plan (S7, proposed `D-042`): awaiting approval.**

### 3.3 How the model output connects to the passage aligner

```
16 kHz mono PCM ──► E0 provider (CTC model, offline) ──► T × V log-probs (model vocabulary)
                                                        │
                                   vocabulary mapping ──┘──► T × 38 log-probs over ar-letters-v1
                                                                         │
                                   S3 PosteriorAligner (constrained to the selected passage,
                                   stable word IDs, D-027 rules) ──► PassageWordTracker ──► TrackingDecision
                                                                         │
                                   S4 / D-040 metrics against manual word references at scoring times

Ablation route: log-probs ──► greedy CTC decode ──► text tokens ──► A4 TextTokenAligner ──► same tracker
```

- The model never writes canonical text. Its output is only evidence; the word positions and IDs always come from `assemble_passage()`.
- A CTC model doesn't choose a Quran position. The aligner and tracker do.

### 3.4 Why subword models (C6, C7) don't fit E0 now

S3 aligns letter posteriors. A model over 1,024 SentencePiece pieces would need either:
- a subword-aware aligner, which is new work outside S3; or
- decoding to text and using the A4 text route only.

That loses E0's main purpose, which is testing the posterior aligner. C6 also needs the NeMo toolkit, which recommends Linux and is a heavy install, and its Quran data rights are unresolved.

### 3.5 How `D-040` applies to E0

- **Headline:** chunk-level word-position accuracy, an exact match at the scoring times.
- **Reported alongside:**
  - **coverage**, reported next to confirmed-only accuracy;
  - **near** and **UNCERTAIN**, kept separate and both counted incorrect for the headline;
  - false confirmations;
  - the correct abstentions on the six D-027 pairs, reported separately from ordinary errors.
- **Recognition quality (CER over letter units, WER):** a separate diagnostic table, never compared with 85%.
- **Tuning:** thresholds are tuned on validation only, and the frozen test set is run once per configuration.
- **Latency:** follows `D-026`, with backend time kept separate from end-to-end time. E0 is offline, so it can report only model and aligner time per chunk, on this laptop, labelled as such. **The 2.5 s p95 target cannot be judged from E0 offline runs.**

## 4. Hardware and storage

### 4.1 This machine

Dell Latitude 3470: i5-6300U (2 cores, 4 threads), 15.7 GB RAM, Intel HD 520, no NVIDIA GPU. **Free space on C: on 2026-12-25: 8.1 GB** (it was 9.0 GB earlier in S7).

| # | Weights | Inference on this CPU | Disk needed (weights plus runtime, estimated) | Verdict for local E0 |
|---|---|---|---|---|
| **C1** | 1.26 GB fp32 (download only `pytorch_model.bin`, not the Flax copy) | Plausible for offline evaluation of clip-level audio: a 315M-parameter wav2vec2 in fp32 needs roughly 1.3 GB for weights plus activations that grow with clip length. Speed **not measured**; real-time live use is unknown and must be measured, not assumed | ≈ 1.3 GB model plus ≈ 1–1.5 GB for a CPU-only PyTorch and `transformers` install, so **≈ 2.5–3 GB** of the 8.1 GB | **Feasible locally** for offline E0, with little room to spare |
| C3 | 1.26 GB safetensors | Same as C1 | Same as C1 | Feasible technically; blocked on rights |
| C6, C7 | ≈ 0.45 GB | Smaller model, but NeMo on Windows is not a supported path ("Preferred OS: Linux") | NeMo and its dependencies are several GB | Not practical locally |
| C8 | ≈ 3.9 GB fp32 | 1B parameters on 2 cores: slow, and heavy on RAM | ≈ 5 GB or more | **Not practical locally** |

- **No cloud GPU is needed for E0 with C1.** E0 is inference only.
- **Cloud GPU (`D-032`, reserved) is neither assumed nor approved.**
- **Evaluation audio also needs disk.** The Juz 30 test shards already retained (3.65 GB) take up the rest of the margin; re-downloading validation audio would not fit (F-14).

### 4.2 Points to settle before any download

- **Pickle weights (C1 and C2):** these ship only as `pytorch_model.bin`. Loading a pickle can execute code. The safe options are:
  - a safetensors file, if the repository has an official one (open PR branches exist; not checked);
  - loading with `weights_only=True`;
  - converting once, in isolation.

  This must be decided with the download approval.
- **Base model of C1, `facebook/wav2vec2-large-xlsr-53`:**
  - its weight licence and pretraining-data terms were **not reviewed** here;
  - it is the same family as XLS-R, whose weight licence is **UNRESOLVED** (Apache-2.0 metadata tag, no licence file, upstream fairseq MIT);
  - its pretraining data is reported in the XLSR paper as including BABEL, which is LDC-distributed (not verified here).

  The user should decide whether the same resolution is needed for C1's base before C1 is registered.
- **Base-model findings (read 2026-12-25; see §10):** summarised in §10, which supersedes the bullet above where they differ.
- **Common Voice 6.1 Arabic:** its licence is generally stated as CC0, but it was not re-read in this review. It should be confirmed from the dataset page when C1 is registered.

## 5. Recommendation

**Recommended E0 candidate: C1, `jonatasgrosman/wav2vec2-large-xlsr-53-arabic`, pinned at revision `af46c2d8531b8dcbb5e23b952f739b372c2e5d2d`**, subject to the §4.2 checks and the user's approval.

Why C1:
1. **Its licence chain is the best documented of the candidates:**
   - Apache-2.0 displayed on the weights;
   - training audio from the Arabic Speech Corpus (CC BY 4.0, with written consent from the voice talent) and Common Voice (crowd-sourced, generally CC0);
   - no Quran recordings with unknown rights.
2. **Its character vocabulary maps directly onto `ar-letters-v1`** with a small folding table (§3.2 item 1), so it exercises the S3 posterior aligner, which is E0's purpose.
3. **It runs on this laptop's CPU** for offline evaluation and fits on disk, so no cloud GPU is needed.
4. **It's a fair lower bound.** It was never trained on Quran recitation, so whatever it reaches measures the harness and the constrained alignment, not a model that has already seen the evaluation reciters.

What C1 can't be expected to do:
- **Recitation is outside its training domain.** Tajweed lengthening, melodic recitation and Uthmani-specific words are all unseen.
- **Its error rates are high even on read Modern Standard Arabic:** the card reports Common Voice WER 39.59% and CER 18.18%, measured by the uploader on its own normalised text.
- **E0 with C1 may score far below 85%.** That would still be a valid E0 result. Nothing here predicts its score.

**C3 (Quran fine-tune) is the domain-matched alternative, but it is not recommended now.**
- Its weights are CC BY-NC 4.0 (non-commercial use is acceptable under `D-029`).
- Its training audio comes from Quran-Ayah-Corpus (EveryAyah and Al-Quran.cloud). That corpus is already **NOT APPROVED** in `DATASETS.md`, because its licence conflicts and its recording rights aren't established.
- Under the design doc §0, the model inherits those limits.
- It could become an E0 comparison only if the user resolves or accepts that question explicitly.
- **There is also a test-contamination risk.** Quran-Ayah-Corpus lists 44 professional reciters. Some may also be reciters in the Muaalem evaluation split, which would make C3 unsuitable for an unseen-reciter result. The overlap has not been checked.

**Status: E0 is BLOCKED.** No E0 evaluation can run until the evaluation audio (§3.2 item 6), the manual references (item 5) and the runtime and download approvals (items 7–9) are all in place.

## 6. Questions requiring the user's approval

1. **Candidate:** register C1, at the pinned revision, as the E0 checkpoint, filling in the six-use table in the design doc §3.5? Or choose another candidate?
2. **C1's base model:** does `facebook/wav2vec2-large-xlsr-53` (weight licence and BABEL-including pretraining data) need the same resolution as XLS-R before C1 can be used?
3. **C3:** keep it out of E0, as recommended, or investigate it as a domain-matched comparison? Either way, its training-audio rights must be resolved first and reciter overlap checked.
4. **Evaluation audio (P-R):** send the drafted Muaalem inquiry, look for an alternative evaluation set with documented P-R, or both? No retained audio is used without that permission.
5. **Manual word references:**
   - who annotates;
   - how many clips, and which reciters and Surahs;
   - with what tool and double-checking;
   - linked to the open S6 scoring-time schedule.
6. **Open S6 parameters:** the scoring-time schedule, the near tolerance (Q15) and the false-confirmation limit, decided before the metric code is written.
7. **Vocabulary-mapping design:** superseded by §8 and §11, where the open choices are listed.
8. **Building the harness pieces that need no audio:**
   - the vocabulary mapping;
   - the offline E0 runner;
   - the S6 §14 metric code.

   These could be built and tested on synthetic data and real vocabulary files before any download.
9. **Runtime and download:** later, approve installing a CPU-only PyTorch and `transformers` (licences recorded), and downloading C1's `pytorch_model.bin` (≈ 1.3 GB), with the pickle-safety option from §4.2 and a storage location (S7, proposed `D-042`).

## 7. Sources read (2026-12-25)

- **Models:**
  - https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-arabic (card, tree, `vocab.json`, `config.json`, `special_tokens_map.json`);
  - https://huggingface.co/elgeish/wav2vec2-large-xlsr-53-arabic (card, tree, `vocab.json`, `tokenizer_config.json`, `config.json`);
  - https://huggingface.co/rabah2026/wav2vec2-large-xlsr-53-arabic-quran-v_final (card, tree, `vocab.json`, `config.json`);
  - https://huggingface.co/mostafanewir70/quran-recitation-ctc-onnx (README only);
  - https://huggingface.co/Nuwaisir/Quran_speech_recognizer (card, tree, `vocab.json`);
  - https://huggingface.co/nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0 and https://huggingface.co/nvidia/stt_ar_fastconformer_hybrid_large_pc_v1.0 (cards and trees);
  - https://huggingface.co/facebook/mms-1b-all (card, partial tree, `vocabs/ara.txt`).
- **Datasets:**
  - https://huggingface.co/datasets/tarteel-ai/everyayah;
  - https://huggingface.co/datasets/rabah2026/Quran-Ayah-Corpus;
  - https://huggingface.co/datasets/halabi2016/arabic_speech_corpus;
  - Kaggle `quran-asr-challenge` data and rules pages (body not readable without JavaScript).
- **Search pointers** (not used as evidence): Hugging Face search results for Arabic and Quran CTC models.

---

# Update 2026-12-25: limited E0 preparation (authorised by the user)

**E0 inference and evaluation remain BLOCKED.** No weights, dataset or audio were downloaded or opened, nothing was installed, and nothing was inferred or trained. Phase 1 status is unchanged.

## 8. CTC vocabulary mapping (design, implemented and tested synthetically)

Module: `ml/acoustic/ctc_vocab.py`. The S1 inventory, the frozen normaliser, S2–S6 and the A4 tracker are unchanged and used read-only.

### 8.1 The provisional candidate's actual vocabulary

From `vocab.json` at revision `af46c2d8…` (text only), 51 tokens in column order:
- `<pad>` (id 0) is the CTC blank: it is the model's `pad_token_id`, and Hugging Face's Wav2Vec2 CTC decoding removes it.
- `<s>`, `</s>` and `<unk>` (ids 1–3) are special tokens. A CTC fine-tune doesn't normally emit them, but nothing guarantees that.
- `|` (id 4) is the word delimiter. `-` (id 5) is a hyphen carried over from the Common Voice text.
- Ids 6–42 are 37 characters: 36 letters, and tatweel at id 32.
- Ids 43–50 are the 8 harakat U+064B–U+0652.

How the frozen normaliser classifies them (checked by running it on each token, and fixed by tests):

| Role | Tokens | Treatment |
|---|---|---|
| BLANK | `<pad>` | **Copied unchanged** into S1 `<blank>` (bit for bit) |
| SEPARATOR | `|` | Copied unchanged into S1 `|` |
| LETTER | 36 letters | The normaliser decides: آ أ إ → ا; ى → ي. ء ؤ ئ ة and the rest stay distinct |
| DIACRITIC | ً ٌ ٍ َ ُ ِ ّ ْ | **Excluded** from every S1 column; mass reported |
| NON_LETTER | ـ (tatweel) | Excluded (the normaliser removes it); mass reported |
| SPECIAL | `<s>` `</s>` `<unk>` | Excluded; mass reported; kept as visible errors in the transcript |
| UNMAPPED | `-` | Excluded; mass reported; kept as a visible error |

S1 letters the model **cannot emit** are the four small letters ۥ ۦ ۧ ۨ, which the normaliser keeps. **78 of the 2,456 Juz 30 words (3.2%) contain one; Al-Fatiha has none** (counted on the frozen passage).

### 8.2 Posterior path (for S3)

`map_log_probs()` turns a `T × 51` log-softmax matrix into `T × 38` `FramePosteriors` over `ar-letters-v1`:
1. **The blank keeps its meaning.** The S1 blank column *is* the model's blank column, and no other column is ever added to it. A frame where the model was confident of a fatha, `<unk>` or `-` keeps the model's own (low) blank value, so it is never turned into a confident blank. Tests check bitwise equality and these cases one token at a time.
2. **The separator** is copied unchanged.
3. **Folded letters are summed** (log-sum-exp). أ, إ, آ and ا are one S1 event ا. This moves no mass between different S1 units.
4. **Excluded columns are left out, not reassigned, and rows are not renormalised.**
   - Each frame's S1 columns plus its excluded mass add up exactly to 1, a partition tested on random rows.
   - S3 scores every frame relative to the best of the 38 units (`_credit`, `_run_frames`), so rows that sum to less than 1 are valid input. The A1 contract never required normalised rows.
5. **The excluded mass is reported, never lost.** Per frame and per role (`MappingDiagnostics.excluded_log_mass`, `excluded_by_role`), plus a count of frames whose model argmax was each role.
6. **Absent S1 letters** use one of two policies:
   - **FLOOR** (default): a fixed log-probability of ln 10⁻¹² ≈ −27.6, a known and reported penalty;
   - **SHARE** (variant only): copies explicitly configured letters' evidence, for example ۥ ← و. **It never uses the blank.** It must name a source for every absent unit.

   Which policy to evaluate is a user decision (§11).
7. **Input checks.** Rows must be log-probabilities, and raw logits are refused (|logsumexp(row)| ≤ 10⁻³). Rows must also be finite and match the vocabulary width.
8. **The mapping has a stable ID**, for example `jonatasgrosman-xlsr53-ar@af46c2d8->ar-letters-v1/1fcdd0a6fa1f`, which changes with any mapping choice. It goes into the frozen-configuration hash.

Only the letters-only inventory is supported. A diacritic inventory would need target units such as U+0670 (superscript alef), which is frequent in Uthmani text but absent from this vocabulary. Forced alignment would then always pay a floor penalty on fully vowelled targets.

### 8.3 Token path (transcripts and the E1-abl text route)

`greedy_decode()` decodes **in the model's own vocabulary** with the standard CTC rule: argmax per frame, merge consecutive identical tokens, then remove only the blank. So:
- **Repeated letters need a blank between them.** ل `<pad>` ل gives two lams; ل ل ل gives one.
- **A diacritic between two identical letters separates them, as the model's own decoder would.** ل َ ل gives two lams plus one fatha. Merging diacritics into the blank would have kept that separation, but it also inflates blank evidence on the posterior path; §8.2 avoids that.
- **Each word keeps every symbol:**
  - `raw`, the model's spelling;
  - `letters`, the S1 units, always equal to `normalize_arabic_text(raw)` (tested);
  - `diacritics`;
  - `non_letters` (tatweel);
  - `unreadable` (`<unk>`, `<s>`, `</s>`, `-`).

  A word with an unreadable symbol is flagged. A word made only of unreadable symbols stays in the list, counted, even though it adds no letter units to CER and LER.
- `letter_units()` gives the S1 sequence with `|` between words for S4 `unit_error_rate` and `transcript_quality`.

### 8.4 Known effects (documented, tested, not hidden)

1. **Folding collision.** Two consecutive frames أ then ا with no blank are two letters to the model but one ا when the S1 matrix is read as CTC. The token path keeps the model's reading, and a test fixes the effect.
2. **Small letters (ۥ ۦ ۧ ۨ).** 3.2% of Juz 30 words need a letter the model never outputs, so under FLOOR those words cost more to align and are more likely to stay unconfirmed. The effect should be reported per category once audio is allowed.
3. **Uthmani spelling vs everyday (imlāʾī) spelling.** The canonical letters follow the Uthmani rasm, for example ٱلصِّرَٰطَ → الصرط. A model trained on Modern Standard Arabic text tends to spell الصراط, with an extra ا. The aligner sees an inserted letter. This is a structural limit of any MSA-trained model in E0. A fix would need a new S1 inventory or reference variant (new inventory ID, never a change to v1), which is a decision for the user.
4. **Offline, full-context posteriors.** The runner gets posteriors for the whole clip at once, then feeds them in 0.5 s chunks. This is not streaming, and any timing is labelled offline. The `D-026` p95 ≤ 2.5 s target cannot be judged from it.

### 8.5 Offline E0 runner (structure only)

Module: `ml/acoustic/e0_runner.py`.
- **The model sits behind `CtcAcousticModel`**, a protocol: 16 kHz mono samples in, `T × V` log-probabilities out, plus `ModelInfo` (model ID, revision, a required `licence_ref`, provider kind, frame shift). Replacing the model doesn't change the runner.
- **Each clip supplies its own samples through a callable.** The module contains no audio loader, no model loader and no file reading (a test checks this).
- **Per chunk:** mapping → `RecognitionResult(frame_posteriors=…)` → S3 `PosteriorAligner` → unchanged A4 `PassageWordTracker`. A timeline is recorded: status, position, word ID and last valid position, with mapping and alignment wall-clock time.
- **Per clip:** the model-space transcript and the mapping diagnostics.
- **No headline scoring.** That needs the open S6 schedule (Q1a, Q1b) and manual references.

### 8.6 S6 statistics implemented (approved parts only)

Module: `ml/acoustic/protocol_stats.py`, the parts of S6 §14 whose rules `D-040` already fixes:
- LER, with diacritics removed from both sides (§14.5).
- Micro, macro and worst-group rates with the small-cell flag below 30 units (§14.6; D-S6-2, D-S6-8).
- Bootstrap percentile intervals in both schemes (§14.7; D-S6-8):
  - units within reciter, resampled by recording;
  - reciter cluster, reporting the number of distinct reciter resamples (35 for 4 reciters, 10 for 3).

  B defaults to 10,000 and the seed is required. There is no interval for synthetic data or small cells.
- Nearest-rank p50, p95 and p99 with the maximum, plus the real-time factor (§14.8, part; D-S6-7).
- The frozen-configuration hash over every S6 §11.3 field, and a log that allows one test run per hash (§14.9; §11.4).

**Not implemented, because S6 leaves them open:**
- scoring-point outcome classification and the schedule (Q1a, Q1b, Q8);
- the near tolerance (Q15);
- identical-Ayah, T2 and category classes that depend on those;
- the FCR limits (Q2);
- the backlog test and warm-up length (Q6);
- calibration.

### 8.7 Tests

All synthetic: frames are built from the real token list, the "samples" are zero arrays the stand-in model ignores, and no audio or model is involved.

| File | Tests | Covers |
|---|---|---|
| `ml/tests/test_acoustic_ctc_vocab.py` | 39 | Token roles from the frozen normaliser; folding; absent units; the blank copied bit for bit; excluded tokens never added to the blank (7 cases); mass partition; logits refused; repeated letters and blank separation; a diacritic separating identical letters; unknown and unmapped tokens kept visible; tatweel; normaliser equality; folding collision; confidence; vocabulary validation; SHARE checks |
| `ml/tests/test_acoustic_protocol_stats.py` | 14 | LER; nearest rank (no interpolation); latency note required; RTF; micro, macro, worst and small cells; no interval for synthetic or small data; reproducible seed; 35 and 10 cluster resamples; recordings kept together; hash stability and required fields; one test run per hash |
| `ml/tests/test_acoustic_e0_runner.py` | 8 | Protocol and info checks; Al-Fatiha end to end through the mapping, S3 and the tracker (synthetic frames); diacritic frames in place of blanks still align; chunk timeline and times; model-space transcript; off-passage frames never confirm; bad clips refused; no audio or model imports |

- **Results (2026-12-25):** new tests 61 passed. Full `pytest` **1,272 passed**, 0 failed (1,211 before plus 61), with the one known third-party warning.
- **Ruff and Black:** clean on all six new files.
- **Protected files:** frozen Quran modules, S1–S5 modules and the A4 tracker unchanged (hash check in §11).

## 9. Muaalem: permission status and local audio (corrected 2026-12-25)

### 9.1 Permission: what the project record says

The user's instruction says the record already contains a confirmation that Muaalem may be used for non-commercial academic research. **No such confirmation was found.** Every record checked says the opposite:
- `docs/DATASETS.md`: "No dataset is approved at any level". The A9 check says Muaalem remains **INVESTIGATE — NOT APPROVED** at every `D-029` level, including research use.
- `D-025` (2026-12-17): "Muaalem stays NOT APPROVED". `D-029`: no dataset is approved automatically, and its licence and underlying rights must be verified.
- `docs/S7_AUDIO_STORAGE_AND_PRIVACY_PLAN.md` §2.2 and `docs/MUALEM_METADATA_INVENTORY.md`: the retained subset "must not be used for evaluation, training or annotation until the permission they need is recorded".

So the documented status is **unchanged here**. Changing it is the user's decision. If the user now grants non-commercial academic research use (P-R), it should be recorded as a new decision, with its basis, under the next free number. `D-042` is proposed for S7, so this would be `D-043`. This review doesn't record it, because no approval wording has been given.

**What P-R would cover, if granted** (the `D-029` definition: "obtaining, inspecting, analysing and evaluating on the data for non-commercial academic work"):
- decoding the audio and running E0 inference on it;
- computing metrics;
- manual word-reference annotation, which is analysis.

It would **not** cover:
- training or fine-tuning (P-T; not needed for E0);
- redistributing audio or annotations containing audio (P-D);
- any commercial use (P-C).

The S7 storage and privacy rules would still apply.

### 9.2 Local audio availability (from the folder listing; no file opened)

| Item | Finding | Evidence |
|---|---|---|
| Retained audio shards | 11: the last shard of Mushafs 0.0, 1.0, 2.1, 5.0, 6.0, 7.0, 8.0, 11.0, 19.0, 24.0, 25.0 (260–363 MB each) | `data/raw/muaalem/muaalem-annotated-v3/moshaf_*/` listed 2026-12-25 |
| Validation reciters (4, 12, 27; Mushafs 4.0, 12.0, 27.0) | **No audio locally.** The folders exist and hold **0 shards** | Same listing |
| Test reciters (1, 5, 8, 24) | Present (Mushafs 1.0, 5.0, 8.0, 24.0) | Same listing |
| Train reciters | 7 Mushafs present (0.0, 2.1, 6.0, 7.0, 11.0, 19.0, 25.0) | Same listing |
| Surahs in the retained shards | Documented as each Mushaf's **last** shard, holding Juz 30. The exact clips in each shard are **unverified**: the manifest has no shard locator (F-10), and building one means opening the shards | Inventory §2, S7 §2.2 |
| Al-Fatiha | **Probably not local for any reciter.** Surah 1 would sit in each Mushaf's first shard, which was not retained (an inference, not verified) | — |

### 9.3 Is the local audio enough for an E0 diagnostic?

- **For a valid D-040 evaluation: no.** Thresholds must be tuned on **validation** only, and a test run needs a configuration frozen that way. No validation audio is local, so the test audio that is local can't be used for a valid test run.
- **For a labelled harness diagnostic: possibly, with a decision.** The 7 train-reciter Juz 30 shards could exercise the pipeline on real audio:
  - CER, LER and WER against the dataset transcripts;
  - the excluded-mass and small-letter effects;
  - offline timing;
  - the UNCERTAIN rate.

  C1 was never trained on Muaalem, so these reciters are unseen by the model. S6 §9 still treats train-split figures as non-evaluation, so they would have to be labelled as a harness diagnostic, never compared with 85%, and would need P-R first.
- **Validation audio would fit on disk.** Re-downloading only the last (Juz 30) shard of Mushafs 4.0, 12.0 and 27.0 would be about 0.8–1.1 GB, judging by the retained shards' sizes (an estimate). That fits in the 8.1 GB free alongside the model and runtime (§4.1). Al-Fatiha would need first shards too. Each download needs separate approval, and P-R.

## 10. Base model `facebook/wav2vec2-large-xlsr-53` (read 2026-12-25; no download)

| Question | Finding | Status |
|---|---|---|
| Weight licence | Hugging Face metadata `apache-2.0`; **no LICENSE file** in the repository. The upstream fairseq repository is **MIT** ("Copyright (c) Facebook, Inc. and its affiliates"). Fairseq was archived on 20 March 2026 | **UNRESOLVED.** The same pattern as XLS-R: a metadata tag versus an upstream repository licence that doesn't name the checkpoints |
| Licence statement for the released checkpoints | The fairseq wav2vec README states **none** for any checkpoint | Unresolved |
| Pretraining data | Fairseq README: "XLSR-53 \| Large \| 56k \| 53 \| MLS, CommonVoice, BABEL". MLS is 8 languages, 50.7k h; Common Voice is 36 languages, 3.6k h; BABEL is 17 languages, 1.7k h. The arXiv abstract (2006.13979) names CommonVoice and BABEL only as benchmarks | Provenance recorded. **BABEL** is an IARPA programme corpus distributed under LDC licence agreements (general knowledge, not verified here). Whether weights pretrained on it may be used for research inference is **unresolved** |
| Hugging Face card | "pretrained on 16kHz sampled speech audio"; "should be fine-tuned on a downstream task"; the dataset box lists `common_voice` only | — |
| Weight files | `pytorch_model.bin` 1.27 GB (**pickle**, imports `torch._utils._rebuild_tensor_v2`) and `flax_model.msgpack` 1.27 GB. No safetensors on `main`. Unmerged SFconvertbot safetensors discussions #3 and #6–#9 exist; their branches weren't checked | — |
| The Arabic model's safe-loading options | `main` has pickle only. **`refs/pr/1`** (SFconvertbot, commit `ae71c69`, **unmerged**, about 4 years old) adds `model.safetensors` (1.26 GB) | See below |

**Safe-loading requirements** (to settle with any download approval):
1. **Never unpickle untrusted weights in the project environment.** If `pytorch_model.bin` is used, load it with `torch.load(..., weights_only=True)`, the restricted unpickler and the default in recent PyTorch, with the PyTorch version recorded.
2. **Or use `model.safetensors` from `refs/pr/1`, pinned to commit `ae71c69`.** It runs no code on load. But it is a **bot conversion that the model author never merged**, so its tensors should be checked once against the author's `.bin`, loaded safely as in (1), before results depend on it.
3. **Download only the PyTorch weights**, not the Flax copy, and record the SHA-256 of every file used. The checkpoint hash is part of the frozen-configuration hash (S6 §11.3).
4. **Pin revisions:** `af46c2d8…` for `main`, or `ae71c69` for the safetensors branch.

## 11. Status summary, remaining blockers and decisions

| Item | Status |
|---|---|
| Vocabulary mapping (`ctc_vocab.py`) | **Implemented; tested synthetically** |
| Offline E0 runner structure (`e0_runner.py`) | **Implemented; tested synthetically** (a stand-in model) |
| S6 statistics fixed by `D-040` (`protocol_stats.py`) | **Implemented; tested synthetically** |
| Scoring-point classification, near tolerance, FCR limits, backlog test, calibration | **Awaiting user approval** (open S6 questions) |
| Real E0 provider (model loading) | **Awaiting licensing** (§10) **and user approval** (runtime install, download) |
| E0 runs on real audio | **Awaiting audio** (no local validation audio) **and licensing** (Muaalem P-R not recorded, §9.1) |
| Manual word references | **Awaiting user approval** (who, how many, tool) **and audio** |
| C3 (Quran fine-tune) | **Excluded**, as instructed |

**Protected files** (hash check, 2026-12-25): `quran_parser.py`, `quran_words.py`, `quran_passages.py`, `arabic_text.py`, `letter_units.py`, `ctc_targets.py`, `posterior_aligner.py`, `metrics.py`, `eval_inputs.py`, `text_aligner.py`, `word_tracker.py`, both Tanzil copies and the Muaalem manifests: unchanged by this task.

**Remaining E0 blockers:**
1. Muaalem P-R is not recorded (§9.1).
2. No validation audio is local (§9.2).
3. The base-model weight licence and BABEL pretraining terms are unresolved (§10).
4. There is no manual word reference set.
5. S6 Q1a, Q1b, Q2 and Q15 are open.
6. No ML runtime is installed.
7. There is no register entry for C1.
8. The S7 storage plan (proposed `D-042`) is awaiting approval.

**Decisions requiring the user's approval:**
1. **Muaalem P-R:** does the user grant non-commercial academic research use now, to be recorded as `D-043` with its basis? No earlier record of it was found.
2. **Local train-reciter audio:** may it be used for a labelled harness diagnostic, never compared with 85%, once P-R is recorded?
3. **Validation audio:** approve re-downloading the Juz 30 shards of Mushafs 4.0, 12.0 and 27.0 (about 1 GB, estimated), and possibly first shards for Al-Fatiha.
4. **Base model:** accept its displayed Apache-2.0 tag and its BABEL-including pretraining for research inference, or require resolution first, as for XLS-R?
5. **Safe loading:** `.bin` with `weights_only=True`, or the unmerged safetensors branch `ae71c69` with a one-time tensor check?
6. **Absent small letters:** FLOOR only, or also evaluate SHARE (ۥ←و, ۦ←ي, ۧ←ي, ۨ←ن) on validation?
7. **Uthmani vs imlāʾī spelling:** accept it as a documented E0 limitation, or plan a reference-variant inventory (new ID) for later?
8. **The open S6 questions:** Q1a and Q1b (schedule), Q2 (FCR limits), Q15 (near tolerance).
9. **Manual references:** who annotates, how many clips, which tool and what double-check.
10. **Later:** the CPU runtime install (PyTorch, `transformers`, and `safetensors` if chosen), with licences recorded.


---

## Update 2026-12-26: approved decisions, licensing review, S6 parameter proposal and storage review

> **Status.** E0 inference and evaluation **remain BLOCKED**. This update records the user's decisions of 2026-12-26 and adds four research proposals. Nothing was downloaded except small public metadata pages (JSON, README and licence text, all under 300 KB; no weight file, no dataset file, no audio). Nothing was installed, loaded, inferred or trained, and no code changed. §11 is kept as it was; §16 replaces its blocker and decision lists.

## 12. Decisions approved by the user (2026-12-26)

| # | Decision | Recorded as |
|---|---|---|
| 1 | **Muaalem non-commercial academic research use.** The user reports having received confirmation from the dataset owners that non-commercial academic research use is permitted. Scope: obtaining and inspecting the dataset audio; academic analysis and evaluation; non-commercial research experiments. **Not** redistribution and **not** commercial use. The user is not asked to contact the owners again | `D-043` (1)–(2) |
| 2 | **Training-reciter audio:** may be used for clearly labelled **pipeline smoke tests only**. All test-reciter audio is excluded. Results are never compared with the 85% target and never used to tune validation thresholds. Every output is labelled "training-reciter diagnostic" | `D-043` (3) |
| 3 | **Validation audio:** preparing the re-download of the three validation Mushafs' Juz 30 shards (4.0, 12.0, 27.0; about 1 GB) is approved. **The download itself waits** until the S7 storage plan and the destination are reviewed and approved (§15) | `D-043` (4) |
| 4 | **Missing small letters (ۥ ۦ ۧ ۨ):** keep the tiny fixed score (`AbsentUnitPolicy.FLOOR`). Related-letter copying (`SHARE`) is not implemented or used | `D-043` (6) |
| 5 | **Uthmani vs standard spelling:** accepted as a documented E0 limitation. Affected words (those with small letters or other Uthmani-only spellings) and their results are reported separately where possible | `D-043` (6) |

**How D-043 sits with the earlier decisions.**
- `D-029` requires each permission level to be recorded separately. `D-043` records **P-R** (research use) as granted on the user's report.
- **P-T (training and fine-tuning)** is not named in the scope above. `D-025`'s "no training on Muaalem" therefore still stands, and E1 needs a separate decision. If the owners' confirmation does cover fine-tuning, the user only needs to say so; no new contact with the owners is needed.
- **P-D and P-C** stay not granted.
- The confirmation is **user-reported**: no copy of it is in the repository. Filing a copy (a screenshot or the message text) under the project's own records is recommended, so the basis can be shown to an examiner. This is a recommendation, not a blocker.
- The frozen manifests keep their historical `license_status: "NOT_APPROVED"` field. They are not edited (manifests are frozen). `D-043` governs from 2026-12-26.

`docs/DATASETS.md` gets a short dated note pointing to `D-043`, because `D-029` (3) requires permission levels to be recorded there before any download.

## 13. Licensing review (task A)

Sources were read on 2026-12-26: the Hugging Face model API and README files with `curl` (metadata only), the conversion tool's source code, the fairseq README and licence files, and the LDC agreement PDF. The WebFetch tool refused these hosts, so `curl` was used for public metadata pages only. **No legal conclusion is drawn beyond what the sources say.**

### 13.1 Base model `facebook/wav2vec2-large-xlsr-53`

| Evidence | What it says |
|---|---|
| HF API, commit `c3f9d884181a224a6ac87bf8885c84d1cff3384f` (last modified 2022-03-18) | `license: apache-2.0` tag. Datasets listed: `common_voice` only |
| HF file list (main) | **No LICENSE file.** Weights: `pytorch_model.bin` 1,269,737,156 B (pickle; sha256 `31434022…dcb`) and `flax_model.msgpack` 1,269,577,963 B. **No safetensors file** |
| HF model card text | No licence wording beyond the tag. It points to the original fairseq release |
| fairseq `examples/wav2vec/README.md` | XLSR-53 row: "Large \| 56k \| 53 \| MLS, CommonVoice, BABEL", with a download link to `dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr_53_56k.pt`. **No licence statement for the checkpoints** (the word "licen…" does not occur) |
| fairseq `examples/wav2vec/xlsr/README.md` | No licence statement |
| fairseq `LICENSE` | "MIT License. Copyright (c) Facebook, Inc. and its affiliates." It is the repository's licence; it does not mention checkpoints |

**Finding.** None of the sources read contains an explicit licence statement for the pretrained XLSR-53 weights. The Apache-2.0 tag is repository metadata on the Facebook organisation's Hugging Face page. The MIT licence covers the fairseq repository, and whether it extends to the separately hosted checkpoint is not stated. The Hugging Face card's dataset list is incomplete: it names only Common Voice, while the fairseq release names MLS, Common Voice and BABEL. **The weight licence stays UNRESOLVED**, as for XLS-R (`D-028`, revision 6 of the design doc).

### 13.2 BABEL pretraining data

| Evidence | What it says |
|---|---|
| LDC catalog (`catalog.ldc.upenn.edu/LDC2016S02`) | Not available: "LDC Catalog Temporarily Unavailable … maintenance" (2026-12-26) |
| LDC non-member agreement for IARPA Babel Lao (LDC2017S08), text read from the LDC PDF | "User agrees to use the Data received under this Agreement only for non-commercial linguistic education, research and technology development." "Unless explicitly permitted herein, User shall not otherwise publish, retransmit, disclose, display, copy, reproduce or redistribute the Data." Users must insert "This product contains or makes use of IARPA data, IARPA Babel Lao Language Pack …" in any product or publication that references the data. "LDC may be required to identify recipients of the Data to IARPA." |
| Search results (LDC licence pages) | Babel packs have separate for-profit, not-for-profit-member and non-member agreements, and the terms vary by pack |

**Findings.**
- The agreement read restricts the **data** to non-commercial education, research and technology development, and forbids redistributing the **data**.
- It **does not mention models trained on the data**, or their weights.
- Which Babel packs Meta used, and under which agreement category, is **not stated** in any source read.
- So whether BABEL's terms restrict the use of XLSR-53's weights cannot be determined from these sources. Our planned use (non-commercial academic research, no redistribution of weights) is within the purposes the agreement names for the data itself, but that is an observation, not a licence conclusion.
- The required attribution wording applies to products that use the Babel **data**. Whether it applies to a model pretrained on it is not addressed.

### 13.3 Recommended checkpoint `jonatasgrosman/wav2vec2-large-xlsr-53-arabic`

| Evidence | What it says |
|---|---|
| HF API, main commit `af46c2d8531b8dcbb5e23b952f739b372c2e5d2d` (2022-12-14) | `license: apache-2.0` tag; datasets `common_voice`, `arabic_speech_corpus`; not gated |
| File list (main) | **No LICENSE file.** `pytorch_model.bin` 1,262,142,936 B (sha256 `a0b26f6d…857b`), `flax_model.msgpack`, `config.json`, `vocab.json`, `special_tokens_map.json`, `preprocessor_config.json` |
| Model card | Fine-tuned from `facebook/wav2vec2-large-xlsr-53` on the train and validation splits of Common Voice 6.1 and the Arabic Speech Corpus. Reports Common Voice Arabic test WER 39.59 and CER 18.18 (author's figures; not ours, not Quran) |
| Arabic Speech Corpus dataset card (`halabi2016/arabic_speech_corpus`) | "Licensing Information: CC BY 4.0" |

The Common Voice licence was not re-checked in this pass. The checkpoint's own weight licence rests on the Apache-2.0 tag alone, and on top of the base model's unresolved licence.

### 13.4 The safetensors conversion branch (`refs/pr/1`)

| Evidence | What it says |
|---|---|
| Discussion #1 | A pull request, **open, not merged**, created 2023-03-18 by the account `SFconvertbot`: "This is an automated PR created with https://huggingface.co/spaces/safetensors/convert … This new file is equivalent to `pytorch_model.bin` but safe in the sense that no arbitrary code can be put into it." |
| Commit | `ae71c69fe9d7915f59ead525811e2e2b27e925b7`, "Adding `safetensors` variant of this model", author `SFconvertbot`; **parent `af46c2d8…`, the current head of main** |
| Branch files vs main | `config.json`, `vocab.json`, `special_tokens_map.json`, `preprocessor_config.json`, `README.md`, `pytorch_model.bin` and `flax_model.msgpack` have **identical git object IDs** on both branches. Added: `model.safetensors`, **1,262,016,532 B, sha256 `cd27beaeca075a61db1fef13dbdd369a94f5d404cad5046d6818ccf1afabbe8a`**. Changed: `.gitattributes` only |
| Conversion code at the time (`safetensors/convert` Space, `convert.py` at commit `2a91a35…`, 2023-03-17, the last change before the PR) | It loads the pickle on Hugging Face's infrastructure (`torch.load`), saves safetensors, checks the size difference is under 1%, reloads the file and checks **every tensor is exactly equal** (`torch.equal`). It then loads both models through `transformers`, compares the loading reports and shared tensors, runs a forward pass on both and requires matching outputs (`torch.testing.assert_close`) |

**Findings.**
- **Provenance:** the safetensors file was added by Hugging Face's conversion bot, on top of the current main commit, without changing any other file. Its intended equivalence check is documented in the tool's code as it stood the day before.
- **Limits of the evidence:** we cannot prove which exact code version ran for this PR, and the PR was never reviewed or merged by the model's author. The file's integrity can be checked against its published SHA-256 after download, but its equivalence to the pickle was checked only by the bot.
- **Licence:** the conversion does not change the licence question. The weights are the same, so §13.1–§13.3 apply unchanged.

### 13.5 Can the checkpoint be loaded safely?

| Route | Assessment |
|---|---|
| `pytorch_model.bin` without restrictions | **Refused** (user decision, 2026-12-26) |
| `pytorch_model.bin` with `torch.load(weights_only=True)` | A restricted loader that refuses arbitrary objects. Not proposed as the main route. Could serve only as an optional cross-check (below), and only with the user's approval |
| `model.safetensors` from commit `ae71c69…` | **Preferred.** The format stores tensors and a JSON header only; loading it runs no code. Provenance and compatibility are as in §13.4 |

**Proposed loading procedure, for when the runtime install and the download are approved (not done):**
1. Download **only** `model.safetensors`, `config.json`, `vocab.json`, `special_tokens_map.json` and `preprocessor_config.json`, **pinned to commit `ae71c69fe9d7915f59ead525811e2e2b27e925b7`** (not to the branch name, which could move).
2. Check `model.safetensors` against size 1,262,016,532 B and SHA-256 `cd27beae…be8a` before use. A mismatch stops the run.
3. Check `vocab.json` against the vocabulary already embedded in `ml/acoustic/ctc_vocab.py` (51 tokens), and check the tensor names and shapes against `config.json`, for example the output layer must be 51 × 1024.
4. Load with `use_safetensors=True`, so the library cannot fall back to the pickle file.
5. Optional, only if approved: compare every tensor with `pytorch_model.bin` loaded under `weights_only=True`. That would independently repeat the bot's equality check, at the cost of a second 1.26 GB download.

**Still unresolved:** the base and fine-tuned weight licences (§13.1, §13.3) and the BABEL question (§13.2). The base-model weights stay **not approved** (user decision, 2026-12-26).

## 14. S6 parameter proposal (task C)

**Proposals only.** None of these values is final until the user approves it. `D-040` and every approved S6 rule are unchanged: exact match only, `UNCERTAIN` not correct and reported separately, `NEAR` and `UNCERTAIN` separate classes, identical-Ayah points out of the headline, and so on. The examples are synthetic, to show the effect of each value; they are not results.

### 14.1 Q1a: scoring-time schedule

**Proposal: a fixed audio-time grid every 0.5 s,** at *t* = 0.5, 1.0, 1.5 … seconds from the start of each clip, up to the clip's duration. Points that fall in a `PAUSE` interval have no position reference (S6 §2.1).

Why:
- The grid depends only on the audio, not on the model or on the chunk size, so configurations with different chunk sizes are scored on the **same** points. That matters because chunk size is a tunable (S6 §11.1).
- With E0's 0.5-s chunks, every grid point coincides with a chunk end, so no interpolation is needed.

Example (synthetic clip, 3.4 s, four words):

| Interval | 0.00–0.20 | 0.20–0.85 | 0.85–1.60 | 1.60–2.40 | 2.40–3.40 |
|---|---|---|---|---|---|
| Reference | `PAUSE` | w1 | w2 | w3 | w4 |

| Schedule | Points and references | Effect |
|---|---|---|
| **0.5 s grid (proposed)** | 0.5→w1, 1.0→w2, 1.5→w2, 2.0→w3, 2.5→w4, 3.0→w4: 6 points | Weights words by duration: w2 and w4 count twice. Long, elongated words (madd) weigh more. Several points fall soon after a word starts (see Q1b) |
| Word midpoints (alternative) | 0.525→w1, 1.225→w2, 2.0→w3, 2.9→w4: 4 points | Every word counts once, and points sit far from boundaries, so annotation boundary errors matter less. But a midpoint can fall before the next chunk end, so the latest decision may predate the word, and the point depends on annotation |
| 0.25 s grid (alternative) | 13 points, about half of them repeating the same decision | Finer than the tracker updates, so it adds correlated points without new information |

**Also proposed:** report accuracy by position within the word (first half vs second half of each word interval) as a diagnostic. That shows whether errors are lag at word starts or real mistakes.

### 14.2 Q1b: which prediction applies at a scoring point

**Proposal: latency-free (audio-time).** The prediction at *t* is the tracker's output after processing all audio up to the **latest chunk end ≤ *t***, however long the computation took. If no chunk has ended by *t*, the tracker has no decision yet, and the point is classed `NO_SPEECH`.

Why:
- Latency is measured separately under `D-026` (p95 ≤ 2.5 s, end to end). Mixing it into the headline would count delay twice.
- E0 runs offline on a slow CPU (an i5-6300U). Wall-clock scoring would mostly measure this laptop's speed, not the model's tracking.

Example: the chunk ending at audio time 2.0 s finishes processing at wall-clock 3.1 s.

| Rule | Decision used at *t* = 2.0 | Decision used at *t* = 2.5 |
|---|---|---|
| **Latency-free (proposed)** | the 2.0-s chunk's decision | the 2.5-s chunk's decision |
| Displayed at wall-clock time (alternative) | the 1.5-s chunk's decision (the 2.0-s one isn't shown yet) | still the 1.5-s or 2.0-s decision, depending on the backlog |

**Effect to be aware of:** under latency-free scoring, a point shortly after a word starts is scored with a decision that has heard only the start of that word. A tracker that confirms a word only once it is clearly heard will often still show the previous word there, an error of −1. That is real behaviour, not an artefact, and it is why Q15 matters. The by-position diagnostic in §14.1 separates this lag from real errors.

### 14.3 Q2: false-confirmation limits ε and ε₃

**Proposal: ε = 5% on non-ambiguous T1 scoring points, and ε₃ = 2% on T3 off-passage negatives.**

When `REJECTED`, `NO_SPEECH` and `FAILED` are rare, headline accuracy ≈ coverage × (1 − FCR). So ε sets the lowest coverage at which the 85% target is reachable at all:

| ε | Coverage needed for 85% | At 90% coverage, accuracy would be |
|---|---|---|
| 2% | at least 86.7% | 88.2% |
| **5% (proposed)** | **at least 89.5%** | **85.5%** |
| 10% | at least 94.4% | 81.0% |

Why 5%:
- A false confirmation moves the highlight to a wrong word, which a learner sees. 5% means at most 1 confirmation in 20 is wrong.
- It still leaves a realistic coverage range for the 85% target. 2% would force very high coverage before the target becomes reachable.

Why ε₃ = 2%:
- On off-passage audio any confirmation is a safety failure (S6 §7), so the limit is stricter.
- With about 1,750 validation Juz 30 clips as negatives, 2% allows about 35 confirmed negatives and 1% about 17. 1% is the stricter alternative.

**Also proposed (needs approval, as it adds to the selection rule):**
- If **no** configuration meets ε and ε₃, the run reports that plainly, with the full risk-coverage curve and the configuration with the lowest FCR, flagged as **not meeting ε**.
- The limits are not relaxed after seeing results.
- That is likely for E0, an off-the-shelf model.

### 14.4 Q15: near tolerance k

**Proposal: k = 1 word**, measured in passage positions (`passage_word_index`, the S4 convention).

Example: 11 synthetic confirmed-but-wrong points with errors −1 (×6), +1 (×2), −2, +3, −9:

| k | `NEAR` | `WRONG` | Effect |
|---|---|---|---|
| 0 | 0 | 11 | No `NEAR` class at all; lag and real errors are mixed |
| **1 (proposed)** | **8** | **3** | Separates one-word lag (§14.2) from real tracking errors |
| 2 | 9 | 2 | Starts to absorb a skipped word into `NEAR` |

Why 1: under the proposed schedule, the most frequent expected confirmed-but-wrong case is the one-word lag just after a word boundary. k = 1 isolates exactly that. Larger k starts to hide skips.

**Unchanged:** `NEAR` stays **incorrect** for the headline and counts in the FCR (S6 §2.1). k affects only the `NEAR`/`WRONG` split and the within-k error-analysis figure.

**Side effect of measuring in passage positions:** the unvoiced Basmala words occupy positions, so an error across a Surah start can look 4 positions larger than the number of voiced words skipped. Reporting the voiced-word distance alongside is a possible refinement; it is not proposed as the definition.

### 14.5 Summary of the proposal

| Question | Proposed value | Status |
|---|---|---|
| Q1a | fixed 0.5-s audio-time grid from each clip start; `PAUSE` points unscored for position | proposed |
| Q1b | latency-free: the latest chunk end ≤ *t*; no decision yet → `NO_SPEECH` | proposed |
| Q2 | ε = 5%, ε₃ = 2%; report "no configuration meets ε" rather than relax | proposed |
| Q15 | k = 1 word, in passage positions | proposed |

## 15. Storage review (task D)

Checked on 2026-12-26, without downloading anything:

| Check | Result |
|---|---|
| Free space | C: **8.99 GB**; D: **7.17 GB** |
| Physical disks | **one** SATA SSD (238.5 GB). C: (188.2 GB) and D: (50 GB) are partitions of the **same** disk |
| Cloud sync (S7 Q4) | The Desktop folder is `C:\Users\Cv\Desktop` (registry User Shell Folders), **not redirected to OneDrive**. OneDrive is running and syncs `C:\Users\Cv\OneDrive`, which does not contain the project. **The project folder is not cloud-synced** |
| Backups | File History is not configured (no configuration folder; the service is stopped and set to manual). No other backup tool was found running. The validation audio would therefore not be copied into a backup |
| Disk encryption (S7 Q5) | **Not confirmed.** `manage-bde` needs administrator rights. The shell reports a BitLocker protection value of 8 for both partitions, which can't be mapped to a status reliably. To check: run `manage-bde -status C:` from an administrator prompt |
| Version control | `data/raw/` and `data/interim/` are gitignored (checked with `git check-ignore`) |
| Existing Muaalem files | 3.65 GB in 11 shards, plus a 71 MB Hugging Face cache, including the 73.4 MB `.incomplete` partial download |

**Recommendation.**
1. **Destination: `data/raw/muaalem/muaalem-annotated-v3/`** on C:, next to the retained shards: one folder per dataset and revision, as S7 §4.2 proposes.
   - It is gitignored, not cloud-synced and not backed up, so the copies stay on this machine only.
   - D: offers no resilience benefit (same physical disk), has less free space, and would split the storage manifest across two places.
2. **Space check before download** (S7 §8.3 item 4): the three shards are estimated at 0.8–1.1 GB (the retained Juz 30 shards are 260–363 MB each). After the download, C: would have about 7.9 GB free.
   - The later model files (about 1.3 GB) and a CPU-only PyTorch and `transformers` install (a few GB, not measured) would bring that down to roughly 3–5 GB.
   - That is workable but tight. The S7 shard-by-shard mode stays the fallback.
3. **Download hygiene:**
   - download to a temporary name, and verify each shard against the SHA-256 that Hugging Face publishes for that revision (`8e3fe50e…`), before renaming;
   - record path, size, SHA-256 and revision in the storage manifest (D-S7-2);
   - delete partial files on failure.
4. **Clean up the stale partial download** (`.cache/huggingface/download/moshaf_5.0/…incomplete`, 73.4 MB) under the S7 deletion procedure. It is unusable and holds audio bytes. Deleting it needs the user's approval.
5. **Test-reciter shards** (1.0, 5.0, 8.0, 24.0) stay where they are. Holding them is now covered by `D-043`, but they must not be read for smoke tests or tuning (`D-043` (3)). The E0 runner's clip loader should refuse test-reciter clips unless a frozen test run is registered.
6. **Encryption:** confirm the BitLocker status. Not required for public dataset audio, but S7 §8.1 requires encryption at rest before any participant audio.

**Before the download, the user needs to approve:**
- the S7 plan as `D-042` (at least D-S7-2, D-S7-3, D-S7-5 and D-S7-7);
- this destination;
- the specific download of the three shards.

## 16. Status, remaining blockers and approvals (2026-12-26)

| Item | Status |
|---|---|
| Muaalem research use (P-R) | **Granted, user-reported** (`D-043`) |
| Muaalem training (P-T), redistribution (P-D), commercial (P-C) | **Not granted** (`D-025`, `D-029`) |
| Training-reciter smoke tests | **Approved** (`D-043` (3)); need the ML runtime and a model first |
| Validation shards (4.0, 12.0, 27.0) | **Approved to prepare; download awaiting storage approval** (§15) |
| Vocabulary mapping, runner, S6 statistics | **Implemented; tested synthetically** (§8, §11) |
| Small letters: `FLOOR` only | **Approved** (`D-043` (6)) |
| Uthmani spelling limitation | **Accepted**; reported separately (`D-043` (6)) |
| Base-model and checkpoint weight licence | **Unresolved** (§13.1, §13.3); weights **not approved** |
| BABEL terms | **Undetermined** from available sources (§13.2) |
| Safe loading | **safetensors at commit `ae71c69…` preferred**; unrestricted pickle refused (§13.5) |
| Manual annotation | **Protocol proposed** (`docs/E0_MANUAL_ANNOTATION_PROTOCOL.md`); not started |
| S6 Q1a, Q1b, Q2, Q15 | **Values proposed** (§14); not final |
| ML runtime | **Not installed** (user decision) |

**Remaining approvals before E0 can run:**
1. **Weight licence:** accept the evidence in §13.1–§13.3 for non-commercial research inference, or require more (for example a written answer from Meta, or a model with an explicit weight licence).
2. **Safe-loading route:** the safetensors procedure in §13.5, and whether to run the optional pickle cross-check.
3. **Storage:** `D-042` (the S7 plan), the destination in §15, and then the download of the three validation shards.
4. **Annotation:** decisions A-1 to A-7 in the annotation protocol, including the tool install, the temporary WAV export and the annotators.
5. **S6 values:** Q1a, Q1b, Q2 and Q15, as proposed in §14 or changed.
6. **Runtime install:** CPU-only PyTorch, `transformers` and `safetensors`, with their licences recorded.
7. **Model register entry for C1.** It can be written once item 1 is decided.

Until all of these are settled, E0 stays BLOCKED, and no accuracy claim is made.

---

## Update 2026-12-26 (2): audio-independent E0 tasks E0-1 to E0-5 implemented

The user approved this batch on 2026-12-26: E0-1, E0-2, the annotation tooling, the run-record format, a draft register entry for C1, a model-loader interface tested only with a stand-in, and a local MLflow design. None of it reads audio, loads weights, installs a package or runs inference. **E0 remains BLOCKED** (§16), and no accuracy claim is made.

### 17. What was built

| Task | Module | What it does | Open values it refuses to choose |
|---|---|---|---|
| E0-1 | `ml/acoustic/scoring_points.py` | S6 §2.1 / §4.1 outcome classes at scoring points; the S6 §3.2 rates; `D-027` violation count | schedule (Q1a), prediction timing (Q1b) and near tolerance k (Q15) are **required arguments**. With k = `None`, non-exact confirmations are one class, `CONFIRMED_NOT_EXACT` (S6 §2.1) |
| E0-2 | `ml/acoustic/run_guard.py`, wired into `e0_runner.py` | Every run declares a purpose; each clip is checked before its samples are read. Test reciters (1, 5, 8, 24) are refused for every purpose except `FROZEN_TEST`, which needs a `TestRunAuthorization` built from a hash already registered in the S6 §11.4 test-run log, and opens one run only | — |
| E0-3 | `ml/acoustic/annotation.py` | Label-record validator (protocol §6.4), reference-file loader (refuses the whole file on any problem; records its SHA-256), annotator agreement (§7.2), seeded stratified selection (§4) | resolution, minimum pause, duration tolerance, quotas, overlap sizes, the timing cut-off and acceptance levels are **required arguments** (A-1, A-5, A-7 open) |
| E0-4 | `ml/acoustic/experiment_record.py` | JSON run record with a digest; refuses mislabelled records (rules below); never overwrites | — |
| E0-5 (interface) | `ml/acoustic/model_loader.py` | `ModelSource` register entry, `CtcModelLoader` protocol, synthetic stand-in loader, and a real Wav2Vec2-CTC loader that **can't run**: the C1 entry is `PENDING` and the runtime isn't installed | — |
| G11 design | `docs/MLFLOW_TRACKING_DESIGN.md` | Local-only MLflow as a mirror of the JSON records; `D-009` left open | tracker choice (T-1) and install (T-2) |

**How synthetic results are kept from passing as real evaluation:**
- a synthetic run accepts only reciter labels starting `synthetic-`, never a manifest reciter number. Real-data runs refuse synthetic labels;
- the stand-in loader builds only `SYNTHETIC` sources, and its models report `ProviderKind.SCRIPTED`;
- a run record with a stand-in model can only be a `SYNTHETIC_LOGIC_TEST` record, and every record carries its purpose label in its JSON;
- a record may state `MET` / `NOT_MET` for the 85% target only as a `FROZEN_TEST` run scored against a manual annotation set, with its scoring parameters. The `D-026` statement additionally needs end-to-end latency to have been measured. The offline runner never measures that, so its records always say `NOT_EVALUATED`;
- only validation diagnostics may be marked as used for tuning. Training-reciter diagnostics (`D-043` (3)) never can.

**One change to existing E0 code:** `e0_runner.py` now takes an optional `guard` and checks each clip before reading its samples. Records gained a `purpose` field. Without a guard the runner accepts synthetic clips only. Two existing runner tests used manifest reciter numbers (4 and 1) for synthetic clips; they now use `synthetic-r1`, which the stricter rule requires. No assertion was removed. The model-vocabulary mapping (`ctc_vocab.py`), `protocol_stats.py`, S1–S6 code, the A4 tracker and the live application are unchanged.

**Assumption to confirm (annotation format).** The protocol's §9.1 example doesn't show how a `MERGED` boundary is stored. The code reads it as `"merged_with_next": true` on the earlier word's interval.

### 18. Draft model-register entry C1 (pending G1 and G2)

For the design doc's §3.5 register. **Not added there yet**: its status depends on G1. The same values are pinned in code as `JONATASGROSMAN_XLSR53_AR_SAFETENSORS`, with status `PENDING`, so the loader refuses it.

| Field | Value |
|---|---|
| ID | C1 (provisional E0 candidate) |
| Model | `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` |
| Base model | `facebook/wav2vec2-large-xlsr-53` (pretraining data: MLS, Common Voice, BABEL) |
| Fine-tuning data (author's card) | Common Voice Arabic, Arabic Speech Corpus (CC BY 4.0) |
| Pinned revision | `ae71c69fe9d7915f59ead525811e2e2b27e925b7` (`refs/pr/1`, unmerged safetensors conversion; parent `af46c2d8…`) |
| Weight file | `model.safetensors`, 1,262,016,532 bytes, SHA-256 `cd27beaeca075a61db1fef13dbdd369a94f5d404cad5046d6818ccf1afabbe8a` |
| Pickle weights | `pytorch_model.bin` at `af46c2d8…`: **not to be loaded** (user decision, 2026-12-26) |
| Vocabulary | 51 tokens, `jonatasgrosman-xlsr53-ar@af46c2d8`; `<pad>` is the blank, `|` the delimiter. `vocab.json` is unchanged in `ae71c69` |
| Output | CTC log-probabilities, 20 ms frames, 16 kHz mono input |
| Displayed licence | `apache-2.0` metadata tag; **no licence file** in either repository |
| Weight licence | **UNRESOLVED** (§13.1, §13.3) |
| BABEL terms | **Undetermined** (§13.2) |
| Uses (D-029 terms) | Research inference: **pending G1**. Fine-tuning: not proposed. Redistribution: no. Commercial: no |
| Author's reported figures | Common Voice Arabic test: WER 39.59%, CER 18.18% (the author's, not ours; not Quran recitation) |
| Status | **PENDING G1, G2.** Download needs G9, runtime G8 |
| Known limitations | Not Quran-specific; standard Arabic spelling vs. Uthmani; small letters ۥ ۦ ۧ ۨ absent from the vocabulary (`FLOOR`, `D-043` (6)) |

When G1 and G2 are approved: set the status to `APPROVED_FOR_RESEARCH_INFERENCE` with the approval reference, in both the register and `model_loader.py`, in one change.

### 19. Tests (2026-12-26)

| Suite | Result |
|---|---|
| New: `test_acoustic_run_guard.py` | 34 passed |
| New: `test_acoustic_scoring_points.py` (includes S6 worked example A and all six `D-027` pairs) | 25 passed |
| New: `test_acoustic_annotation.py` | 44 passed |
| New: `test_acoustic_model_loader.py` | 20 passed |
| New: `test_acoustic_experiment_record.py` | 23 passed |
| Existing: `test_acoustic_e0_runner.py` | 8 passed |
| Full Python suite | **1,375 passed, 43 skipped**. All 43 skips are the A11 PostgreSQL integration tests: the database container wasn't running during this run. Nothing in this batch touches A11 |
| Frontend (`npm test`) | 311 passed, 0 failed; `tsc --noEmit` clean |
| Ruff (`ml`, `backend`) | clean |
| Black | the new and changed files are clean; the 4 frozen files are flagged as before and left untouched |
| Protected hashes | Tanzil (both copies), split manifest, `segments.jsonl`, `quarantine.jsonl` and both summaries: unchanged |

All of these are synthetic logic checks. They say nothing about any model's accuracy.

### 20. Remaining limitations

1. *(Resolved 2026-12-26, §21.)* **Training-reciter diagnostics can't run through the runner yet.** S4's `DataKind` has only `SYNTHETIC`, `VALIDATION` and `TEST`. The runner refuses `TRAINING_RECITER_DIAGNOSTIC` rather than borrow a wrong kind. Fixing this needs either an additive `DataKind` member in S4 `metrics.py` (frozen code, so it needs approval) or a runner-level label. Needed before E0-7.
2. **The real loader is untested against real weights** and can't be until G1, G2, G8 and G9. Feature normalisation, the CPU path and the output shape are unverified.
3. *(Resolved 2026-12-26, §22.)* **The test authorization is single-use within one process.** Across processes, a second run of the same configuration is prevented by the test-run log's one-registration-per-hash rule and by procedure, not by this code.
4. **Display-time scoring** (Q1b, option B) needs display timestamps. The offline runner doesn't produce them.
5. **`CORRECT_ABSTENTION_INCOMPLETE` can't occur yet.** The tracker doesn't expose candidate positions, so every identical-Ayah abstention counts as complete.
6. **The selection generator has only run on synthetic metadata.** Running it on the real manifest waits for A-1.
7. **Not built yet (later E0 work):** T2 boundary scoring and false moves, T3, grouping by category, latency backlog tests, calibration.

---

## Update 2026-12-26 (3): E0 readiness fixes

Audio-independent fixes to three items from §20, made at the user's request. No audio, weights, installs, inference, training or live-app wiring. **E0 remains BLOCKED** on the gates in §16.

### 21. Training-reciter smoke tests (§20 item 1)

**Approach:** S4's frozen `metrics.py` is **not changed**, and no S4 data kind is added. A training-reciter smoke test has its own explicit classification and, deliberately, **no** S4 data kind:

| Piece | Behaviour |
|---|---|
| Purpose | `RunPurpose.TRAINING_RECITER_DIAGNOSTIC` (the "training smoke" purpose), label "Training-reciter diagnostics (D-043)…" |
| Runner | `E0Runner(..., data_kind=None, guard=ClipAccessGuard(TRAINING_RECITER_DIAGNOSTIC))`. Any S4 data kind with this guard is refused, so a smoke run can never be labelled `SYNTHETIC`, `VALIDATION` or `TEST`. Training reciters only |
| Records | `E0ClipRecord.data_kind is None`, `purpose` set |
| Report | `ml/acoustic/training_smoke.py`: `TrainingSmokeReport` with pipeline-health figures only: clips, audio time, offline real-time factor, chunks with a confirmed position, failed chunks, and a letter error rate against the **dataset text**, labelled diagnostic. It has **no** accuracy, coverage or false-confirmation figure, and states that it is not evidence of generalisation or final performance |
| Headline | `scoring_points.summarise`, S4 `position_tracking_quality` / `unit_error_rate` and S6 `grouped_rate` all require a `DataKind`, so they refuse smoke records by type. `experiment_record.require_headline_input` accepts only a `FROZEN_TEST` record with a manual annotation set and scoring parameters |
| Tuning | `experiment_record.require_tuning_inputs` accepts only `VALIDATION_DIAGNOSTIC` records. Any tuning or selection code must call it. A training record can't be marked `used_for_tuning` |
| Frozen test | A `FROZEN_TEST` record must use the test split and the `TEST` kind, and the guard refuses training reciters in a test run |

### 22. Cross-process test-run authorization (§20 item 3)

**Problem found:**
- the one-run limit lived in one guard object, so a second process could open a second run with an authorization of its own;
- the S6 §11.4 log was a plain JSON read-modify-write, so two processes registering at once could both register one hash, or lose each other's entries.

**Fix (standard library only, smallest safe mechanism):** atomic exclusive file creation (`os.open` with `O_CREAT | O_EXCL`; `CREATE_NEW` on Windows), in `ml/acoustic/file_lock.py`.
- **Consumption:** opening a `FROZEN_TEST` run atomically creates a permanent marker, `<log>.consumed/<config_hash>.json`. It records the time, who authorized the run, the approval reference and the process ID. Exactly one process can create it. Every other attempt, in any process, is refused, and so is building a new authorization for a consumed hash.
- **Registration:** `TestRunLog.register` now holds an exclusive lock file (`<log>.lock`) around its read-modify-write, and writes by atomic replacement. Reads take the lock too.
- **Stale locks** left by a crashed process are **never broken automatically**. Acquisition times out with a message naming the file, and a person deletes it after checking that no run is active.
- **Windows detail found by the tests:** while one process deletes the lock file, another process's exclusive create gets "access denied" rather than "exists". The lock treats that as "still held" and retries. The permanent marker never does this: any error other than "exists" is raised.
- **Unchanged:** the run must still be registered, approved (`authorized_by`, `approval_ref`) and explicitly authorized, and the one-run limit still holds. The log's JSON format is unchanged.
- **Remaining limit:** exclusive creation is atomic on local NTFS and POSIX disks, not guaranteed on network shares or cloud-synced folders. The project folder is local and outside OneDrive. The log and markers must stay on a local disk.

### 23. The `MERGED` annotation format: **not confirmed** (decision A-8 needed)

What the protocol says:
- §5.2: at idgham or iqlab across a word boundary, "the word pair is flagged `MERGED`";
- §5.2 and §7.2: `MERGED` boundaries are kept and reported, and agreement is measured with and without them.

What it doesn't say:
- the §9.1 record format has only a clip-level `flags` list;
- the §5.5 clip flags (`TEXT_MISMATCH`, `REPEAT_IN_CLIP`, `UNCLEAR_AUDIO`, `CUT_WORD`) don't include `MERGED`;
- no field marks a single boundary.

So `"merged_with_next": true` on the earlier word's interval matches the **meaning** (it marks exactly one word-to-word boundary) but is **not part of the documented schema**. It was an assumption of E0-3. **It is not confirmed, and it isn't recorded as a decision.** The code is unchanged: the validator still accepts the field, and the existing tests exercise it. Before annotation starts, the user needs to choose one of:

| Option | Form | Effect |
|---|---|---|
| (a) | interval field `"merged_with_next": true` on the earlier word (what the code reads now) | no code change; §9.1 gains the field |
| (b) | clip flag entries naming the pair, e.g. `"MERGED:89:1:2/89:1:3"` | validator and loader change; flags stop being a fixed set |
| (c) | a separate list `"merged_boundaries": [["89:1:2", "89:1:3"]]` | validator and loader change; keeps flags clip-level |

**Recommendation: (a)**. It ties the flag to one boundary time, which is what the §7.2 "without `MERGED`" agreement needs, and it needs no code change. This would be a new protocol decision, A-8 (proposed here; the protocol's §11 is unchanged until it is decided).

### 24. Limitations kept, deliberately not worked around

- **Display-time scoring** (S6 Q1b, option B) stays unavailable until real display timestamps exist. The offline runner produces audio times only, and the classifier refuses `DISPLAY_TIME` without them.
- **`CORRECT_ABSTENTION_INCOMPLETE`** stays unavailable until the tracker exposes candidate positions. The A4 tracker is unchanged, so every identical-Ayah abstention counts as complete.
- The other §20 items (2, 6, 7) are unchanged. Item 2: the real loader is untested against real weights. Item 6: the selection has run on synthetic metadata only. Item 7: T2, T3, grouping, backlog test and calibration aren't built.

### 25. Tests (2026-12-26, update 3)

| Suite | Result |
|---|---|
| New: `test_acoustic_training_smoke.py` | 13 passed |
| New: `test_acoustic_test_run_concurrency.py`, with real `spawn` processes and threads racing for one authorization and one registration | 10 passed; then 5 further runs in a row, all passing (after the Windows fix in §22) |
| Changed: `test_acoustic_run_guard.py` | the test asserting training runs are refused now asserts they run only with `data_kind=None`; 34 passed |
| `test_acoustic_protocol_stats.py` (test-run log now locked) | passed unchanged |
| Full Python suite | **1,398 passed, 43 skipped**. All 43 skips are the A11 PostgreSQL integration tests (database not running) |
| Frontend | 311 passed; `tsc` clean |
| Ruff | clean. Black: new and changed files clean; the 4 frozen files flagged as before, untouched |

---

## Update 2026-12-26 (4): decision A-8 approved

The user approved **option (a)** of §23: a `MERGED` boundary is stored as `"merged_with_next": true` on the earlier word's interval, meaning that the earlier word is merged with the following word. It is recorded as **A-8** in `docs/DECISIONS.md`, and in the annotation protocol (§9.1, §11). Scope: the annotation format and its interpretation only. The canonical Quran text, word IDs and boundary rules are unchanged. No code behaviour changed: the validator already enforced this form, and only `ml/acoustic/annotation.py`'s module docstring was updated to cite A-8 instead of calling it an assumption.

**E0 status:**

| Item | Status |
|---|---|
| Audio-independent implementation | **Complete** |
| A-8 | **Approved** |
| Real E0 evaluation | **BLOCKED** on G1–G9 (unchanged). G7 still needs A-1 to A-7 |

A-8 authorises no audio access, model download, installation or inference.

---

## Update 2026-12-26 (5): readiness audit and evaluation assembly

- **Audit:** `docs/E0_EXECUTION_AND_ROADMAP.md` has the consolidated G1–G9 / A-1–A-8 table, the blockers, the 12-step execution sequence and the E0–E4 roadmap.
- **New code:** `ml/acoustic/e0_evaluation.py`, with 15 tests:
  - T1 clip-end scoring, labelled dataset reference and never compared with the 85% target;
  - T3 off-passage outcomes;
  - the `D-027` per-pair table (all six Juz 30 pairs, empty rows included);
  - the full position-distance distribution;
  - corpus-level CER/LER/WER, labelled diagnostic;
  - the S6 §12 report, in section order, with target verdicts taken only from the checked run record.
- **Changed:** `scoring_points.py` gained `classify_decision` and a read-only `identical_index`, with no behaviour change.
- **Retained shards:** the local Juz 30 shards include training Mushafs 0.0, 2.1, 6.0, 7.0, 11.0, 19.0 and 25.0 (usable for smoke tests under `D-043` (3) after G1, G2, G8 and G9), and test Mushafs 1.0, 5.0, 8.0 and 24.0, which must not be opened before a registered frozen test run.
- **Still not built, deliberately:** T2 streams (S6 Q4), the backlog test (Q7), calibration, and the audio-loading clip source (after G4).

## Update 2026-12-26 (6): G1, G2, G3 and G6 approved

The user approved G1, G2, G3 and G6 as recommended. Recorded in `docs/DECISIONS.md`:

| Gate | Decision | What it settles |
|---|---|---|
| G3 | `D-042` | The S7 plan, D-S7-1 to D-S7-9; destination `data/raw/muaalem/muaalem-annotated-v3/` on C:; download hygiene (§15) |
| G1, G2 | `D-044` | C1 accepted for **non-commercial research inference only**, licence gaps kept on record (§13.1–§13.3); `model.safetensors` at `ae71c69…` only, checksum-verified, pickle refused, no pickle cross-check (§13.5) |
| G6 | `D-045` | Q1a 0.5-s grid from clip start, `PAUSE` unscored; Q1b latency-free; Q2 ε = 5%, ε₃ = 2%, never relaxed; Q15 k = 1 word. A-7 is settled by Q1a (§14.5) |

**Code change.** The C1 entry in `ml/acoustic/model_loader.py` is now `APPROVED_FOR_RESEARCH_INFERENCE` with `approval_ref="D-044"`. The same entry is in the design doc's §3.5 register (execution step 6). A load still needs the pinned files on disk, which needs G9, and the runtime, which needs G8. The real loader now also checks the CTC output-layer shape (vocabulary size × hidden size; 51 × 1024 for C1).

**The §18 draft is superseded** where it says PENDING; its other values are unchanged.

**Still open:** G4 (validation download), G5 (stale partial file), G8 (runtime), G9 (model download), A-1 to A-6 (A-4: who acts as `ANN-1`, `ANN-2` and `ADJ`), and the E0→E1 rule. **None of these approvals downloads, installs, accesses audio or runs inference.** E0 is not complete: no real evaluation has run.

## Update 2026-12-26 (7): annotation, storage and parameter preparation

Done without audio, weights or installs (details in `docs/E0_EXECUTION_AND_ROADMAP.md` §7):
- **A-1 to A-6 reviewed** against `D-042`, `D-044` and `D-045` (`docs/E0_ANNOTATION_WORKFLOW.md` §1).
  - A-1, A-2, A-3, A-5 and A-6 can be decided without naming annotators; only A-4 needs people.
  - Two values the protocol left implicit are proposed under A-1: a duration tolerance of 10 ms, and a 6 / 5 / 5 split of the duration tertiles.
- **Annotation workflow prepared** (`ml/acoustic/annotation_workflow.py`): clip sheets from the frozen text, Praat and Audacity converters, and `convert` / `check` / `agree` commands, with templates. No selection was made from real data.
- **C1 entry verified against `D-044`** by a test. The loader also checks the output-layer shape now.
- **`D-045` values in one place** (`ml/acoustic/e0_parameters.py`), tested against the decision row, with no hidden defaults. The S6 §11.2 selection rule is implemented and never relaxes ε.
- **G4 procedure implemented** (`ml/data/audio_storage.py`): temporary name, size and SHA-256 check, atomic install, storage manifest, cleanup on every exit, deletion log. Tested with synthetic bytes only.
- **New items for your decision:** R-1 (keep the validation shards through E0/E1 validation) and S-1 (how the 11 existing shards enter the storage manifest).

E0 status unchanged: **real evaluation not performed.**

## Update 2026-12-26 (8): annotation method and storage decisions approved

- **Recorded:** `D-046` (A-1, A-2 Praat, A-3, A-5, A-6) and `D-047` (R-1 retention; S-1 published-hash manifest entries).
- **Done:**
  - the 120-clip validation selection and clip sheets, from metadata only;
  - the storage manifest for the 13 dataset files on disk;
  - `.gitignore` for annotations.
- **E0 now waits on:** G4, G8 and G9, and A-4 for the headline only. **No real evaluation has run.**

## Update 2026-12-27 (9): G4, G8, G9 done; smoke test and validation diagnostics run

**Status: E0 validation diagnostics performed. E0 is NOT complete:** the headline (manual references, A-4) and the E0 report and E1 decision (step 12) remain. Nothing here is compared with the 85% target or `D-026`.

### 26. Setup (`D-048`)
- **G4:** validation shards `moshaf_4.0/train-00006-of-00007`, `moshaf_12.0/train-00007-of-00008` and `moshaf_27.0/train-00006-of-00007` downloaded, SHA-256 verified, entered in the storage manifest. They hold all 584 / 574 / 592 Juz 30 clips of the three validation reciters; Al-Fatiha is not in them.
- **G8:** torch 2.9.1+cpu (BSD-3-Clause), transformers 5.27.1 (Apache-2.0), safetensors 0.8.0 (Apache-2.0), tokenizers 0.23.3 (Apache-2.0) and their dependencies; no CUDA packages. Full Python suite after the install: 1,476 passed, 44 skipped (43 PostgreSQL tests without Docker; 1 "runtime missing" test now skipped as expected).
- **G9:** `model.safetensors`, `config.json`, `vocab.json`, `special_tokens_map.json`, `preprocessor_config.json` at commit `ae71c69…` into `weights/jonatasgrosman-xlsr53-ar/ae71c69…/` (gitignored), with `DOWNLOAD_RECORD.json`. Size 1,262,016,532 B and SHA-256 `cd27beae…` match `D-044`; no pickle or Flax file. `TransformersCtcLoader` loads it on CPU in about 15 s; output layer 51 × 1024; 20 ms frames.
- **New code:** `ml/data/muaalem_audio.py` (F-10 shard reader: the guard checks the reciter before a file is opened, size and SHA-256 against the storage manifest, metadata columns only for the index, in-memory decoding, 16 kHz mono enforced; 12 tests) and `ml/acoustic/e0_execute.py` (smoke and validation runs, run records, per-clip outcome file; 3 tests). `score_clip_end` gained the required `retained_highlight` argument (`D-049`; 4 tests).

### 27. Smoke test (roadmap step 9; training reciters; `D-043` (3))
Run `e0-smoke-20261226T170952Z` (a 7-clip trial, `e0-smoke-20261226T170551Z`, ran first). 35 clips (5 per training Mushaf 0.0, 2.1, 6.0, 7.0, 11.0, 19.0, 25.0), 201 s of audio: no failed chunks, no non-finite outputs, no length mismatches; model real-time factor 0.433; letter error rate against dataset text 14.6% (diagnostic). **Pass:** the pipeline runs end to end. Not evidence of accuracy or generalisation.

### 28. Validation diagnostics (roadmap steps 10–11, without the headline)
Run `e0-validation-20261227T064303Z` (`reports/e0/`, gitignored; record, report and per-clip file). Earlier small trial runs (`…T171142Z`, `…T175036Z`) are code checks only. Default, untuned aligner and tracker; `D-045` parameters; `D-049` clip-end rule.

- **Data:** 1,750 validation clips (reciters 4, 12, 27), each run in Surah mode and Juz 30 mode, plus 1,750 T3 negatives; 21 Al-Fatiha clips excluded (no local audio). 0 non-finite outputs, 0 length mismatches, 0 failed chunks.
- **T1 clip-end, Surah mode (dataset reference, `D-049`):** 1,726 scored points. Exact 42.2%, coverage 60.3%, confirmed-only 69.9%, uncertain 16.6%, no decision 23.1%, confirmed-not-exact 30.1% of confirmations (205 one word off, 108 further). Juz 30 mode: exact 41.4%, coverage 57.7%, confirmed-only 71.7%.
- **Literal S6 §2.2 reading** (final output only), for comparison: exact 9.2%, coverage 11.3%.
- **Error direction:** every retained-highlight miss is *behind* the clip's last word (1 word: 285, 2: 120, 3 or more: 56), never ahead. During the clips, 3,276 of 3,282 confirmed chunks (99.8%) fell inside the clip's own word range.
- **`D-027`: PASS, 0 violations** in both modes. The whole-clip check also found 0 identical-Ayah clips with any confirmation inside their pair. Correct-abstention rates are low (17–83% per pair) because many identical clips end with no decision; that is not a violation.
- **T3 off-passage:** 23 false confirmations in 1,750 negatives (1.3%), 0 failures.
- **Recognition (diagnostic):** CER 12.7%, LER 12.7%, WER 48.4%, exact words 55.9%.
- **Timing (offline, CPU, not `D-026`):** model real-time factor 0.469 over 10,655 s; model per clip p50 2.4 s, p95 5.6 s; mapping, aligner and tracker per 500 ms chunk p50 27.7 ms, p95 51.6 ms.
- **By reciter (clip-end exact):** 12: 47.0%, 27: 43.1%, 4: 34.8%. Weakest Surahs include 91 (13.3%, n = 45) and 101 (18.2%, n = 33).

### 29. What this shows, and what it doesn't
- The pipeline works on real recitation, keeps `D-027` safety, and rarely confirms off-passage audio.
- The main weakness is **lag**: the highlight is often one or two words behind at the end of an Ayah, or not yet confirmed. The confirmed-not-exact share (30.1%) is far above `D-045`'s ε = 5%, but ε applies to the manual-reference headline points, which aren't scored yet.
- These figures use dataset clip ranges and one point per clip. They are **not** the D-040 headline and are never compared with 85%.
- **Caveat:** the grouped tables (section 7 of the report) count the 24 identical-Ayah clips as not exact, because they can never be exact; read them as rates over all clips.
- **Remaining for E0:** A-4 annotation, then the headline at the `D-045` points with `select_operating_point`, then the E0 report and the E0→E1 decision.

## Update 2026-12-27 (10): provisional tuning (`D-050`)

Run `e0-tuning-20261227T093458Z` (`ml/acoustic/e0_tune.py`; a 3-clips-per-reciter trial, `e0-tuning-20261227T080112Z`, was a code check only). **Provisional:** ranked on the dataset reference (T1 clip-end under `D-049`, and T3); to be re-selected on the manual-reference headline after A-4.

- **Data:** tuning set A and check set B, 100 ordinary clips per validation reciter each, disjoint; the 120 annotation-selection clips held out; 24 Surah-mode and 36 Juz 30-mode identical-Ayah clips as the `D-027` veto (clip end and whole clip). Model outputs for 636 clips, computed once (28 min).
- **Grid (24):** tracker `min_score` 2.0 / 1.5 / 1.0, `min_margin` 1.0 / 0.5, `jump_min_score` 3.0 / 2.0; aligner `word_match_credit` 0.5 / 1.0.
- **Selection (S6 §11.2, `D-045`):** **no configuration meets ε.** All 24 have 0 `D-027` violations; all 24 have clip-end FCR far above 5% (lowest 31.9% on set A). The limits were not relaxed. The lowest-FCR fallback (`min_margin` 0.5, `jump_min_score` 2.0) performs exactly like the defaults on set B.
- **What the grid shows:**
  - `min_score` is the only strong lever. At 1.5: set A exact 45.0% (defaults 43.0%), coverage 66.3% (63.7%), T3 0.7% (0.7%). On set B: exact 49.3% (46.3%), coverage 64.3% (60.7%), confirmed-only 76.7% (76.4%), FCR 23.3% (23.6%), T3 1.3% (1.3%). A small, consistent gain at no measured safety cost.
  - At 1.0, set A exact rises to 50.7% and coverage to 79.7%, but T3 false confirmations jump to about 20% (ε₃ = 2%). Unsafe.
  - `jump_min_score` changed nothing; `min_margin` changed little; `word_match_credit` 1.0 was worse in every combination.
  - `D-027` held in every configuration, including the loosest (the repeat margin stays 2.0).
- **Conclusion:** threshold tuning cannot remove the lag that dominates the clip-end FCR. The highlight is behind because confirmation needs evidence the model gives late or weakly, so the next lever is the acoustic model (E1) or the tracker's confirmation design, not these thresholds. **No operating point is adopted:** the defaults stay in the code. `min_score` 1.5 (with `min_margin` 0.5) is the leading candidate to carry into the headline re-selection.
- Nothing here is compared with the 85% target or `D-026`. **E0 is not complete.**

### 30. Review of the tuning run (2026-12-27)

**All 24 configurations, set A** (300 clips; 100 per validation reciter). Set B (300 different clips) was run for the defaults, the lowest-FCR fallback and `min_score` 1.5, as in update (10).

| config (`min_score`-`min_margin`-`jump_min_score`-`word_match_credit`) | exact | coverage | conf.-only | clip-end FCR | T3 FCR | `D-027` |
|---|---|---|---|---|---|---|
| t1-0.5-3-0.5 | 50.7% | 79.7% | 63.6% | 36.4% | 20.0% | 0 |
| t1-0.5-2-0.5 | 50.7% | 79.7% | 63.6% | 36.4% | 20.0% | 0 |
| t1-1-3-0.5 | 50.3% | 79.7% | 63.2% | 36.8% | 19.0% | 0 |
| t1-1-2-0.5 | 50.3% | 79.7% | 63.2% | 36.8% | 19.0% | 0 |
| t1.5-0.5-3-0.5 | 45.0% | 66.3% | 67.8% | 32.2% | 0.7% | 0 |
| t1.5-0.5-2-0.5 | 45.0% | 66.3% | 67.8% | 32.2% | 0.7% | 0 |
| t1.5-1-3-0.5 | 44.7% | 66.3% | 67.3% | 32.7% | 0.7% | 0 |
| t1.5-1-2-0.5 | 44.7% | 66.3% | 67.3% | 32.7% | 0.7% | 0 |
| t2-0.5-3-0.5 | 43.3% | 63.7% | 68.1% | 31.9% | 0.7% | 0 |
| t2-0.5-2-0.5 | 43.3% | 63.7% | 68.1% | 31.9% | 0.7% | 0 |
| t2-1-3-0.5 (defaults) | 43.0% | 63.7% | 67.5% | 32.5% | 0.7% | 0 |
| t2-1-2-0.5 | 43.0% | 63.7% | 67.5% | 32.5% | 0.7% | 0 |
| t1-1-3-1 | 40.3% | 76.0% | 53.1% | 46.9% | 19.3% | 0 |
| t1-1-2-1 | 40.3% | 76.0% | 53.1% | 46.9% | 19.3% | 0 |
| t1-0.5-3-1 | 40.3% | 76.0% | 53.1% | 46.9% | 20.3% | 0 |
| t1-0.5-2-1 | 40.3% | 76.0% | 53.1% | 46.9% | 20.3% | 0 |
| t1.5-1-3-1 | 35.0% | 60.3% | 58.0% | 42.0% | 0.7% | 0 |
| t1.5-1-2-1 | 35.0% | 60.3% | 58.0% | 42.0% | 0.7% | 0 |
| t1.5-0.5-3-1 | 35.0% | 60.3% | 58.0% | 42.0% | 0.7% | 0 |
| t1.5-0.5-2-1 | 35.0% | 60.3% | 58.0% | 42.0% | 0.7% | 0 |
| t2-1-3-1 | 34.7% | 59.0% | 58.8% | 41.2% | 0.7% | 0 |
| t2-1-2-1 | 34.7% | 59.0% | 58.8% | 41.2% | 0.7% | 0 |
| t2-0.5-3-1 | 34.7% | 59.0% | 58.8% | 41.2% | 0.7% | 0 |
| t2-0.5-2-1 | 34.7% | 59.0% | 58.8% | 41.2% | 0.7% | 0 |

**Checks made (no new run):**
- Sets rebuilt from metadata with the run's seed: A and B 300 clips each, no overlap, no clip from the 120-clip selection, reciters 4, 12 and 27 only (validation). The record's clip count is 600.
- **Qualification of "the 120 clips were excluded":** they were excluded from *ranking*. The 36 identical-Ayah clips of the selection (24 in Surah mode, 36 runs in Juz 30 mode) were used **only as the `D-027` veto**, as `D-050` (3) allows; no configuration was vetoed. The 120 clips are not yet annotated.
- 0 `D-027` violations in every configuration; every configuration fails ε = 5% (lowest clip-end FCR 31.9%); ε₃ = 2% was applied as approved and never relaxed (`select_operating_point`, `D045_FCR_LIMITS`).
- The rule selected nothing, so the code defaults stay active. `min_score` 1.5 is a **candidate only**, to be re-tested on the manual headline; it is not approved and not applied.
- No figure was compared with the 85% target.

**Defect found (labelling, not ranking):** the run record's `metrics.selected` holds the lowest-FCR **fallback** (`t2-0.5-2-0.5`), although `meets_limits` is `false` and nothing was selected; the report line reads "selected (or lowest-FCR fallback)". The selection outcome itself (`selection`, `meets_limits`) is correct. **Fix (proposed, then applied 2026-12-27 at the user's request):** in `ml/acoustic/e0_tune.py`, write `"selected": None` when `meets_limits` is false and add `"lowest_fcr_fallback"`; print "selected: none (no configuration meets ε)" and the fallback on a separate line. Existing records stay as written (records are never rewritten); the fix applies to future runs. **Applied 2026-12-27:** `selection_fields()` writes `selected: null` unless a configuration meets every limit, and puts the fallback in `lowest_fcr_fallback_not_meeting_limits`; `selection_lines()` prints "selected: **none**" and the fallback on its own line, marked NOT selected. The S6 §11.2 rule and the `D-045` limits are unchanged. The two existing tuning records in `reports/e0/` were not rewritten.

**Minor notes (no change proposed):** the `D-027` count can count one clip twice (clip end and whole clip); it is used only as a veto (any value above 0), so this does not change any outcome. FCR ties are broken by configuration ID, which is deterministic.

**Test gaps:** `ml/tests/test_acoustic_e0_tune.py` (3 tests) covers the grid, the precomputed model and the result conversion. Set separation, the held-out exclusion and the veto counting run inline in `tune()` and `_evaluate()` and are not unit-tested; they were verified here by recomputation. **Proposed:** move the set split into a small function and test it (separation, held-out exclusion, per-reciter counts), together with the defect fix above. **Done 2026-12-27:** `split_sets()` and 5 new tests (selected case, no-selection case with the fallback kept separate, T3 above ε₃ preventing selection, disjoint and deterministic sets, held-out and identical clips refused); 8 tests in total.

## Update 2026-12-28 (11): L3 tuning (`D-053`)

**Run:** `e0-tuning-20261228T075351Z`, 9,355 s.
- The `D-050` grid plus `pause_ms` 400 or 250, giving 48 configurations.
- Same data, sets, held-out clips, veto and limits as update (10).
- **Provisional:** ranked on the dataset reference. Never compared with 85% or `D-026`.

**Selection:**
- **No configuration meets ε = 5%** (lowest clip-end FCR 31.9%). The limits were not relaxed.
- All 48 configurations have **0 `D-027` violations**.
- Defaults stay active.
- The lowest-FCR configuration (reported only, not selected) is `min_margin` 0.5, `jump_min_score` 2.0, otherwise default.

**Effect of `pause_ms` 250 (set A), against 400 with otherwise identical settings:**
- exact +0.7 points;
- coverage +2.3 to 4.7 points;
- clip-end FCR +1.4 to 2.8 points;
- T3 FCR unchanged at `min_score` ≥ 1.5.

It completes words a little sooner, which confirms more positions, both right and wrong.

**Best exact accuracy within ε₃** is `min_score` 1.5, `min_margin` 0.5, `pause_ms` 250. On check set B, against the default:

| Configuration | Exact | Coverage | FCR | T3 FCR |
|---|---|---|---|---|
| This configuration | 49.7% | 66.3% | 25.1% | 1.3% |
| Default | 46.3% | 60.7% | 23.6% | 1.3% |

Under `D-050` (400 ms), the same `min_score` 1.5 configuration gave 49.3% exact on set B. So L3 adds about 0.4 points on B: **a marginal gain.**

**Conclusion:** `pause_ms` is not the main source of lag. It stays a candidate only, with no new defaults. Re-select on the headline after A-4.

## Update 2026-12-28 (12): L1/L2 tuning (`D-054`) and live integration (`D-055`)

**Tuning result (2026-12-28, `reports/e0/e0-tuning-20261228T110959Z`, 24 configurations, validation set A then check set B, 300 clips each, headline clips excluded).** No configuration meets ε 5% and ε₃ 2%, so none is selected and the defaults stay. `D-027` violations: 0 in all 24.

| Set A | Exact | Coverage | FCR | T3 (wrong-passage) FCR |
|---|---|---|---|---|
| Default (L1 off, L2 off, 2.0 / 1.0) | 43.0% | 63.7% | 32.5% | 0.7% |
| Best L1 only (L1 0.7, 1.5 / 0.5) | 46.0% | 69.0% | 33.3% | 1.0% |
| Best L2 only (1.5 / 0.5) | 50.3% | 79.7% | 36.8% | **20.0%** |
| L1 + L2 (best) | 51.7% | 82.0% | 37.0% | **36.3%** |

On set B the best L1-only configuration gave 49.7% exact, 66.7% coverage, T3 1.7% (default: 46.3%, 60.7%, 1.3%).

**Reading:** L2 raises coverage by confirming on weaker evidence, and it confirms many positions in the wrong passage (T3 20–36%, against a 2% limit). It is unsafe and must stay off. L1 alone gives a small gain (+3 points exact) within ε₃ but not ε. Both stay opt-in candidates. Re-select on the headline after A-4.

**Live integration (G10, `D-055`).** C1 now runs in the live application with the default aligner and tracker settings. Live streaming settings: 2.0 s left context, one model run per 2.5 s of new audio. Measured on the 2-core laptop, validation recitation streamed at real-time pace in 0.5 s chunks (not a physical microphone):

| Audio | Length | Words confirmed | Max / final behind | Round-trip p95 |
|---|---|---|---|---|
| 112 (Mushaf 27.0) | 17.7 s | 3 | 2.3 s / 1.8 s | 2.1 s |
| 93 (Mushaf 4.0) | 70.1 s | 6 | 2.8 s / 1.7 s | 2.2 s |
| 97 (Mushaf 12.0) | 43.6 s | 3 | 2.4 s / 0.6 s | 2.2 s |

Every confirmed word was in order and matched the audio timing. Audio of Surah 112 against passage 113 gave no confirmations. In the real UI (headless Chrome, fake microphone fed Surah 112) the highlight moved 112:1:6 → 2:1 → 3:1 → 3:4 → 4:5, with no console errors. Confirmations are sparse, as the tuning results predict. This is not a headline result: the 85% target is not measured.
