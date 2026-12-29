# P4 — Quranic ASR fine-tuning: feasibility report

Prepared 2026-12-29. **Status: proposal for review. Nothing in this report has been implemented, trained, downloaded or changed.**

- No training was started. No dataset audio was downloaded, and no model weights were modified.
- The live application, the frozen modules and all thresholds are unchanged. Live Tajweed stays off (`D-061`).
- P4 is the project's planned **E1** experiment: letter-based CTC fine-tuning, as specified in `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §3 and §8, gated by G11–G15 in `docs/APPROVAL_GATES.md`. This report turns that plan into a concrete, costed proposal.
- Every figure marked **measured** comes from a file in this repository or a command run on 2026-12-29. Every figure marked **estimate** or **expected** is a projection, not a result.

---

## 0. Summary

| Question | Answer |
|---|---|
| Is P4 technically feasible? | **Yes.** It needs a rented cloud GPU, because the laptop has none. |
| Is it permitted today? | **No.** Two permissions are missing: training on Muaalem audio, and fine-tuning checkpoint C1 (§1.4). Four gates are open: G12 (spending), G13 (training data), G14 (encoder licence) and G15 (storage). |
| Suitable data | 208,573 train-reciter clips (635.6 h, 15 reciters), each with an adapter-verified Tanzil word range (**measured**, split manifest). No word timings, which CTC does not need. |
| Held-out data | 3 validation reciters (90.0 h) for model selection. 4 test reciters (115.1 h) never opened until one final frozen run. The 120 headline clips stay excluded from everything. |
| GPU | One 24 GB GPU (L4 or A10G) is enough. One A100 80 GB is about 3–4× faster. |
| Duration and cost (estimate) | Pilot ≈ 2 GPU-h. Juz 30 run ≈ 2–4 A100-h. Full run ≈ 16–38 A100-h. **About US$30–100 in total** at specialist-cloud prices (§5). A hard budget cap is proposed. |
| Expected effect (unmeasured) | Lower letter error on expert recitation, more confirmed positions and fewer false "unclear match" marks. The effect on **learner** audio from a laptop microphone is uncertain (§6). |
| Laptop speed | **Unchanged.** Same architecture, so still about 3 s per 5.5 s window (**measured**). P4 fixes accuracy, not the live lag (§8). |
| Main risks | Permissions; the expert-to-learner domain gap; a model that "fills in" the expected Quran text and hides real mistakes; the omission check needing recalibration (§11). |

---

## 1. Dataset files, shards and labels

### 1.1 What the dataset is

- **Dataset:** `obadx/muaalem-annotated-v3`, revision `8e3fe50ec5efcc4beab054acdbd0178bc690c246`.
- **Size:** 211 audio Parquet shards over 27 Mushafs (22 reciters), 97.34 GB, 286,537 clips, 847.99 h (`docs/MUALEM_METADATA_INVENTORY.md` §2, §5, **measured** against the file listing).
- **Format:** the audio is embedded in the Parquet shards (16 kHz). There are no separate audio files.
- **Segmentation:** one clip per pause (waqf) segment, usually part of one Ayah.

### 1.2 Labels available per clip (`docs/MUALEM_SCHEMA_ANALYSIS.md` §2–§6)

| Field | Use for P4 |
|---|---|
| `start_span` / `end_span` → adapter `word_ids` (Tanzil word IDs) | **Training target.** The target text is rebuilt from the frozen Tanzil corpus via `build_ctc_target` (S2), never taken from the dataset text. |
| `uthmani`, `imlaey` | Used only for verification. The adapter accepted a clip only when the dataset text matched Tanzil exactly (`text_verification = exact_match` on all 282,448 manifest rows, **measured**). |
| `tarteel_transcript` | **Not used.** It is the output of another ASR model, not a verified transcript. |
| `phonemes`, `sifat` | Not used by P4. Kept for E2 (phoneme CTC). |
| `timestamp_seconds` | Segment position in the source recording only. **No word-level or letter-level timing exists**, and none is needed: CTC learns the alignment itself. |
| `match_ratio` | Quality indicator; 1.0 in every sampled row. |

**Not all audio has a usable transcript.** The adapter excluded the following (**measured**, manifest summary):
- **635 quarantined clips:** 467 two-Ayah, 80 offset, 58 multi-Ayah, 30 text mismatch.
- **3,454 non-Quran clips** (Isti'adha, separate Basmala, Sadaqa), which have no word span.
- **Every word of 109:1**, because of an offset defect (`D-019`).
- **The Basmala words of Ayah 1 in Surahs other than 1 and 9**, which have no clip.

Only the **282,448 accepted Quran clips** in `data/processed/muaalem/mualem_split_v1.jsonl` would be used.

### 1.3 Shards for training (train reciters only)

Shard sizes per Mushaf come from the file listing (`docs/MUALEM_METADATA_INVENTORY.md` §2); hours come from the manifest (**measured**).

| Mushaf (reciter) | Shards | GB | Hours | | Mushaf (reciter) | Shards | GB | Hours |
|---|---|---|---|---|---|---|---|---|
| 0.0 (0) | 7 | 3.23 | 28.3 | | 11.0 (11) | 6 | 2.77 | 23.9 |
| 0.1 (0) | 10 | 4.59 | 40.1 | | 13.0 (13) | 8 | 3.91 | 33.8 |
| 0.2 (0) | 12 | 5.63 | 49.2 | | 19.0 (19) | 8 | 3.47 | 29.8 |
| 0.3 (0) | 9 | 4.24 | 37.0 | | 22.0 (22) | 7 | 3.24 | 27.9 |
| 2.0 (2) | 12 | 5.79 | 50.8 | | 25.0 (25) | 5 | 1.95 | 16.1 |
| 2.1 (2) | 8 | 3.45 | 29.9 | | 26.0 (26) | 8 | 3.50 | 30.1 |
| 3.0 (3) | 6 | 2.89 | 25.0 | | 26.1 (26) | 8 | 3.77 | 32.3 |
| 6.0 (6) | 10 | 4.54 | 38.9 | | 28.0 (28) | 8 | 3.58 | 30.8 |
| 7.0 (7) | 7 | 3.26 | 28.1 | | 29.0 (29) | 7 | 3.20 | 27.2 |
| 9.0 (9) | 7 | 3.22 | 27.8 | | 30.0 (30) | 7 | 3.36 | 28.7 |

- **Totals:** 20 Mushafs, 163 shards, **≈73.6 GB, 635.6 h, 208,573 clips.**
- **The Juz 30 and Al-Fatiha part of the train split:** 11,544 clips, 20.6 h (**measured**).
- **Train shards already on this computer:** the last shard of Mushafs 0.0, 2.1, 6.0, 7.0, 11.0, 19.0 and 25.0. Together they hold 9,131 train clips, **≈18.0 h** (**measured** from the manifest, using each shard's Surah range in `docs/RECITATION_LIBRARY_AVAILABILITY.md`). The laptop has only **4.9 GB free** (**measured**), so the full train set cannot be stored here.
- **Clip length** (all accepted clips, **measured**): median 9.4 s, p95 21.3 s, p99 29.3 s, maximum 51.7 s. 2,355 clips are longer than 30 s. Proposal: drop clips over 30 s in the first runs (about 0.8% of clips) to cap GPU memory.

### 1.4 Permissions: what is missing

| Item | Current record | Needed for P4 |
|---|---|---|
| Muaalem audio | `D-043`: user-reported non-commercial academic **research** use (P-R): obtaining, inspecting, evaluating. **Training (P-T) is not in the stated scope**, so `D-025`'s "no training" still stands. | A recorded **P-T** decision: does the owners' confirmation cover fine-tuning? Gate **G13**. |
| Checkpoint C1 (`jonatasgrosman/wav2vec2-large-xlsr-53-arabic@ae71c69f`) | `D-044`: accepted for **research inference only**. Fine-tuning is explicitly not covered. Gaps: no weight LICENSE file (only an apache-2.0 tag); the BABEL pretraining terms are undetermined. | A recorded decision accepting C1, or another encoder, for research fine-tuning. Gate **G14**. |
| Cloud storage of dataset audio | `D-042` (S7) defines local storage, a storage manifest and deletion. A cloud VM is a new location. | An S7 amendment: VM disk as a recorded storage location, encrypted at rest, deleted (with the deletion recorded) when the run ends. Gate **G15**. |
| Spending | `D-032` and G12 are open. | A budget approval with a hard cap. Gate **G12**. |
| Experiment tracking | G11 is open (MLflow, local). | Either approve G11, or accept the existing JSON run records (`ml/acoustic/experiment_record.py`) as the run log. |
| Output weights | They would be derived from research-only data. | Weights stay **private**, non-commercial and not redistributed (no P-D or P-C). They cannot be published, for example on Hugging Face. |

---

## 2. Dataset quality, coverage, diversity and leakage

**Quality (**measured** or documented):**
- The recordings are studio-quality, complete Mushafs by expert reciters, all in the Hafs riwayah.
- Every accepted clip's word range was verified against Tanzil.
- Three clips have unreliable source timestamps. This does not matter for CTC training (`docs/MUALEM_METADATA_INVENTORY.md` §6).

**Coverage:** every split covers all 114 Surahs. The train split covers 563 of 564 Juz 30 Ayahs through at least one reciter (all except 109:1).

**Diversity limits (documented):**
- **Speakers:** all 22 reciters are adult male experts.
- **Countries:** 16 are Egyptian.
- **Styles:** mostly murattal. Mujawwad occurs only for reciters 0 and 2, and hadr only for reciter 25.
- **Imbalance:** reciter 0 has 4 Mushafs (154.5 h, 18.4% of the hours).
- **Missing entirely:** learners, women, children, laptop or phone microphones, room noise, hesitations and real mistakes. **This is the main gap for the app's live use (§6).**

**Leakage controls:**

| Risk | Control |
|---|---|
| Same reciter in train and evaluation | The frozen reciter-disjoint split (`D-021`, `ml/data/mualem_split.py`). All Mushafs of a reciter stay in one split. |
| Test reciters (1, 5, 8, 24) | Never downloaded to the cloud and never opened for training or selection. The `ClipAccessGuard` (E0-2) refuses them except in one registered final run. |
| The 120 headline clips (A-4) | Validation-reciter clips: never used for training or checkpoint selection. |
| Validation tuning sets A and B (300 clips each) | Used only to select checkpoints and to compare models, exactly as in E0. |
| Same Quran text in every split | **Unavoidable**: the Quran text is fixed. The split therefore measures generalisation to **unseen voices**, not to unseen text. This is acceptable for a tracker that always follows a known passage. The risk it creates is covered in §11 (R3). |
| Dataset ASR text | `tarteel_transcript` is never used as a target. |

---

## 3. Proposed split (the existing frozen split; no change)

| Split | Reciters | Clips | Hours | Use in P4 |
|---|---|---|---|---|
| Train | 0, 2, 3, 6, 7, 9, 11, 13, 19, 22, 25, 26, 28, 29, 30 | 208,573 | 635.6 | Fine-tuning only |
| Validation | 4, 12, 27 | 31,730 | 90.0 | CER early stopping on a fixed subset; model comparison on sets A and B and on T1/T3 with the existing E0 runners. The 120 headline clips are excluded. |
| Test (fully held out) | 1, 5, 8, 24 | 42,145 | 115.1 | **Nothing** until a single frozen, registered final run, authorised separately |

All figures are **measured** from `mualem_split_v1.jsonl`. The split and manifest stay frozen; P4 adds no new allocation.

---

## 4. Recommended fine-tuning approach

### 4.1 Model and output layer
- **Start from C1** (wav2vec2-large-xlsr-53 already fine-tuned on Arabic, 315M parameters), if G14 permits. Its Arabic training is the best available starting point.
- **Fallback:** the `facebook/wav2vec2-large-xlsr-53` base. It has the same pretraining-licence gap (BABEL), and it starts with no Arabic output layer, so it would need more data and time.
- **Output layer:** replace C1's 51-token output with the project's **`ar-letters-v1` inventory (38 units:** blank, word boundary `|`, 32 letters, and the small letters ۥ ۦ ۧ ۨ**)**.
  - The model then emits exactly the units the aligner scores. No vocabulary mapping and no FLOOR or SHARE policy is needed (§7).
  - The new layer is initialised from the rows of C1's matching letters where they exist, and randomly for the four small letters.
- **Targets:** `build_ctc_target` (S2, frozen) on each clip's Tanzil word range, giving spelling-form letter sequences with `|` between words.
  - An ablation also trains on the pv1 "all rules applied" pronounced form (P2) and compares the two on validation. Spelling targets are the default, because the aligner always includes the spelling chain.

### 4.2 Training recipe (standard wav2vec2 CTC fine-tuning)

| Setting | Proposal | Why |
|---|---|---|
| Frozen | The CNN feature encoder | Standard for wav2vec2. Saves memory and keeps low-level features stable. |
| Optimiser and learning rate | AdamW, peak 3e-5 to 5e-5, 10% warm-up, then linear or cosine decay | Fine-tuning an already-Arabic model needs a low learning rate. |
| Precision | bf16 (A100 or L4) | Halves memory, with no accuracy loss expected. |
| Batch | About 400–800 s of audio per optimiser step, using gradient accumulation and length-grouped batching | Stable CTC gradients. |
| Regularisation | SpecAugment (time mask p ≈ 0.05, plus feature masks); LayerDrop 0.05 | Reduces overfitting with only 15 speakers. |
| Augmentation (domain gap) | Speed perturbation (0.9 / 1.0 / 1.1), random gain, band-limiting or phone-microphone simulation, additive noise **only from a licence-checked noise corpus** (a `DATASETS.md` entry is needed first) | Moves expert studio audio closer to laptop-microphone conditions. |
| Clip filter | ≤ 30 s at first | Caps GPU memory. |
| Early stopping | CER on a fixed validation subset (about 2,000 clips, 3 reciters; headline clips excluded), evaluated every few hundred steps | Measures transcript quality only. Positions are judged afterwards (§9). |
| Seeds and records | Fixed seed. Every run records manifest SHA-256, dataset revision, code commit, config hash and seed (design §8 item 6) | Reproducibility. |

### 4.3 Staged plan

Each stage needs the previous stage's results and an explicit go-ahead.

| Stage | Data | Purpose |
|---|---|---|
| **P4-0 pilot** | About 500 train clips | Measure throughput (audio-hours per GPU-hour), peak memory and data-loading speed. Check the training loss falls. No model is kept. |
| **P4-A** | Train reciters, Juz 30 and Al-Fatiha (20.6 h), about 10 epochs | Quick check on the app's own scope. Is the gain on validation real? |
| **P4-B** | The full train split (635.6 h), about 2–3 epochs | Best expected accuracy, and the whole Quran is covered. |
| **P4-C (optional, later)** | As P4-B, with the top 6 of 24 transformer layers removed | Speed on the laptop (§8). Measured, never assumed. |

---

## 5. Cloud GPU requirements, duration and cost

### 5.1 Requirements
- **GPU:** at least 24 GB (L4 or A10G) for wav2vec2-large in bf16 with a frozen CNN. An A100 40/80 GB is faster and allows bigger batches.
- **Disk:** about 100 GB on the VM: 73.6 GB of train shards, the Juz 30 validation shards (≈1 GB), checkpoints at 1.3 GB each, and room to spare.
- **Data transfer:** the VM downloads the shards **directly from Hugging Face** at the pinned revision, checking SHA-256 and size (as for G4). **No audio is uploaded from this laptop.** Test shards are never fetched.
- **After the run:** only the chosen checkpoint (`model.safetensors`, ≈1.26 GB) comes back to this laptop. That fits the 4.9 GB free, but it's tight; freeing space first is recommended. The VM and its disk are then destroyed, and the deletion is recorded (S7 / `D-042`).

### 5.2 Duration (estimate)
There is no measured throughput yet; P4-0 exists to measure it. The only anchor available is the Muaalem paper's report: 1 epoch over about 848 h in about 7 h on one H200, with its own model (design §6.3, paper-reported). For wav2vec2-large on an A100 (slower than an H200, but a smaller model), this report assumes **60–150 audio-hours per GPU-hour**, with 20% added for evaluation and checkpoints.

| Stage | Audio processed | A100 GPU-hours (estimate) |
|---|---|---|
| P4-0 pilot | About 1 h | About 1–2 (mostly setup and data download) |
| P4-A | 20.6 h × 10 = 206 h | About 2–4 |
| P4-B | 635.6 h × 3 = 1,907 h | About 16–38 |
| Re-runs and ablations (spelling vs pronounced targets) | — | Allow about 50% of P4-B |

An L4 is roughly 3–4× slower than an A100 but costs about a third as much. The total cost is similar, but each run takes much longer.

### 5.3 Cost (estimate; prices checked 2026-12-29, they change often)

| GPU | Price per hour (specialist clouds) | P4-0 + P4-A | P4-B | With re-runs |
|---|---|---|---|---|
| A100 80 GB | about $1.2–2.2 | about $4–13 | about $20–85 | **about $30–130** |
| L4 24 GB | about $0.45–0.8 | about $5–15 | about $25–90 | about $35–135 |

Hyperscalers (AWS, GCP, Azure) charge about $3.7–5 per hour for an A100 and are not recommended. Disk on the VM costs a few dollars for the length of the runs.

**Proposed budget gate (G12):** a hard cap of **US$150**. Each stage is approved separately, and work stops if a stage overruns its estimate by 50%.

Price sources: nvidiaai.io cloud GPU pricing (Dec 2026); cloudprice.app GPU pricing 2026; jarvislabs.ai A100 price 2026; tech-insider.org RunPod vs Lambda vs Vast.ai 2026.

**Local training on the laptop is not recommended.** One forward pass already takes about 3 s per 5.5 s of audio (**measured**), and a training step costs roughly three times as much. A single Juz 30 epoch would take an estimated day or more, the 4.9 GB of free disk can't hold the data, and 16 GB of RAM is marginal for large-model gradients.

---

## 6. Expected impact (expectations, not results)

**Today, C1 on validation expert recitation (measured, E0 run `e0-validation-20261227T064303Z`):**
- **Transcript quality:** CER 12.7%, WER 48.4%.
- **Position tracking (T1 clip-end):** exact 42.2%, coverage 60.3%, FCR 30.1%; T3 1.3%; D-027 violations 0.
- **With P1 and P2** (`docs/ISSUE2_ROOT_CAUSES.md`, sets A/B): exact 56.7% / 61.0%, FCR 18.7% / 14.5%, T3 1.7% / 1.7%.

**Expected after P4, on expert recitation:**
- Clearly lower CER. Training on 15 reciters of exactly this domain is the standard remedy for an out-of-domain model.
- More confident frames: more POSITION_AVAILABLE answers per minute and fewer "did not match" answers.
- Fewer false "unclear match" (LOW_MATCH_WORD) marks on correctly recited words. Those currently come from letter confusions such as ح/ع (D-062 evidence).

**Expected on learner recitation through a laptop microphone (the app's real use): uncertain.**
- The training data has no learners and no consumer microphones.
- Augmentation (§4.2) narrows the gap, but it can only be judged on learner audio.
- That means a learner evaluation set is needed: consented project recordings under S7, or `obadx/qdat_bench` (159 learner samples; licence not checked).

**The 5% FCR limit (`D-045`) may stay unmet even with a much better model.** Clip-end scoring counts a highlight that is still one word behind as a false confirmation (NEAR, `D-049`): 205 of 1,041 confirmations in E0. A faster, more confident model should reduce lag, but this report does not claim the limit will be reached.

---

## 7. Compatibility with P1, P2 and P3

| Feature | Effect of P4 | What must be done |
|---|---|---|
| **P1** (small letters copy related letters, `SHARE`) | With the `ar-letters-v1` output layer, the model has its own outputs for ۥ ۦ ۧ ۨ. `SHARE` and `FLOOR` become irrelevant: the mapping is the identity. | A new model-register entry (C2) with an identity `VocabularyMapping`. `CTC_SMALL_LETTERS` is ignored for C2 and logged as such. |
| **P2** (pronunciation variants in the aligner) | Still valid: the aligner tries the spelling first, then the pronounced forms. A model trained on spelling targets will mostly match the spelling chain, and the variants become a safety net. | Re-measure C2 with and without variants on sets A/B. Keep whichever passes the §9 gate. |
| **P3** (omission check) | The threshold τ = 4.0 per letter was calibrated on C1's posteriors. A sharper model changes the margin scale, so the old τ may be too low (false "missed Ayah" reports) or too high. | **Recalibrate τ for C2** using the same complete-Surah procedure on validation (0 reports on complete recitations is required). Until then, `OMISSION_CHECK` stays off for C2 and on for C1. |
| Aligner, tracker, D-027 logic | Unchanged. The model only supplies frame scores. | Re-run the synthetic D-027 suites (unchanged) and the real-audio D-027 table (§9). |
| Live pipeline and API | Unchanged. Same `CtcModelProvider`, sliding window and contracts. | A registry option to choose C1 or C2 (for example `CTC_MODEL=c1\|c2`). C1 stays the default until a decision switches it. C1 remains available as the fallback. |

---

## 8. Inference speed and memory on the current laptop

- **Hardware:** Dell Latitude 3470, i5-6300U (2 cores, 4 threads), 16 GB RAM, no NVIDIA GPU (**measured**: `nvidia-smi` is absent).
- **Speed with C1 today** (**measured** 2026-12-29 through the running backend, one paced stream):
  - one model run takes about 3.0 s for a 5.5 s window (p95 inference 3.0 s, max 3.3 s);
  - alignment p95 is 264 ms;
  - the server ends 0.8 s behind real time, and was at most 3.6 s behind during the stream.
- **Memory with C1 today:** the backend process uses about 1.9 GB (**measured**).
- **A fine-tuned large model has the same architecture, so it would run at the same speed and use the same memory.** The new output layer is slightly smaller (38 vs 51 outputs), which makes no noticeable difference.
- **P4 will not cure the live stalls** caused by the laptop falling behind (catch-up after 4 s, `D-059`). It may make them feel better, because a more confident model confirms within fewer windows.
- **CPU quantisation does not help enough** (**measured** offline 2026-12-29): dynamic int8 made the model only 1.21× faster on 10 windows, with frame-level agreement 97.9% (minimum 96.0%).
- **Real speed options** (separate decisions, each to be measured):
  - P4-C, the pruned model (fewer layers);
  - a smaller encoder (wav2vec2-base, about 95M parameters, roughly 3× faster), which needs a licence (G14) and has no Arabic pretraining;
  - a computer with an NVIDIA GPU.

---

## 9. Evaluation against the safety requirements

C2 is evaluated with **the same runners, configurations and thresholds as C1** (`ml/acoustic/e0_execute.py`, `ml/acoustic/e0_tune.py`): validation sets A/B, T1 clip-end and T3. Nothing is relaxed.

| Requirement | Rule for adopting C2 | Status for C1 today (measured) |
|---|---|---|
| D-027 identical-Ayah violations | **0** on the six pairs, on both the synthetic suites and the real-audio table. Hard requirement. | 0 |
| Wrong-passage false-confirmation rate (T3 and in-passage wrong) | **≤ 2%** (`D-045`). Hard requirement. | 1.7% / 1.7% (sets A/B, P1+P2) |
| Overall false-confirmation rate | Reported against the **5% `D-045` limit**, unchanged. C2 must also be **lower than C1** under the same configuration. If C2 still exceeds 5%, this is stated plainly. | 18.7% / 14.5%: **not met** |
| Exact accuracy, coverage, LOW_MATCH on correct recitation | Higher accuracy and coverage, fewer LOW_MATCH flags than C1 | 56.7% / 61.0%; 37 LOW_MATCH on 300 correct clips |
| Omission check | τ recalibrated; 0 false reports on complete recitations | 0 of 60 (C1, τ 4.0) |
| Live speed on the laptop | No worse than C1 | §8 |
| Learner audio | Reported separately once a permitted learner set exists | Not available |

**The 85% headline** needs the A-4 manual references (annotators not arranged). P4 does not change that. Dataset-reference figures stay secondary and are never compared with 85%.

The **test reciters** are evaluated only once, after C2 has been chosen on validation, in a registered frozen run under the E0-2 guard.

---

## 10. Current model vs proposed model

| | C1 (current, measured) | C2 (proposed, expected) |
|---|---|---|
| Model | wav2vec2-large-xlsr-53-arabic, general Arabic speech | The same network, fine-tuned on 635.6 h of Hafs recitation by 15 expert reciters |
| Output units | 51 tokens mapped to `ar-letters-v1`; small letters copied (P1) | The 38 `ar-letters-v1` units directly |
| CER on validation | 12.7% | Expected clearly lower. **Unmeasured.** |
| Tracking (sets A/B, P1+P2) | Exact 56.7% / 61.0%; FCR 18.7% / 14.5%; T3 1.7%; D-027 0 | Expected higher accuracy and lower FCR; D-027 0 and T3 ≤ 2% required. **Unmeasured.** |
| False "unclear match" marks | 37 per 300 correct clips | Expected fewer. **Unmeasured.** |
| Learner, laptop microphone | Sparse confirmations; the user reports stalls | Uncertain (domain gap) |
| Laptop speed and memory | About 3 s per 5.5 s window; about 1.9 GB | The same |
| Licence | Research inference only (`D-044`) | Research only; private; non-commercial; not redistributable |
| Omission check | Calibrated (τ 4.0) | Needs recalibration |

---

## 11. Risks

| # | Risk | Mitigation |
|---|---|---|
| R1 | Permissions are not granted: P-T for Muaalem, fine-tuning for C1. | P4 does not start. Alternatives are listed in `docs/DATASETS.md`; each needs its own licence check. |
| R2 | **Domain gap:** expert male studio audio vs learners on a laptop microphone. | Augmentation; a separate learner evaluation; no claims about learner accuracy without learner data. |
| R3 | **The model learns the Quran text too well:** it outputs the expected letters even when the reciter skips or mispronounces. That would hide mistakes and could raise false confirmations. | Evaluate with deliberately altered audio: the Ayah-cut omission test (P3 calibration method), word substitutions and swaps. Compare skip and LOW_MATCH detection between C1 and C2. Reject C2 if detection gets worse. |
| R4 | Score calibration shifts, so tracker confidence and the P3 τ behave differently. | Tracker thresholds may be re-tuned only through the S6 validation procedure (sets A/B), never on test, and never by relaxing the `D-045` limits. τ is recalibrated (§7). |
| R5 | Overfitting with only 15 speakers, and reciter 0 is over-represented. | SpecAugment, LayerDrop, early stopping on unseen validation reciters; optionally down-weight reciter 0. |
| R6 | Cost overrun, or a cloud VM left running. | Hard cap; per-stage approval; scripted shutdown; deletion record. |
| R7 | Dataset audio stored outside this laptop. | Direct download from Hugging Face to the VM, an encrypted disk, test shards never fetched, deletion recorded (S7 amendment). |
| R8 | The 1.26 GB checkpoint on a nearly full disk (4.9 GB free). | Free space before the download; check SHA-256 at install. |
| R9 | Expecting P4 to fix the live lag. | It does not (§8). Speed is a separate track. |

---

## 12. Implementation work after approval (not started)

1. A training data builder: manifest → train clips (accepted Quran, ≤ 30 s) → audio through `MuaalemShardReader` (size and SHA checks) → `build_ctc_target` letter IDs. Test reciters refused.
2. A training script (Hugging Face `Trainer` or plain PyTorch) with the §4.2 recipe, run records and a stage budget guard. It would live in a new `ml/training/` package; the frozen modules are untouched.
3. A cloud runbook: VM setup, pinned dependencies, download with checksums, run, checkpoint export, VM deletion, deletion record.
4. Model register entry C2, plus a loader for the 38-unit head (safetensors only, SHA-256, shape checks, as for `D-044`).
5. A registry option `CTC_MODEL=c1|c2`, with C1 as the default; P3 τ per model.
6. The evaluation runs of §9 and a written comparison. Switching the app's default to C2 needs its own decision.

**Estimated effort:** about 2–4 days of development and testing, plus the GPU runs in §5.2.

---

## 13. Decisions needed before P4 can start

| # | Decision | Recommendation |
|---|---|---|
| 1 | **G13 / P-T:** does the Muaalem owners' confirmation cover research fine-tuning? Record it as an extension of `D-043`, or obtain confirmation. | Needed; P4 cannot start without it. |
| 2 | **G14:** accept C1 (or the XLSR-53 base) for research fine-tuning, with the licence gaps recorded as for `D-044`. | Accept C1 for research fine-tuning only. Weights stay private. |
| 3 | **G12:** cloud budget. | A US$150 hard cap, approved stage by stage. |
| 4 | **G15 / S7 amendment:** cloud VM disk as a temporary storage location. | Approve, with direct Hugging Face download, encryption, no test shards and a recorded deletion. |
| 5 | **G11:** experiment tracking. | Use the existing JSON run records; MLflow optional. |
| 6 | **Stage approval:** P4-0 pilot first. | Approve the pilot only; decide P4-A and P4-B on its measurements. |
| 7 | **Learner evaluation data.** | Plan a small consented learner set under S7, or check `qdat_bench`'s licence. |

Until these are recorded, P4 is **not authorised**, and nothing in this report should be read as a measured improvement.
