# Muaalem Reciter-Disjoint Split — Design Proposal

Phase 2. Prepared 2026-12-17.

**Status: APPROVED AND IMPLEMENTED (2026-12-17).**
- The user approved Allocation A and decisions `D-021`–`D-024`.
- The manifest is generated and validated (see §10).
- Sections 1–9 below are the original proposal, kept unchanged as the record of what was reviewed. Where they say "proposal" or list open decisions, §10 gives the approved outcome.
- No model has been trained.

**Licensing:** `obadx/muaalem-annotated-v3` remains **NOT APPROVED for commercial training** (`docs/DATASETS.md`). This design does not change that. Using any split for training needs both licensing approval and the user's go-ahead.

## 1. Dataset and adapter status

| Item | Value |
|---|---|
| Dataset | `obadx/muaalem-annotated-v3`, revision `8e3fe50ec5efcc4beab054acdbd0178bc690c246` (the only revision in the adapter output) |
| Adapter | `ml/data/mualem_adapter.py`, rules `D-017`–`D-020` |
| Adapter output | `data/processed/muaalem/segments.jsonl` (accepted), `quarantine.jsonl` |
| Rows | 286,537 |
| Accepted Quran clips (single-Ayah, exact match) | 282,448 (840.77 h) |
| Accepted non-Quran clips | 3,454 |
| Quarantined | 635 |
| Duplicate `segment_uid` | 0 |
| Reciters / Mushafs | 22 / 27 |

The analysis below uses accepted **Quran** clips only. Non-Quran clips and quarantined rows are excluded from the passage-alignment split. Figures come from `reports/eda/muaalem/split_design/reciter_stats.py` and `evaluate_allocations.py`, with outputs `reciter_stats.json` and `allocations.json`.

### Coverage definition

An Ayah counts as **covered** for a reciter when the union of that reciter's accepted Quran clips includes every word of the Ayah. **Exception: the Basmala words `S:1:1`–`S:1:4` are not required.**

The reason is that Tanzil places the Basmala inside Ayah 1 (`D-017`), but the dataset records it as a separate non-Quran clip with no word span. As a result, no accepted Quran clip covers those words for any reciter. If they were required, every Juz 30 Ayah 1 (37 Ayahs) would be uncovered for everyone. This is unresolved decision 2 in §9.

## 2. Reciter distribution (accepted Quran clips)

Style and madd values come from `moshaf_metadata`. The country is the `country_code` in `reciters_metadata`. Juz 30 coverage is out of 564 Ayahs and Al-Fatiha coverage out of 7, both excluding the Basmala words.

| Reciter | Name | Country | Mushafs (style; madd munfasil) | Quran clips | Hours | Ayahs covered / 6,236 | Fatiha | Juz 30 |
|---|---|---|---|---|---|---|---|---|
| 0 | Mahmoud Khalil Al-Husari | EG | 0.0 murattal; 2 · 0.1 above_murattal; 4 · 0.2 mujawwad; 2 · 0.3 above_murattal; 4 | **41,983** | **154.52** | 6,233 | 7 | 563 |
| 1 | Mohammed Sidiq Al-Minshawi | EG | 1.0 murattal; 4 | 10,821 | 28.25 | 6,231 | 7 | 563 |
| 2 | Abdul Basit Abdus Samad | EG | 2.0 mujawwad; 4 · 2.1 murattal; 4 | **20,080** | **80.65** | 6,232 | 7 | 563 |
| 3 | Mahmoud Ali Al-Banna | EG | 3.0 murattal; 2 | 10,324 | 25.04 | 6,230 | 7 | 562 |
| 4 | Mustafa Ismail | EG | 4.0 murattal; 2 | 10,876 | 28.95 | 6,231 | 7 | 563 |
| 5 | Ahmed Mohamed Amer | EG | 5.0 murattal; 2 | 11,364 | 27.87 | 6,231 | 7 | 563 |
| 6 | Ayman Rushdi Swaid | SY | 6.0 above_murattal; 4 | 12,183 | 38.88 | 6,209 | 7 | 563 |
| 7 | Ahmed Issa Al-Ma'srawi | EG | 7.0 murattal; 2 | 9,777 | 28.10 | 6,218 | 7 | 553 |
| 8 | Ali Al-Hudhaify | SA | 8.0 murattal; 4 | 10,212 | 30.67 | 6,232 | 7 | 563 |
| 9 | Mahmoud Abdel-Hakam | EG | 9.0 murattal; 4 | 10,533 | 27.75 | **5,744** | **0** | **538** |
| 11 | Abdel Rashid Soufi | SO | 11.0 murattal; 4 | 10,234 | 23.86 | 6,218 | 7 | 555 |
| 12 | Mohammed Ayoub | SA | 12.0 murattal; 4 | 9,763 | 33.19 | 6,232 | 7 | 563 |
| 13 | Ibrahim Al-Akhdar | SA | 13.0 murattal; 4 | 9,261 | 33.78 | 6,233 | 7 | 563 |
| 19 | Mishary Rashid Al-Fasi | KW | 19.0 murattal; 4 | 11,120 | 29.78 | 6,192 | 7 | 560 |
| 22 | Ahmed Khalil Shaheen | EG | 22.0 murattal; 2 | 10,206 | 27.94 | 6,226 | 7 | 559 |
| 24 | Khalifa A-Tunaiji | AE | 24.0 murattal; 4 | 9,748 | 28.32 | 6,232 | 7 | 563 |
| 25 | Yasser Slama | EG | 25.0 **hadr**; 2 | **7,611** | **16.14** | **5,737** | 7 | **456** |
| 26 | Saber Abd El-Hakam | EG | 26.0 murattal; 2 · 26.1 murattal; 4 | **22,952** | **62.43** | 6,230 | 7 | 563 |
| 27 | Ahmed Al-Rozayky | EG | 27.0 murattal; 2 | 11,091 | 27.89 | 6,230 | 7 | 563 |
| 28 | Ahmed Mohammed Slamah | EG | 28.0 murattal; 2 | 10,409 | 30.83 | 6,212 | 7 | 553 |
| 29 | Ahmed Neanea | EG | 29.0 murattal; 2 | 10,814 | 27.22 | 6,106 | 7 | 545 |
| 30 | Ali Haggag Al-Swisie | EG | 30.0 murattal; 2 | 11,086 | 28.70 | 6,143 | 7 | 543 |

**Observations**
- **109:1 is uncovered for every reciter** because of the span-offset defect (`D-019`). It needs a separate fix or must be excluded from evaluation.
- **Juz 30 coverage below 563 has two causes:**
  - Ayahs reached only by two-Ayah clips, which are now quarantined pending validation (`D-020`): e.g. 107:4–107:5 for reciter 7, and 85:20–85:22 for 19 and 28.
  - Gaps in the Mushaf itself: reciter 9 is missing Surahs 1, 20, 35, 37, 50, 52, 82 and 114 according to `moshaf_metadata.missing_recitations`; reciter 25's fast *hadr* style produces long multi-Ayah clips.
- **Reciter 0 is an outlier:** 4 Mushafs, 14.9% of all Quran clips, 18.4% of the hours.
- **Reciters 2 and 26** each have 2 Mushafs, about twice the typical single-Mushaf reciter. The other 19 reciters have 7,611–12,183 clips each.
- **Egypt dominates:** 16 of 22 reciters. The rest are Saudi Arabia (3), Syria, Somalia, Kuwait and the UAE (1 each).
- **Style is mostly murattal.** Mujawwad occurs only for reciters 0 and 2, *hadr* only for reciter 25, and above_murattal only for reciters 0 and 6.

## 3. Candidate allocations

**Constraints**, applied to every candidate:
- Assign by `reciter_id`.
- Every Mushaf of a reciter goes into that reciter's split.
- No reciter appears in two splits.
- Quarantined and non-Quran clips are excluded.

| Split | **A — recommended** | B — paper's test reciters |
|---|---|---|
| Test reciters | 1, 5, 8, 24 | 19, 29, 30 |
| Validation reciters | 4, 12, 27 | 4, 12, 27 |
| Train reciters | the other 15 | the other 16 |

Allocation B uses the paper's held-out Mushafs (19.0, 29.0, 30.0; arXiv:2509.00094, paper-reported) as the test set. It is included only for comparison.

### A — split sizes and coverage (measured)

| Split | Reciters | Quran clips | Share | Hours | Ayahs covered by ≥1 reciter | Juz 30 covered by every reciter | Fatiha covered by every reciter |
|---|---|---|---|---|---|---|---|
| Train | 15 (0, 2, 3, 6, 7, 9, 11, 13, 19, 22, 25, 26, 28, 29, 30) | 208,573 | 73.8% | 635.64 | 6,233 | 401 | 0 (reciter 9 has no Fatiha) |
| Validation | 3 (4, 12, 27) | 31,730 | 11.2% | 90.03 | 6,232 | **563** | **7** |
| Test | 4 (1, 5, 8, 24) | 42,145 | 14.9% | 115.10 | 6,232 | **563** | **7** |

In A, each validation and test reciter individually covers all 7 Fatiha Ayahs and 563 of 564 Juz 30 Ayahs (all but 109:1). Train covers 563 Juz 30 Ayahs through at least one reciter.

### B — for comparison (measured)

| Split | Quran clips | Share | Hours | Juz 30 covered by every reciter |
|---|---|---|---|---|
| Train | 217,698 | 77.1% | 665.04 | 418 |
| Validation | 31,730 | 11.2% | 90.03 | 563 |
| Test | 33,020 | 11.7% | 85.70 | **539** (individually 560, 545, 543) |

### Why A is recommended

1. **Complete MVP coverage for every evaluation reciter.** Each test and validation reciter can be scored on the full Al-Fatiha and Juz 30 passages (except 109:1). In B, test reciters 29 and 30 lack 19 and 21 Juz 30 Ayahs, so per-reciter MVP scores would cover different text.
2. **More diverse test voices.** Test includes Egypt (1, 5), Saudi Arabia (8) and the UAE (24), and both madd munfasil lengths (5 uses 2; the others use 4). Recordings come from two source sites: IslamWay (1, 8) and MP3Quran (5, 24).
   - Validation adds Egypt (4, 27), Saudi Arabia (12), and both madd munfasil lengths (4 and 27 use 2, 12 uses 4).
3. **Training keeps all the unusual material:** multi-Mushaf reciters, mujawwad, above_murattal, *hadr*, and the Syrian, Somali and Kuwaiti reciters. Each split's share is close to 74/11/15.
4. **Comparison with the paper isn't a goal.** Our task (following a known passage at word level) differs from the paper's pronunciation-error detection, so B's comparability adds little. B remains available if the user prefers it.

**Trade-off:** A puts the hardest material only in training: *hadr*, mujawwad, the Somali and Kuwaiti reciters, and the incomplete Mushafs 9 and 25. Test scores will therefore describe generalisation to **unseen murattal expert reciters**, not to those styles.

## 4. Leakage prevention

| Risk | Handling |
|---|---|
| One reciter in several Mushafs (0: 4; 2: 2; 26: 2) | Split by `reciter_id`, never by Mushaf or clip. A manifest check must assert each `reciter_id` appears in exactly one split. |
| Reciter identity is metadata, not verified speaker identity | All 22 IDs have distinct names in `reciters_metadata`. Reciters 9 (Mahmoud Abdel-Hakam) and 26 (Saber Abd El-Hakam) share a family name, as do 25 (Yasser Slama) and 28 (Ahmed Mohammed Slamah). Their first names differ, so they are different people, but whether they are related is unknown. In A, all four are in train, so this cannot leak. |
| Overlapping or repeated clips within a Mushaf (16,717 clips re-recite words from the previous clip) | Always inside the same reciter, so always in the same split. |
| The same Quran text in every split | Unavoidable and intended: the app follows known passages. The split measures generalisation to **unseen voices**, not unseen text. Reports must say so. |
| Non-Quran clips (Isti'adha, Basmala, Sadaqa) | Excluded from this split. If used later, each clip follows its reciter's split. |
| Quarantined rows (635) | Excluded. If two-Ayah clips are later accepted, they follow their reciter's split. |
| Model selection on test | Test reciters are used once, for the final report. Tuning, early stopping, thresholds and normalisation choices use validation only. |
| Provenance | The manifest (when approved) will list `segment_uid`, `reciter_id`, `moshaf_id`, dataset revision and split. It will reference `segments.jsonl` instead of copying it, so the large file is not duplicated. |

## 5. Imbalance and limitations

- **Reciter 0 dominates training** (41,983 clips, 20% of train clips). Consider per-reciter sampling weights or capping. This is a training-time decision, outside this proposal.
- **Only 22 voices.** With 4 test reciters, per-reciter variance will be large, and one unusual reciter can move the average. Report per-reciter results, not just the mean.
- **Population mismatch:**
  - All reciters are expert, male (paper-reported), Hafs, and mostly Egyptian murattal.
  - Learners, women, children and non-expert or hesitant recitation are **absent**.
  - **This split cannot measure performance on the app's real users.** A separate learner evaluation set, with consent and rights, is needed.
- **No word-level timing.** The split supports clip-level and word-range-level evaluation. Word timing for evaluation would have to be derived (e.g. by forced alignment) and labelled as such.
- **Basmala words and 109:1 are uncovered** (§1, §2).
- **Licensing:** none of this audio is approved for commercial training.

## 6. Recommended evaluation approach

1. **Development:** train on train and select on validation (3 reciters). Optionally, run *grouped* k-fold cross-validation over the 18 train and validation reciters (grouped by `reciter_id`) to check that conclusions are stable with so few speakers.
2. **Final test:** evaluate the selected configuration once on the 4 test reciters.
3. **What to report:**
   - per-reciter and macro-averaged results;
   - the Al-Fatiha and Juz 30 passage results separately;
   - the excluded Ayahs (109:1) and the Basmala-word handling.
4. **Metrics:** passage-following metrics (e.g. word-position accuracy and the rate of uncertain positions, `D-006`) are defined in a later step. No metric is claimed here.

**Is the split suitable for unseen-reciter generalisation?** Yes, for **expert murattal Hafs recitation by unseen male reciters**: it is strictly reciter-disjoint and each evaluation reciter has complete MVP coverage. It is **not** suitable for generalisation to learners, other styles (*hadr*, mujawwad), other riwayat, or female and child voices.

## 7. What was not done

- No split manifest was written and nothing was frozen.
- No model was trained.
- `segments.jsonl` and `quarantine.jsonl` were only read, not changed.
- The adapter and frozen Phase 1 code were not modified, and no adapter defect was found.

The two analysis scripts and their small JSON outputs are in `reports/eda/muaalem/split_design/`, which is gitignored.

## 8. Next step after approval

Generate the manifest from `segments.jsonl`: one line per accepted Quran clip with `segment_uid`, `reciter_id`, `moshaf_id`, revision and split, which is small enough to avoid duplicating text and annotations. Tests should assert:
- reciter disjointness;
- the expected per-split counts from §3;
- exclusion of quarantined and non-Quran clips.

## 9. Decisions requiring user approval

1. **Allocation:** A (recommended), B, or another assignment.
2. **Basmala words `S:1:1`–`S:1:4`:** they have no Quran clip. Options:
   - map the dataset's `has_bismillah` non-Quran clips onto them (the deferred option (b) of `D-017`);
   - exclude them from passage-alignment training and evaluation.

   They are 148 of the 2,456 Juz 30 passage words (6%) and occur at every Surah start, so this matters for passage-following.
3. **109:1:** exclude it from evaluation, or fix it later through a reviewed correction rule. `D-019` currently forbids auto-correction.
4. **Grouped k-fold during development:** use it in addition to the fixed validation set, or not.
5. **Reciter 0's weight in training:** decide later, at training time.

## 10. Approved split and manifest (2026-12-17)

### Approved decisions (`docs/DECISIONS.md`)

| ID | Decision |
|---|---|
| D-021 | Allocation A, exactly as in §3. Reciters are assigned whole, with all their Mushafs. |
| D-022 | Separate Basmala clips are not mapped to Quran word IDs. All non-Quran clips are excluded. The Phase 1 Basmala words are unchanged. |
| D-023 | 109:1 is unavailable for MVP evaluation. Nothing is corrected or substituted. |
| D-024 | The validation reciters are fixed. No grouped k-fold. |

### Implementation

- **Code:** `ml/data/mualem_split.py` (new; the adapter and Phase 1 code are unchanged). Tests: `ml/tests/test_mualem_split.py`.
- **Command:** `.venv\Scripts\python.exe -m ml.data.mualem_split --expect 208573 31730 42145`. `--expect` makes the run fail if the derived counts differ; the counts are never adjusted.
- **Input:** the existing adapter output, read only and not regenerated:
  - `data/processed/muaalem/segments.jsonl`, SHA-256 `577a0647…` as recorded in the summary;
  - `quarantine.jsonl`.
- **Output** in `data/processed/muaalem/` (gitignored):
  - `mualem_split_v1.jsonl`: 282,448 lines, 188 MB, SHA-256 `1578140aed4f94f91ce0c9bb9e33d391bc9551217252c31e7b5454fb4012c887`;
  - `mualem_split_v1.summary.json`: counts, allocation, exclusions, unavailable Ayahs, source and manifest hashes.

### Manifest schema

One JSON object per accepted Quran clip, fields in this order. Every value is copied from the adapter record, apart from `split` and `source_line`.

| Field | Source / meaning |
|---|---|
| `split` | `train`, `validation` or `test`, from `reciter_id` under D-021 |
| `segment_uid` | adapter `segment_uid` (`dataset@revision:moshaf_id:segment_index`) |
| `source_line` | 1-based line number of the record in `segments.jsonl` |
| `dataset_id`, `dataset_revision`, `moshaf_id`, `segment_index` | adapter `audio_ref` |
| `reciter_id` | adapter `reciter_id` |
| `surah_number`, `ayah_number`, `start_word_id`, `end_word_id`, `word_ids` | adapter word mapping (Phase 1 `surah:ayah:word` IDs) |
| `source_time_s`, `duration_s` | clip start and end in the source Surah file, and clip length |
| `text_verification` | always `exact_match` |
| `license_status` | always `NOT_APPROVED` |

- **Not included:** no audio, no dataset text, no phonemes or `sifat`.
- **Ordering:** entries are sorted by split (train, validation, test), then `segment_uid`.
- **Deterministic:** no timestamps are written.

### Results

| Split | Entries (derived) | Expected | Reciters | Hours |
|---|---|---|---|---|
| Train | 208,573 | 208,573 | 0, 2, 3, 6, 7, 9, 11, 13, 19, 22, 25, 26, 28, 29, 30 | 635.64 |
| Validation | 31,730 | 31,730 | 4, 12, 27 | 90.03 |
| Test | 42,145 | 42,145 | 1, 5, 8, 24 | 115.10 |
| **Total** | **282,448** | 282,448 | 22 | 840.77 |

**Excluded:** 3,454 non-Quran clips and 635 quarantined rows. No quarantined `segment_uid` appears in the manifest, and no entry covers 109:1.

**Validation** (`validate_manifest`, run on every generation):
- Every accepted Quran record appears exactly once, at its own source line.
- Each reciter, and each Mushaf, appears in exactly one split, and that split is the approved one.
- Dataset ID and revision are `8e3fe50…` for every entry, and each `segment_uid` matches its reference.
- Every word ID resolves in the frozen Phase 1 corpus and lies inside the entry's Ayah.
- No entry maps onto Basmala words `S:1:1`–`S:1:4` of Surahs other than 1 and 9. Al-Fatiha 1:1 is an ordinary Ayah.
- `license_status` is `NOT_APPROVED`.

**Determinism:** regenerating into a separate directory gave byte-identical manifest and summary files. The temporary copy was deleted.

**Tests:** `ml/tests/test_mualem_split.py` has 19 tests:
- 18 use small synthetic records with real word IDs;
- 1 checks the real summary against the expected counts and the manifest and source hashes, and is skipped if the manifest has not been generated.

Full suite: 112 passed. Ruff and Black pass on both new files.

### Known limitations

- Basmala words `S:1:1`–`S:1:4` of Surahs other than 1 and 9 are not covered (D-022).
- 109:1 is unavailable (D-023).
- 467 two-Ayah clips stay quarantined (D-020), which lowers some reciters' coverage (§2).
- Test results generalise only to expert, male, murattal Hafs reciters (§5).
- The manifest is tied to the current `segments.jsonl` through its SHA-256. If the adapter output is regenerated, the manifest must be regenerated and re-validated.
- **The dataset is NOT approved for commercial training.** Training is a separate task that needs both licensing approval and the user's go-ahead.

