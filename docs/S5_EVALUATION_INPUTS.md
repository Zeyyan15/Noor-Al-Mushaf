# S5: Evaluation Input Builders

Implementation Phase 2 foundation task S5 (`docs/PHASE2_READINESS_REVIEW.md` §2). Implemented 2026-12-25; **awaiting review**.

Code: `ml/acoustic/eval_inputs.py`. Tests: `ml/tests/test_acoustic_eval_inputs.py`. Design reference: `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §4.2 and §5.2–5.3. Split rules: `D-021` to `D-024` (`docs/MUALEM_SPLIT_DESIGN.md`).

> **Metadata only.** The builders read the frozen split manifest (`data/processed/muaalem/mualem_split_v1.jsonl`), its summary, the quarantine list and the frozen Tanzil corpus. They never open, decode or point to an audio file: a record names a clip only by its `segment_uid`.
>
> **Not a rights determination.** Muaalem stays **`INVESTIGATE — NOT APPROVED`**. Building inputs from manifest metadata does not authorise using the audio for evaluation or training, and every record carries `license_status: NOT_APPROVED`.
>
> **Not an accuracy result.** These are inputs. No model was run.

## 1. What is built

| Builder | Output | Design task |
|---|---|---|
| `build_t1_inputs(rows, …)` | one `ClipInput` per accepted manifest row, plus an `Exclusion` for every other row, plus a report | T1 offline clip localisation |
| `build_t2_streams(records)` | one `StreamSpec` per (split, reciter, Mushaf, Surah) with at least 2 clips, in recitation order | T2 simulated continuous recitation |
| `build_t2_variants(records, seed=…)` | T2-skip, T2-sub and T2-restart streams, plus a `VariantSkip` for each group that cannot give one | T2 variants |
| `build_t3_inputs(records, catalog=…)` | `OffPassageInput` pairs (clip + a wrong MVP passage), plus an `OffPassageSkip` where no safe negative exists | T3 off-passage rejection |
| `python -m ml.acoustic.eval_inputs` | the T1 report for the real manifest, as JSON (refuses to write under `data/`) | — |

Options:
- `scope`: `all` (default; non-MVP Surahs kept and flagged `is_mvp=false`) or `mvp` (Al-Fatiha and Surahs 78–114 only).
- `passage_mode`: `surah` (default; the clip's own Surah, the MVP passage) or `juz30` (the whole of Juz 30, 78:1–114:6, the secondary passage).
- `inventory`: the S1 unit set, `ar-letters-v1` (default) or `ar-letters-diacritics-v1`.

## 2. T1 record schema (`ClipInput`)

| Field | Meaning |
|---|---|
| `split`, `reciter_id`, `moshaf_id` | from the manifest; the reciter is checked against the frozen allocation |
| `segment_uid`, `source_line`, `segment_index` | the clip reference (`dataset@revision:moshaf:segment_index`); no audio path |
| `surah_number`, `ayah_number`, `is_mvp` | the clip's Ayah; whether its Surah is Al-Fatiha or Juz 30 |
| `passage_id` | the reference passage, in the Phase 1 format, e.g. `112:1-112:4` or `78:1-114:6` |
| `word_ids` | the manifest's stable word IDs (`surah:ayah:word`), unchanged |
| `positions`, `start_position`, `end_position` | zero-based passage positions (`D-005`), taken from the frozen passage map, never recomputed |
| `start_word_id`, `end_word_id` | reference endpoints for T1 scoring |
| `source_time_s`, `duration_s` | timing metadata from the manifest |
| `timing_discrepancy_s` | \|(end − start) − `duration_s`\|. The two are separate dataset fields; a disagreement is recorded, not excluded (§4) |
| `inventory_id`, `unit_ids`, `unit_positions`, `min_frames` | the S2 CTC target of exactly the clip's words (`build_ctc_target(passage, inventory, positions=…)`), with each unit's source position (`-1` for a separator) |
| `follows_unvoiced_basmala` | the clip starts at the first word after the Basmala of Ayah 1 (Surahs other than 1 and 9) |
| `identical_copy_ayahs`, `expected_outcome` | if the clip lies entirely inside one copy of an identical-Ayah group in its passage: the copies' Ayah IDs and `UNCERTAIN_IDENTICAL_AYAH`; otherwise `()` and `POSITION_AVAILABLE` |
| `license_status` | always `NOT_APPROVED` |

Records are sorted by split, reciter, Mushaf, Surah, Ayah, start position, `segment_index`, `segment_uid`.

### Passage scoring rules (`PassageInfo`)

Each reference passage lists:
- `unscored_positions` and their reasons:
  - **Basmala words** `S:1:1`–`S:1:4` of Surahs other than 1 and 9: no audio exists (`D-022`);
  - **109:1** (its words after the Basmala): unavailable for every reciter (`D-019`, `D-023`);
- `optional_prefix_positions`: the unvoiced Basmala words, which a tracker may skip (design §4.2 item 3);
- `identical_ayah_groups`: from the A4 index (`build_identical_ayah_index`, used read-only). In single-Surah passages the four within-Surah `D-027` pairs appear. In the Juz 30 passage all six pairs appear, including 79:33/80:32 and 82:13/83:22.

These words stay in the passage, so positions and word IDs are never shifted; they are only excluded from scoring.

## 3. Exclusions

No row is dropped silently. The report checks `rows_read == included + excluded`, and each exclusion keeps its split, `segment_uid`, source line, reason code and a short detail. Checks run in this order, and the first failure decides the reason:

| Reason code | When |
|---|---|
| `malformed_record` | invalid JSON, a missing field, or a wrong type |
| `duplicate_segment_uid` | the `segment_uid` was already used (the first row is kept) |
| `provenance_mismatch` | dataset, revision or licence status differ from the frozen manifest, or the `segment_uid` does not match its parts |
| `unknown_split` | split is not `train`, `validation` or `test` |
| `unknown_reciter` | the reciter is not in the frozen allocation |
| `split_mismatch` | the reciter belongs to a different split |
| `quarantined` | listed in the adapter quarantine file |
| `text_not_verified` | `text_verification` is not `exact_match` |
| `invalid_timing` | malformed `source_time_s`, a non-increasing interval, or `duration_s` ≤ 0 |
| `no_word_ids` | empty word list |
| `unknown_word_id` | a word ID is not in the frozen corpus |
| `start_end_mismatch` | `start_word_id`/`end_word_id` differ from the word list |
| `words_outside_ayah` | a word ID is outside the row's Ayah |
| `unscored_words` | mapped onto Basmala words (`D-022`) or onto 109:1 (`D-023`) |
| `outside_scope` | `scope=mvp` and the Surah is not an MVP Surah |
| `unsupported_passage` | no passage of the chosen mode holds the clip (e.g. Al-Fatiha in `juz30` mode) |
| `non_contiguous_words` | the word IDs are not consecutive words of the passage |
| `target_build_failed` | the S1/S2 target could not be built (e.g. an unsupported character) |

## 4. Results on the real manifest (metadata only, 2026-12-25)

Full pass over all 282,448 manifest rows, about 2.5 minutes on the development laptop. Reports are in `reports/s5/` (gitignored).

| Run | Train | Validation | Test | Excluded |
|---|---|---|---|---|
| `scope=all`, `passage_mode=surah` | 208,573 | 31,730 | 42,145 | **0** |
| `scope=mvp`, `passage_mode=surah` | 11,544 | 1,771 | 2,354 | 266,779 `outside_scope` |
| `scope=mvp`, `passage_mode=juz30` | 11,407 | 1,750 | 2,326 | 266,779 `outside_scope` + 186 `unsupported_passage` (the Al-Fatiha clips) |

- **Every manifest row is a valid T1 record.** The split counts equal the manifest summary (208,573 / 31,730 / 42,145), and each split holds exactly its allocated reciters. That's expected: the manifest builder already removed the 3,454 non-Quran clips and 635 quarantined rows, and no row maps onto Basmala words or 109:1. The quarantine file was re-checked, and no quarantined UID is in the manifest.
- **Identical-Ayah clips** (`expected_outcome = UNCERTAIN_IDENTICAL_AYAH`):
  - MVP, single-Surah passages: train 159, validation 24, test 32, all from the four within-Surah pairs (83:9/83:20 54, 83:23/83:35 53, 84:2/84:5 54, 109:3/109:5 54);
  - Juz 30 passage: train 236, validation 36, test 48, adding the two cross-Surah pairs.
  - `scope=all` also flags repeated Ayahs inside non-MVP Surahs (train 2,583, validation 401, test 526 in total). The rule is generic and nothing is hard-coded.
- **Clips starting right after an unvoiced Basmala** (MVP): train 710, validation 108, test 144.
- **Timing metadata:** 281,688 clips have `timing_discrepancy_s` ≤ 0.01 s; 290 are between 0.01 and 0.1 s; 467 between 0.1 and 1 s; 3 above 1 s (largest 12.46 s). In two validation clips (Mushaf 4.0) the `source_time_s` interval is almost zero while `duration_s` is 12.46 s and 4.94 s, so their source timestamps are unreliable. T1 doesn't use source timestamps, so these clips are kept and flagged. Any later use of `source_time_s` (for example reconstructing T2 gaps, design §5.3) must handle them.
- **Reproducibility:** two independent full runs gave the same digest, `4d63a376…6ccf8e` (`scope=all`, `surah`, `ar-letters-v1`).

## 5. Split integrity

- A row becomes a record only if its reciter belongs to its split under the frozen allocation (`ml.data.mualem_split.SPLIT_RECITERS`). An allocation that assigns a reciter to two splits is refused.
- `load_and_check_allocation` refuses a manifest summary whose allocation differs from the frozen one.
- After every build, `verify_split_integrity` and `verify_report_integrity` check that no reciter, Mushaf or `segment_uid` appears in two splits and that every split holds only its allocated reciters. Given T2 streams and T3 pairs, they also check that no stream or pair crosses splits.
- T2 streams group by (split, reciter, Mushaf, Surah). T2-sub substitutes come from the same reciter and Mushaf. T3 pairs keep the clip's own split and reciter.
- The split manifest is only read. Its SHA-256 (`1578140a…`) is unchanged.

## 6. Determinism

- Output order and the report digest don't depend on input order (tested with shuffled rows).
- The digest covers the builder version, unit set, scope, passage mode, every record's content and every exclusion.
- T2 variants use `random.Random(seed)`, advanced in a fixed group order: the same records and seed always give the same streams.
- T3 negatives start from a hash of the `segment_uid` and walk the MVP Surahs in order.
- No timestamps or machine-specific values are written.

## 7. T2 and T3 details

- **T2 base streams.** The boundary references are each clip's end position, the only times where truth is known. Each clip's relation to the previous one is one of:
  - `contiguous`;
  - `gap` (with the number of words skipped);
  - `overlap` (a restart inside the previous clip);
  - `backward`.
- **T2 variants.**
  - **T2-skip** drops one inner clip, never the first or last.
  - **T2-sub** replaces one clip with a clip of a different, non-neighbouring Ayah of the same Surah from the same reciter and Mushaf. Its boundary reference is what was actually recited.
  - **T2-restart** repeats the previous clip.
  - Groups that are too small, or have no usable substitute, are reported as skips.
- **T3.** The negative passage is another MVP Surah in which the clip's matching text does **not** occur as consecutive words. For example, 79:33 is never paired with Surah 80, which contains the identical 80:32. Non-MVP clips, and clips whose text occurs in every candidate, are reported as skips.

## 8. Limitations and open questions

- **How identical-Ayah clips are scored is not frozen.** T1 marks them `UNCERTAIN_IDENTICAL_AYAH`, but S4's position metric counts any `UNCERTAIN` as not correct. Whether these clips are scored as "correct abstention" or reported separately belongs to the evaluation protocol (S6).
- **T2 timing.** T2 streams carry no inserted-silence lengths or real-time pacing. Those belong to the stream player, which needs audio and is not built. Whether `source_time_s` can reconstruct true gaps is still unconfirmed (design §5.3), and two clips have unreliable source timestamps (§4).
- **T2-sub semantics.** Scoring a substituted clip (what the tracker should do after a wrong-Ayah jump) depends on the §4.4 step-5 policy and belongs to S6.
- **T3 negatives** are single-Surah MVP passages only. Juz 30-wide negatives aren't built.
- **Scale.** With `keep_records=False` a full pass keeps only the report. Keeping all 282,448 records in memory works, but is heavy on the development laptop.
- **Not used yet.** No evaluation was run. These inputs need permitted audio and an approved model (E0), both still blocked.
