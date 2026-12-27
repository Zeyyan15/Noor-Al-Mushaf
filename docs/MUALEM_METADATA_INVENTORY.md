# Muaalem Metadata Inventory

Dataset: `obadx/muaalem-annotated-v3`, revision `8e3fe50ec5efcc4beab054acdbd0178bc690c246`. Prepared 2026-12-25; metadata only.

> **Licensing status: INVESTIGATE — NOT APPROVED.** The dataset card's `mit` tag is uploader metadata, not evidence of rights to the recordings. Research-training permission and the underlying recording rights are unverified (`D-025`, `D-029`; `docs/DATASETS.md`). This inventory authorises no use of the audio.
>
> **How it was prepared.** Only text and metadata files were read:
> - the dataset card (`README.md`, YAML header);
> - the cached Hugging Face file-tree listing;
> - the adapter outputs (`segments.jsonl`, `quarantine.jsonl`, `summary.json`);
> - the split manifest and its summary;
> - the S5 report.
>
> The 11 audio shard Parquet files were **not opened at all**, not even their footers, because a Parquet footer can carry byte statistics of the audio column. Their schema comes from the dataset card, and their sizes from the file system. The two small metadata Parquet tables were not opened either; their fields come from the card. **No audio bytes were accessed.**

## 1. Dataset structure on this machine

Location: `data/raw/muaalem/muaalem-annotated-v3/` (gitignored, `data/raw/`).

```
muaalem-annotated-v3/
├── README.md                      79,029 B  dataset card (YAML features + description)
├── .gitattributes                  2,461 B
├── histogram_all_lengths.png, reciter.png, stats.png   (card figures)
├── moshaf_<id>/                    27 folders, one per Mushaf
│   └── train-NNNNN-of-MMMMM.parquet   audio shards (only 11 retained, see §2)
├── moshaf_metadata/train-00000-of-00001.parquet     31,424 B  (27 rows)
├── reciters_metadata/train-00000-of-00001.parquet    3,647 B  (22 rows)
└── .cache/huggingface/            ~71 MB download cache
    ├── trees/8e3fe50e….json        71,953 B  file listing of the whole revision
    ├── download/**.metadata        small text stubs
    └── download/moshaf_5.0/….incomplete   73,400,320 B  stale partial download (§7)
```

16 of the 27 Mushaf folders are empty: their shards were deleted after the 2026-12-13 to 2026-12-16 verification.

## 2. Shards and metadata files

| Item | Count | Size | Contains audio? |
|---|---|---|---|
| Audio shards in the revision (per the cached file listing) | **211** over **27** Mushafs | 97.34 GB | **yes** (`audio` column, 16 kHz per the card) |
| Audio shards retained locally | **11** (the last shard of Mushafs 0.0, 1.0, 2.1, 5.0, 6.0, 7.0, 8.0, 11.0, 19.0, 24.0, 25.0, holding Juz 30) | 3.65 GB | **yes** |
| `moshaf_metadata` table | 1 file, 27 rows | 31 KB | no (Mushaf attributes only, per the card) |
| `reciters_metadata` table | 1 file, 22 rows | 3.6 KB | no |
| Dataset card and figures | 5 files | ~0.2 MB | no |
| Partial download in the cache | 1 file | 73.4 MB | **yes, partial** (§7) |

- The local size of each of the 11 retained shards matches the file listing exactly, so they are complete.
- The `.incomplete` file is a leftover from an earlier interrupted download. The complete 5.0 shard is present.
- **The retained shards include all four test reciters** (Mushafs 1.0, 5.0, 8.0, 24.0) and 7 train Mushafs. They contain no validation reciter (4, 12, 27).

Shards per Mushaf in the revision (from the file listing):

| Mushaf | Shards | GB | | Mushaf | Shards | GB | | Mushaf | Shards | GB |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 7 | 3.23 | | 3.0 | 6 | 2.89 | | 19.0 | 8 | 3.47 |
| 0.1 | 10 | 4.59 | | 4.0 | 7 | 3.36 | | 22.0 | 7 | 3.24 |
| 0.2 | 12 | 5.63 | | 5.0 | 7 | 3.22 | | 24.0 | 7 | 3.28 |
| 0.3 | 9 | 4.24 | | 6.0 | 10 | 4.54 | | 25.0 | 5 | 1.95 |
| 1.0 | 7 | 3.27 | | 7.0 | 7 | 3.26 | | 26.0 | 8 | 3.50 |
| 2.0 | 12 | 5.79 | | 8.0 | 8 | 3.53 | | 26.1 | 8 | 3.77 |
| 2.1 | 8 | 3.45 | | 9.0 | 7 | 3.22 | | 27.0 | 7 | 3.23 |
| | | | | 11.0 | 6 | 2.77 | | 28.0 | 8 | 3.58 |
| | | | | 12.0 | 8 | 3.84 | | 29.0 | 7 | 3.20 |
| | | | | 13.0 | 8 | 3.91 | | 30.0 | 7 | 3.36 |

## 3. Available metadata fields

### 3.1 Per clip, in the source shards (from the dataset card; not read from the shards)

| Field | Type | Notes |
|---|---|---|
| `audio` | audio, 16 kHz | **audio bytes**, never read here |
| `segment_index` | string | clip ID within the Mushaf, e.g. `001.0001` |
| `tarteel_transcript` | list of strings | ASR transcript supplied by the dataset |
| `moshaf_id`, `moshaf_name` | string | |
| `reciter_id`, `reciter_arabic_name`, `reciter_english_name` | int, string | |
| `sura_or_aya_index`, `index_type` | string | |
| `sample_rate` | int | declared per clip |
| `duration_seconds` | float | |
| `timestamp_seconds` | list | position in the source recording |
| `imlaey`, `uthmani` | string | dataset text, never used as a reference (design §4.2) |
| `has_quran`, `has_istiaatha`, `has_bismillah`, `has_sadaka` | bool | |
| `start_span`, `end_span` | {sura_idx, aya_idx, imlaey, uthmani} | word-offset span |
| `match_ratio` | float | |
| `phonemes` | string | |
| `sifat` | 10 articulation-attribute fields | not used for E1 |

Clip counts on the card: 27 Mushaf configurations, **286,537 clips** in total.

### 3.2 Mushaf and reciter tables (from the card)

- **`moshaf_metadata`** (27 rows, 57 fields), including:
  - IDs and naming: `id`, `reciter_id`, `name`, `rewaya`;
  - recitation and completeness: `recitation_speed`, `segmented_by`, `is_complete`, `is_annotated`, `missing_recitations`, `num_recitations`, `total_duraion_minutes`;
  - provenance: `publisher`, `sources`, `specific_sources`;
  - many recitation-style options (madd lengths, sakt, raa and noon variants).
- **`reciters_metadata`** (22 rows): `id`, `arabic_name`, `english_name`, `country_code`, `moshaf_set_ids`.

### 3.3 Project files derived from the metadata (`data/processed/muaalem/`)

| File | Records | Fields |
|---|---|---|
| `segments.jsonl` (adapter, accepted) | **285,902** (282,448 Quran + 3,454 non-Quran) | `segment_uid`, `audio_ref`, `reciter_id`, `moshaf_id`, `segment_kind`, `non_quran_flags`, `surah_number`, `ayah_number`, `start_word_id`, `end_word_id`, `word_ids`, `basmala_offset`, `source_time_s`, `duration_s`, `text_verification`, `annotations` (`dataset_uthmani`, `asr_transcript`, `match_ratio`), `license_status`, `word_timing` |
| `quarantine.jsonl` (adapter, rejected) | **635** | `segment_uid`, `moshaf_id`, `segment_index`, `reason`, `detail` |
| `summary.json` (adapter) | totals | counts per outcome |
| `mualem_split_v1.jsonl` (split manifest) | **282,448** | `split`, `segment_uid`, `source_line`, `dataset_id`, `dataset_revision`, `moshaf_id`, `segment_index`, `reciter_id`, `surah_number`, `ayah_number`, `start_word_id`, `end_word_id`, `word_ids`, `source_time_s`, `duration_s`, `text_verification`, `license_status` |
| `mualem_split_v1.summary.json` | totals | allocation, per-split entries, reciters, Mushafs, hours, exclusions, source and manifest hashes |

- `audio_ref` is a **logical** reference only (dataset, revision, Mushaf, segment index): no bytes, file name or row number.
- `word_timing` is `null` for every record.

## 4. Reciter allocation (`D-021`; frozen in `ml/data/mualem_split.py`)

| Split | Reciters | Mushafs | Clips | Hours |
|---|---|---|---|---|
| Train | 0, 2, 3, 6, 7, 9, 11, 13, 19, 22, 25, 26, 28, 29, 30 | 20 (0.0–0.3, 2.0, 2.1, 3.0, 6.0, 7.0, 9.0, 11.0, 13.0, 19.0, 22.0, 25.0, 26.0, 26.1, 28.0, 29.0, 30.0) | 208,573 | 635.64 |
| Validation | 4, 12, 27 | 3 (4.0, 12.0, 27.0) | 31,730 | 90.03 |
| Test | 1, 5, 8, 24 | 4 (1.0, 5.0, 8.0, 24.0) | 42,145 | 115.10 |

- Per reciter, validation: 4 has 10,876 clips, 12 has 9,763 and 27 has 11,091.
- Per reciter, test: 1 has 10,821, 5 has 11,364, 8 has 10,212 and 24 has 9,748.
- Reciters with several Mushafs: 0 (four), 2 (two) and 26 (two), all in train.
- Every split covers all 114 Surahs.

## 5. Count verification (2026-12-25)

| Check | Documented | Measured | Result |
|---|---|---|---|
| Audio shards / size | 211 / 97.34 GB (`docs/DATASETS.md`) | 211 / 97.34 GB (file listing) | ✅ |
| Clips in the revision | 286,537 | 286,537 (card); 286,537 rows (adapter summary) | ✅ |
| Accepted Quran / non-Quran | 282,448 / 3,454 | 282,448 / 3,454 (`segments.jsonl`) | ✅ |
| Quarantined | 635 = 467 two-Ayah + 80 offset + 58 multi-Ayah + 30 text mismatch | 635, same breakdown | ✅ |
| Accounting | rows = accepted + quarantined | 285,902 + 635 = 286,537 | ✅ |
| Manifest entries | 282,448 | 282,448 | ✅ |
| Split entries and hours | 208,573 / 31,730 / 42,145; 635.64 / 90.03 / 115.10 h | identical, recomputed from the manifest | ✅ |
| Reciter and Mushaf sets per split | summary allocation = frozen allocation | identical; no reciter or Mushaf in two splits | ✅ |
| Text verification / licence on every row | `exact_match` / `NOT_APPROVED` | all 282,448 rows | ✅ |
| Manifest SHA-256 | `1578140a…` | `1578140a…` | ✅ |
| `segments.jsonl` / `quarantine.jsonl` SHA-256 (as recorded in the manifest summary) | `28b7928d…` / `a94bd195…` | same | ✅ |
| Retained shard sizes | match listing | all 11 match | ✅ |
| S5 T1 records (rerun 2026-12-25, manifest metadata only) | 282,448 records, 0 exclusions, digest `4d63a376…` | 282,448 records (208,573 / 31,730 / 42,145), 0 exclusions, digest `4d63a376…6ccf8e` | ✅ |
| Reciter rows | 22 reciters in the allocation | 22 rows in `reciters_metadata` (card) | ✅ |

## 6. Known exclusions and limitations

**Exclusions** (already applied when the manifest was built; `D-019`–`D-023`):
- **3,454 non-Quran clips** (Isti'adha, separate Basmala, Sadaqa) are excluded and not mapped to word IDs (`D-022`).
- **635 quarantined clips** are excluded. The largest group is 467 two-Ayah clips pending validation (`D-020`).
- **Basmala words** `S:1:1`–`S:1:4` of Surahs other than 1 and 9 have no audio (`D-022`). They are unscored (S5, S6).
- **109:1 has no accepted clip** in any Mushaf, because the dataset's word offsets are out of range (`D-019`, `D-023`). It is unscored.

**Limitations:**
- **Population.** The reciters are adult male expert reciters (design §5.8.1). The metadata has no gender or age field and no recording-condition fields.
- **Small test set.** 4 test reciters and 3 validation reciters give wide reciter-level intervals (S6 §10).
- **Timestamps.** 3 clips have source timestamps that disagree with their duration by more than 1 s. In 2 validation clips (Mushaf 4.0) the source interval is near zero, so their timestamps are unreliable (S5 §4).
- **References.** Manifest word ranges are dataset-derived and adapter-verified, **not manually verified**. They can't serve as the S6 headline reference.
- **Dataset text** (`imlaey`, `uthmani`, `tarteel_transcript`) is kept only as annotation. It is never used as a reference; the reference is always Tanzil.

## 7. Problems found

1. **A stale partial download with audio bytes**: `.cache/huggingface/download/moshaf_5.0/…incomplete` (73.4 MB), left by an interrupted download. It was not opened or deleted. Removing it is a cleanup decision that belongs with S7 (§8.3 and §9 Q1).
2. **No physical locator in the manifest.** `segment_uid` and `audio_ref` name the Mushaf and segment index, but not the shard file and row. Finding a clip's audio would mean scanning the shards' `segment_index` column, which is itself shard access and must wait for permission (§9).
3. **No word timing.** `word_timing` is `null` for every record. The S6 headline needs manual word references, which don't exist yet.
4. **Retained audio includes the test reciters.** This doesn't affect the split, but test audio sits on disk under `NOT APPROVED` status. Keep or delete is open (S7 §9 Q1).
5. **Unreliable timestamps** in a few clips (§6).

No count mismatch was found.

## 8. Missing metadata needed later (not available now)

| Needed for | Missing item | How it could be obtained (only after permission) |
|---|---|---|
| Loading a clip's audio | shard file name and row index per `segment_uid` | an index built by reading only the `segment_index` column of each shard, once access is permitted |
| Audio checks | verified sample rate, channel count, decoded sample count and true duration per clip (the card declares 16 kHz; the adapter output doesn't carry `sample_rate`) | decoding during an approved processing step |
| Integrity and deletion (S7 §7.3) | per-clip or per-shard audio content hash in the storage manifest | at download or processing time (shard SHA-256 values were checked during verification but not stored per file) |
| S6 headline | **manually verified word references** at scoring timestamps, and the scoring-time schedule itself | manual annotation (S6 Q8) and a user decision (S6 Q1a) |
| T2 realism | reliable gap lengths between clips; pause annotations inside clips | unconfirmed whether `source_time_s` can provide gaps (design §5.3) |
| Rights investigation | per-Mushaf source URL and rights holder | the `publisher`, `sources` and `specific_sources` fields exist in `moshaf_metadata` but are not in the manifest; rights themselves need the dataset authors and rights holders (`docs/AUDIO_DATASET_INQUIRY.md`) |
| Error analysis | recitation pace per clip (Mushaf-level `recitation_speed` exists but isn't joined to the manifest); speaker demographics; recording conditions | joining `moshaf_metadata` (metadata only); demographics and conditions don't exist in this dataset |
| Off-passage negatives from non-Quran clips | split membership of the 3,454 non-Quran clips | needs a separate approved decision (design §5.1) |

## 9. Tasks that must wait for permission

All of these need the recorded research permission (P-R), and, for training, P-T, plus the user's explicit approval of each step (`D-025`, `D-029`; S7 §4.1):
- opening, decoding or reading any column of the audio shards, including building the shard/row locator index;
- re-downloading any shard, or downloading validation or test audio;
- verifying sample rates, durations or audio hashes from the audio;
- manual word annotation of any clip;
- any evaluation (E0 onward) or training (E1 onward);
- using the retained subset for anything;
- deciding to keep or delete the retained subset and the partial download (a user decision, S7 §9 Q1).

Allowed meanwhile (metadata only, already done or possible):
- reading the manifest, adapter outputs, card and file listing;
- S5 input building;
- joining Mushaf-level metadata, once the small metadata tables' use is approved. They are metadata, but they come from the same unapproved dataset.
