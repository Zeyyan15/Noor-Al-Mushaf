# Muaalem Annotated v3 — Schema Analysis and Integration Design

Phase 2, Step 1. Inspected 2026-12-13.

**Dataset:** `obadx/muaalem-annotated-v3`. https://huggingface.co/datasets/obadx/muaalem-annotated-v3
**Revision inspected:** commit `8e3fe50ec5efcc4beab054acdbd0178bc690c246` (last modified 2025-09-04).
**Licensing status:** NOT APPROVED for commercial training (see §9 and `docs/DATASETS.md`, `docs/AUDIO_DATASET_INQUIRY.md`).

## How this was inspected

No audio was downloaded or loaded, and no parquet file was downloaded. The sources read were text and JSON only:

| Source | URL |
|---|---|
| Dataset card (YAML features and body) | https://huggingface.co/datasets/obadx/muaalem-annotated-v3/raw/main/README.md |
| Repository metadata | https://huggingface.co/api/datasets/obadx/muaalem-annotated-v3 |
| File listing | https://huggingface.co/api/datasets/obadx/muaalem-annotated-v3/tree/main?recursive=true |
| Configs and splits | https://datasets-server.huggingface.co/splits?dataset=obadx/muaalem-annotated-v3 |
| Feature definitions | https://datasets-server.huggingface.co/info?dataset=obadx/muaalem-annotated-v3&config=moshaf_0.0 |
| Row samples (text fields only; the `audio` column was discarded unread) | `https://datasets-server.huggingface.co/rows?dataset=obadx/muaalem-annotated-v3&config=moshaf_0.0&split=train&offset={0,9,8990}&length={4,25,4}` |

The 33 sampled rows are all from one Mushaf (`moshaf_0.0`, Al-Husari). Observations from them are labelled **OBSERVED (sample)**. Anything stated by the card is labelled **DOCUMENTED**. Anything neither documented nor observed is labelled **UNKNOWN**.

## 1. Repository structure and file types

**DOCUMENTED / verified from the file listing:**

- 218 files: 213 `.parquet`, 3 `.png` (stats charts), `README.md`, `.gitattributes`. The parquet files total ≈97.3 GB; the API `usedStorage` of ≈126 GB includes history.
- 29 configs, one directory each:
  - `moshaf_<id>`: 27 configs, one per complete Mushaf recording (IDs 0.0, 0.1, 0.2, 0.3, 1.0, 2.0, 2.1, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0, 12.0, 13.0, 19.0, 22.0, 24.0, 25.0, 26.0, 26.1, 27.0, 28.0, 29.0, 30.0). Each is sharded into 5–12 parquet files (`moshaf_<id>/train-0000N-of-0000M.parquet`).
  - `moshaf_metadata`: 27 rows, one per Mushaf.
  - `reciters_metadata`: 22 rows, one per reciter.
- Audio is embedded inside the parquet files (HF `Audio` feature, 16 kHz). There are no separate audio files.
- Total: 286,537 segments, 847.99 hours (card statistics table; the per-config sums match).

## 2. Metadata fields and feature definitions

### 2a. Segment configs (`moshaf_<id>`)

All 27 configs share the identical 24-field schema (verified from the card YAML).

| Field | Type (verified) | Card description (Arabic, paraphrased) |
|---|---|---|
| `audio` | Audio, 16 kHz (mono per card) | audio clip |
| `segment_index` | string | unique segment ID |
| `tarteel_transcript` | list[string] | recited text |
| `moshaf_id` | string | Mushaf ID |
| `moshaf_name` | string | Mushaf name |
| `reciter_id` | int32 | reciter ID |
| `reciter_arabic_name` | string | reciter name (Arabic) |
| `reciter_english_name` | string | reciter name (English) |
| `sura_or_aya_index` | string | Surah or Ayah number |
| `index_type` | string | index type (Surah or Ayah) |
| `sample_rate` | int32 | sample rate |
| `duration_seconds` | float32 | segment duration (s) |
| `timestamp_seconds` | list[float32] | segment timestamps |
| `imlaey` | string | Imla'i (standard-spelling) text |
| `uthmani` | string | Uthmani text |
| `has_quran` | bool | contains Quran? |
| `has_istiaatha` | bool | contains Isti'adha? |
| `has_bismillah` | bool | contains Basmala? |
| `has_sadaka` | bool | contains "Sadaqa" (closing phrase)? |
| `start_span` | struct {`sura_idx`, `aya_idx`, `imlaey`, `uthmani`} (all int32) | start of range |
| `end_span` | struct (same fields) | end of range |
| `match_ratio` | float32 | match ratio (quality) |
| `phonemes` | string | phonetic transcription (Quran Phonetic Script via `quran-transcript`) |
| `sifat` | list[struct] with 11 string fields: `phonemes`, `ghonna`, `hams_or_jahr`, `istitala`, `itbaq`, `qalqla`, `safeer`, `shidda_or_rakhawa`, `tafashie`, `tafkheem_or_taqeeq`, `tikraar` | articulation attributes |

### 2b. `moshaf_metadata` (57 fields)

Main fields: `id`, `name`, `reciter_id`, `reciter_arabic_name`, `reciter_english_name`, `rewaya`, `recitation_speed`, `publisher`, `sources`, `specific_sources`, `segmented_by`, `is_complete`, `is_annotated`, `is_downloaded`, `num_recitations`, `missing_recitations`, `total_duraion_minutes` (sic), `total_size_mb`, `alias_start_sec`, `path`, `comments`.

There are also ≈35 Hafs recitation-variant attributes (e.g. `madd_monfasel_len`, `madd_mottasel_len`, `madd_aared_len`, `takbeer`, `sakt_iwaja`, `sakt_man_raq`, `sakt_bal_ran`, `meem_aal_imran`, `between_anfal_and_tawba`, `raa_firq`, …), documented in the card's "وصف أوجه حفص" table. **There is no license or copyright field.**

### 2c. `reciters_metadata` (5 fields)

`id` (int32), `arabic_name`, `english_name`, `country_code`, `moshaf_set_ids` (string).

## 3. Annotation structure (OBSERVED, sample)

Values seen in the sampled rows:

- **`segment_index`** has the form `SSS.NNNN`: Surah number plus the segment ordinal within that Surah's audio file (e.g. `002.0015`).
- **`index_type`** was `"sura"` in every sampled row, and `sura_or_aya_index` held the 3-digit Surah number. This is consistent with source audio supplied as one file per Surah. Whether `"aya"` occurs in other Mushafs is **UNKNOWN**.
- **`timestamp_seconds`** was a 2-element `[start, end]` within the source Surah file. `end − start ≈ duration_seconds`. Neighbouring segments overlap by up to ≈0.4 s (e.g. `002.0002` ends at 14.83 s and `002.0003` starts at 14.55 s), which is consistent with segment padding. It is **not** a word-level timestamp list.
- **`start_span` / `end_span`** (observed pattern, not documented):
  - `uthmani` and `imlaey` behave as **0-based word offsets within the Ayah, with `end_span` exclusive**. Examples: 1:1 spans 0→4 for 4 words; 2:2 is split into 0→5 and 5→7; 2:20 into 0→13, 13→19, 19→25.
  - In every sample the `imlaey` and `uthmani` offsets were equal. Whether they ever differ is **UNKNOWN**; the paper notes the two scripts can be misaligned.
  - Segments can cover **part of an Ayah**.
  - In every sample `start_span.aya_idx == end_span.aya_idx`. Whether a segment can **span more than one Ayah** is **UNKNOWN**.
  - Non-Quran segments (e.g. Isti'adha, `001.0000`) have `start_span = end_span = null`, `has_quran = false`.
- **`uthmani`** is the reference Quran text for the span. Of the 32 sampled Quran segments (1:1–1:3, 2:1–2:20, 96:10–96:13), **31 were byte-identical** to the Tanzil words at the same offsets in our frozen Phase 1 corpus. The one mismatch is **2:1**, explained by the Basmala offset below. This sample does not prove agreement across all 286,537 rows.
- **Basmala offset (verified against the frozen corpus):**
  - In our frozen Tanzil text, Ayah 1 of every Surah except 1 and 9 (112 Ayahs) **begins with the four Basmala words**. In Surahs 95 and 97 the first word is spelled `بِّسْمِ`, with a shadda.
  - So in Noor-Al-Mushaf `2:1:1`–`2:1:4` are the Basmala and `2:1:5` is `الٓمٓ`.
  - The dataset's `2:1` segment (`002.0001`) has `uthmani = "الٓمٓ"` with span 0→1: **its word offsets exclude the Basmala**.
  - Within the MVP Juz 30 passage (Surahs 78–114) this affects **37 Ayahs and 148 Basmala words**.
  - Whether the dataset puts Basmala audio in separate `has_bismillah` segments, and how those are spanned, is **UNKNOWN**: none was seen in the sample.
- **`tarteel_transcript`** is a one-element list holding a different, ASR-style string (from the Tarteel Whisper model per the paper). It sometimes differs from the Quran text (e.g. 96:12 `أَو أَمَرَ بِالتَّقوىٰ`). **It is a model output, not a verified transcript.**
- **`match_ratio`** was 1.0 in every sample. Its distribution across the dataset is **UNKNOWN**.
- **`phonemes`** is a Quran Phonetic Script string for the span. **`sifat`** is a list of per-phoneme-group attribute records (10–19 entries per sampled segment).

## 4. Available fields by category

| Category | Available? | Fields |
|---|---|---|
| Transcript | Yes: reference text and ASR text | `uthmani` (reference), `imlaey` (reference, standard spelling), `tarteel_transcript` (ASR output) |
| Phonetic | Yes | `phonemes`, `sifat` (11 attributes) |
| Surah / Ayah | Yes | `start_span.sura_idx/aya_idx`, `end_span.sura_idx/aya_idx`; `sura_or_aya_index` |
| Word range within Ayah | Yes (inferred semantics) | `start_span.uthmani`, `end_span.uthmani` |
| Reciter | Yes | `reciter_id`, names; `reciters_metadata.country_code` |
| Mushaf / recitation style | Yes | `moshaf_id`, `moshaf_name`; `moshaf_metadata.recitation_speed` and Hafs variant attributes |
| Segment timing | Yes, segment-level only | `timestamp_seconds` [start, end] in the source file; `duration_seconds` |
| Word-level timing | **No** | Not present |
| Phoneme-level timing | **No** | `sifat` has no times |
| Speaker gender/age | **No** field | Paper states all reciters are expert males (paper-reported, not a field) |
| Recording source/provenance | Mushaf level only | `moshaf_metadata.publisher`, `sources`, `specific_sources` |

## 5. Splits

**Only a `train` split exists in every config** (verified from the splits endpoint and the card YAML). There are no validation or test splits.

The paper reports that it held out Mushafs 19.0, 29.0 and 30.0 for testing. This is paper-reported, not encoded in the dataset. Noor-Al-Mushaf must define its own split, **reciter-disjoint by `reciter_id`**. Reciter 0 (Al-Husari) has 4 Mushafs and reciters 2 and 26 have 2 each, so splitting by Mushaf alone would leak speakers between splits.

## 6. Word-level vs utterance-level information

- **Annotations are utterance (segment)-level**, at pause (waqf) boundaries.
- Each segment carries a **word range** (Ayah plus word offsets), so we know *which* words a clip contains.
- There is **no timing for individual words** inside a segment.
- Word-level timestamps would have to be produced by forced alignment. Any such output is *derived*, must be labelled as model output, and must never be presented as ground truth.

## 7. Mapping to Noor-Al-Mushaf's internal representation

| Noor-Al-Mushaf concept (frozen Phase 1) | Dataset source | Mapping |
|---|---|---|
| Canonical display text (`WordRecord.display_text`, Tanzil) | none | **Never taken from the dataset.** Always from `ml/data/quran_words.py`. |
| Global word ID `surah:ayah:word` (1-based) | `start_span`, `end_span` | With `k = 4` for Ayah 1 of Surahs other than 1 and 9 (Basmala offset), otherwise `k = 0`: first word = `f"{sura_idx}:{aya_idx}:{start_span.uthmani + k + 1}"`; last word (inclusive) = `f"{sura_idx}:{aya_idx}:{end_span.uthmani + k}"`. This assumes the observed 0-based, end-exclusive semantics, and the offset rule needs approval (see §8, item 1). |
| Passage position (0-based) | derived | Resolve word IDs with `get_position_by_word_id()` on a passage from `assemble_passage()`. |
| `text_norm` | none | Computed from Tanzil only (`normalize_arabic_text`). Dataset `imlaey`/`uthmani` are used **only for verification**. |
| MVP scope (Surah 1, 78–114) | `start_span.sura_idx` | Filter with `is_mvp_surah()`. |
| Reciter / speaker | `reciter_id` | Speaker key for reciter-disjoint splits. |
| Audio reference | (`moshaf_id`, `segment_index`) | Stored as an external reference with the dataset revision; never copied into the repository. |

## 8. Missing fields and conversion challenges

0. **Basmala convention mismatch (needs a decision before any adapter work).** Our frozen Phase 1 word IDs count the Basmala as words 1–4 of Ayah 1 for 112 Surahs, because Tanzil prefixes it. The dataset's offsets do not include it, and many external word-by-word references number words without it too. Options:
   - (a) keep the Phase 1 IDs and apply a +4 offset in the adapter for those Ayahs;
   - (b) map dataset Basmala segments onto `S:1:1`–`S:1:4`;
   - (c) revisit the Phase 1 convention, which would mean un-freezing Step 3.

   Recommendation: (a), plus (b) once Basmala segments are observed. This keeps Phase 1 frozen. It should be recorded in `docs/DECISIONS.md` **only after user approval**.
1. **Span semantics are inferred, not documented.** The 0-based, end-exclusive word offsets are observed in one Mushaf only. They must be validated across all configs before relying on them.
2. **Text agreement with Tanzil is sample-verified only.** A mismatch (different tokenisation, a variant character, or Imla'i vs Uthmani offset drift) must reject the record, not adjust our canonical text.
3. **Possible multi-Ayah segments** (UNKNOWN). The adapter must handle `start_span.aya_idx ≠ end_span.aya_idx` (and a Surah change) correctly, or reject it explicitly.
4. **Non-Quran segments:** Isti'adha, Sadaqa, and a Basmala recited before Surahs other than 1 and 9. These are not Tanzil Ayah words (Tanzil 1:1 is the only Basmala Ayah). They need a separate `non_quran` category with no word IDs.
5. **No word-level or phoneme-level timestamps.** Any word timing must be derived and labelled as derived.
6. **Overlapping segment boundaries** (padding). Timestamps refer to the original Surah file, not to a continuous timeline of clips.
7. **`tarteel_transcript` is ASR output** and must not be used as ground truth.
8. **Phonemes reflect Mushaf-specific recitation choices** (madd lengths, sakt and so on, from `moshaf_metadata`). The same text can have different phoneme strings across Mushafs.
9. **No predefined splits.** A reciter-disjoint split must be designed.
10. **Single riwayah (Hafs) and male-only reciters** (paper-reported): generalisation risk for female, child and learner voices.
11. **No per-recording license, consent or provenance field** at segment level. Provenance is Mushaf-level only.
12. **Full-dataset validation needs a method that reads text columns without fetching audio**, for example paging the datasets-server `/rows` endpoint, or remote parquet reads limited to the text columns. Which method to use needs approval, because parquet pages contain embedded audio.

## 9. Licensing restrictions and unresolved questions

- The dataset is tagged `mit` by the uploader. The authors' project page says "All rights reserved".
- The audio was sourced from IslamWay (23 Mushafs), MP3Quran and Zekr. `zekr.online` terms restrict reuse to personal non-commercial use. No consent or rights-holder permission was found. Full details: `docs/AUDIO_DATASET_INQUIRY.md` and the Upstream Recording Source investigation in `docs/DATASETS.md`.
- **Not approved for commercial training. No commercial permission is claimed.**
- Allowed now: schema analysis and design using public metadata.
- Not allowed until licensing is resolved and the user approves: downloading audio, building training sets, and training or fine-tuning.
- Open questions: rights in each recording; whether commercial AI training is permitted; redistribution and commercial model deployment; reciter consent; which license (MIT tag or "All rights reserved") governs the audio.

## 10. Proposed adapter design (NOT IMPLEMENTED — awaiting review)

### Principles

- **Text-only, audio-agnostic.** The adapter maps metadata rows to Noor-Al-Mushaf records. It never reads, decodes or copies audio. Audio is referenced by (`dataset_revision`, `moshaf_id`, `segment_index`).
- **Canonical text is read-only.** Word IDs, display text and `text_norm` come from the frozen Phase 1 modules. Dataset text is used only to *verify* that a segment matches Tanzil.
- **Reject, don't repair.** Any record that cannot be mapped exactly is quarantined with a reason code.
- **Provenance and license status travel with every record.**

### Input schema (one dataset row, audio excluded)

```text
MualemSegmentInput
  dataset_id: str               # "obadx/muaalem-annotated-v3"
  dataset_revision: str         # pinned commit SHA
  moshaf_id: str
  segment_index: str
  reciter_id: int
  index_type: str
  sura_or_aya_index: str
  duration_seconds: float
  timestamp_seconds: list[float]
  uthmani: str
  imlaey: str
  tarteel_transcript: list[str]
  has_quran, has_istiaatha, has_bismillah, has_sadaka: bool
  start_span, end_span: {sura_idx, aya_idx, imlaey, uthmani} | None
  match_ratio: float
  phonemes: str
  sifat: list[dict[str, str]]
```

### Output schema

```text
NoorSegmentRecord
  segment_uid: str              # f"{dataset_id}@{revision}:{moshaf_id}:{segment_index}"
  audio_ref: {dataset_id, dataset_revision, moshaf_id, segment_index}   # reference only
  reciter_id: int
  moshaf_id: str
  segment_kind: "quran" | "non_quran"
  non_quran_flags: {istiaatha, bismillah, sadaka}
  start_word_id: str | None     # "surah:ayah:word" (1-based), from the frozen Phase 1 corpus
  end_word_id: str | None       # inclusive
  word_ids: list[str]           # every covered global word ID, in order
  source_time_s: [start, end]   # in the original Surah file; segment-level only
  duration_s: float
  text_verification: "exact_match" | <rejected>
  annotations (kept separate, never merged into canonical text):
    phonemes: str
    sifat: list[dict]
    asr_transcript: str         # labelled model output
    match_ratio: float
  license_status: "NOT_APPROVED"   # copied from the register; blocks training use
  word_timing: None             # explicitly absent; never fabricated

QuarantineRecord
  segment_uid: str
  reason: "span_missing" | "unknown_ayah" | "word_offset_out_of_range"
          | "text_mismatch" | "multi_ayah_unsupported" | "non_mvp" | ...
  detail: str
```

Passage positions are **not** stored in `NoorSegmentRecord`, because positions depend on the passage the user selects. They are resolved at use time with `assemble_passage()` and `get_position_by_word_id()`.

### Validation rules (per record)

0. Apply the approved Basmala offset rule for Ayah 1 of Surahs other than 1 and 9 before any comparison.
1. `start_span` is null if and only if `has_quran` is false.
2. `(sura_idx, aya_idx)` exists in the frozen Tanzil corpus.
3. `0 ≤ start < end ≤ number of Tanzil words in the Ayah`.
4. Joining the Tanzil `display_text` of the covered words with single spaces equals the dataset `uthmani` exactly (exact-match policy; any normalisation-based fallback would be a separate, reviewed decision).
5. Multi-Ayah spans are rejected until their semantics are verified.
6. MVP filtering (`is_mvp_surah`) is applied as a separate, explicit step.

## Proposed implementation plan (for review; nothing implemented)

1. **Review and approve this schema analysis**, especially the inferred span semantics, the exact-match rule, and the **Basmala offset convention** (§8, item 0). Record the approved convention in `docs/DECISIONS.md`.
2. **Approve a text-only validation method** for all 286,537 rows that does not fetch audio. Options: paging the datasets-server `/rows` API with the audio column ignored, or remote parquet reads limited to the text columns. Record the method and the pinned revision.
3. **Implement `ml/data/mualem_adapter.py`** as pure functions over the row dicts defined above, depending read-only on the frozen `quran_words` and `quran_passages`. Unit tests use row text copied verbatim from the datasets-server responses, with source URL and revision recorded. Nothing is invented.
4. **Run the full text validation**. Report the exact-match rate, quarantine reasons, multi-Ayah occurrences, Imla'i/Uthmani offset divergence, and MVP-scope coverage per Mushaf.
5. **Design the reciter-disjoint split** from `reciters_metadata`, documented before any training.
6. **Audio download, feature extraction and training stay blocked** until the licensing register approves a source for commercial training.

## 11. Dataset-wide verification (2026-12-13 to 2026-12-16)

The user later asked to download and analyse the dataset itself (2026-12-13), and then to speed up the analysis with the Hugging Face Dataset Viewer API. This section records what that work measured. Sections 1–10 above describe the 33-row sample and are kept unchanged; where this section answers an item they marked **UNKNOWN**, the answer is in §11.6. **Licensing is unchanged: NOT APPROVED for commercial training** (§9).

Status labels in this section:
- **COMPLETE**: every relevant record was processed.
- **PARTIAL**: only some records were processed; the share is stated.
- **UNAVAILABLE**: the source could not be read; the reason is stated.

### 11.1 What was downloaded and where

- **Not downloaded in full.** The 211 audio shards total ≈97.3 GB, and the machine has ≈10 GB free on C: and ≈7 GB on D:. The user chose to process each shard and then delete it.
- **Kept on disk** in `data/raw/muaalem/muaalem-annotated-v3/` (gitignored by the existing `data/raw/` rule):
  - `README.md`, `.gitattributes`, the 3 card images;
  - the 2 metadata tables (`moshaf_metadata`, `reciters_metadata`);
  - a retained subset: the last shard of 11 Mushafs, which holds Juz 30 (0.0, 1.0, 2.1, 5.0, 6.0, 7.0, 8.0, 11.0, 19.0, 24.0, 25.0).

  All 11 retained shards are on disk (3.65 GB), each verified against its SHA-256.
- Every shard is checked against its repository size and LFS SHA-256 before analysis. Original files are not modified.
- **Process-then-delete pass** (`reports/eda/muaalem/full_pass.py`):
  - Results go to `reports/eda/muaalem/full_pass_results/shard_*.json`, with a log at `full_pass_log.jsonl`.
  - Status: **COMPLETE**. All 211 of 211 shards (97.34 GB, 286,537 clips, all 27 Mushafs) were downloaded, verified, analysed, and deleted except the 11 retained shards. It finished on 2026-12-16 at 10:11.
  - No shard failed verification and none was skipped. 6 shards needed retries because of network drop-outs, one of them 20 attempts.
  - Wall-clock time was 2026-12-13 21:56 to 2026-12-16 10:11, including laptop sleep and internet outages. The successful downloads took 8.6 h in total.
  - A 73 MB partial file (`.cache/huggingface/download/moshaf_5.0/*.incomplete`) is left over from the earlier, interrupted subset download. It is not used and was left in place.

### 11.2 Audio (from the shard pass; COMPLETE, 286,537 of 286,537 clips)

- **All 286,537 clips are WAV, PCM_16, 16,000 Hz, 1 channel.**
- Header duration equals `duration_seconds` for every clip: maximum absolute difference 2×10⁻⁶ s. Total from the WAV headers: 847.994 h, matching the metadata.
- No clip failed to decode, and no audio bytes were missing.
- Audio quality is not reported beyond these header checks (no loudness, SNR or listening review).
- The API was **not** used for audio (§11.3); audio results come only from this pass.

### 11.3 Dataset Viewer API

Base URL `https://datasets-server.huggingface.co`, unauthenticated, revision `8e3fe50`. Script: `reports/eda/muaalem/api_analysis.py` (`fetch`, `analyze`, `compare`). Responses and results are saved in `reports/eda/muaalem/api_analysis/`.

| Endpoint | Result |
|---|---|
| `/is-valid` | 200: viewer, search, filter and statistics all enabled |
| `/splits` | 200: 29 configs, `train` only |
| `/size` | 200: 286,586 rows (286,537 clips + 27 + 22 metadata rows), 97,341,255,406 bytes, not partial |
| `/parquet` | 200: 213 files, not partial |
| `/rows` | 200: used for every row, 100 rows per request, `audio` returned as signed URLs (never followed; replaced with a placeholder before saving) |
| `/filter`, `/search` | 200 for the probes run (e.g. `has_quran=false` in `moshaf_0.0` → 121 rows); not used for the analysis |
| `/statistics` | **12 of 29 configs available** (0.0, 0.3, 1.0, 3.0, 5.0, 6.0, 8.0, 19.0, 22.0, 26.0, 30.0, `reciters_metadata`). **17 UNAVAILABLE**: HTTP 500 after 2 attempts each (computation error on the server). Not needed: the same figures were computed from `/rows`. |

- **Coverage: COMPLETE.** All 27 Mushaf configs, 2,881 pages, 286,537 of 286,537 clips (100%), plus both metadata tables. No missing, short or partial pages, no `row_idx` gaps, no duplicate `segment_index` within a config, no failed pages.
- **Limitations:**
  - Rate limiting (HTTP 429) held throughput to ≈20 pages/min. The script waits and retries.
  - Every `/rows` response carries the full row (no column selection), gzip ≈69 KB per 100 rows; 48 MB saved in total.
  - `/filter`, `/search` and `/statistics` index only the first 5 GB of a split.
  - `/statistics` fails for 17 configs (above).
- **Time:**
  - Fetch: 2026-12-13 22:32 to 2026-12-14 19:33 wall clock. It was paused by laptop sleep (≈23:50–08:05) and an internet outage (≈08:52–18:37), so active fetching took ≈3 h.
  - `analyze` took 98 s and `compare` 13 s.
  - For comparison, the shard pass needs to move ≈97 GB for the same text fields.

### 11.4 Dataset-wide results (API; COMPLETE, 286,537 clips)

**Counts and fields**
- 286,537 clips, 847.99 h (`duration_seconds`), clips from 0.89 s to 51.67 s.
- 22 reciters, 27 Mushafs:
  - reciter 0 (Al-Husari) has 4 Mushafs, 42,472 clips;
  - reciters 2 and 26 have 2 Mushafs each;
  - every other reciter has 1 Mushaf (7,922–12,435 clips).
- Field types are consistent in every row. The only nulls are `start_span`/`end_span`: 3,454 rows, exactly the rows with `has_quran = false`.
- Flags: `has_quran` 283,083; `has_bismillah` 3,003; `has_istiaatha` 448; `has_sadaka` 14.
- `index_type = "sura"` in **all** rows; `"aya"` never occurs.
- `match_ratio`: 271,117 rows equal 1.0, 15,420 are below 1.0, and none is below 0.85.

**Spans**
- Single-Ayah spans: 282,478 checked. Multi-Ayah spans: 525.
- Of the multi-Ayah spans, 467 run into the next Ayah and **58 cover three to seven Ayahs** (39 three, 11 four, 6 five, 1 six, 1 seven; e.g. 70:36→70:38). The 58 were counted but not text-checked.
- Span length is 1–40 words, most often 3–6.
- Imla'i and Uthmani offsets differ in **20,941 clips (7.3%)**. The adapter must use the `uthmani` offsets.
- **16,717 clips (5.8%)** start inside the previous clip's word range (repeated words; Surah-level ordering by `segment_index`).

**Text against frozen Tanzil** (with the +4 Basmala offset for Ayah 1 of Surahs other than 1 and 9)

| Result | Clips |
|---|---|
| Single-Ayah exact match | 282,089 of 282,478 (99.86%) |
| Multi-Ayah (two-Ayah) exact match | 463 of 467 |
| Mismatch: whitespace only, words identical | 362 (359 single-Ayah with a trailing space; 3 two-Ayah: 1 trailing space, 2 with a double space where the two Ayahs join) |
| **Real mismatches** | **31** |
| Span end beyond the Ayah's word count | 80 (73:1 ×26, 74:1 ×27, 109:1 ×27) |

The 31 real mismatches (details in `api_analysis/text_mismatch_classification.json`):
- **End offset one too high:** 20, all 22:1.
- **Start offset one too high:** 3 (4:1 in Mushaf 0.0; 60:1 in Mushafs 6.0 and 27.0).
- **Basmala words included in the clip text but not in the span:** 8 (109:1, 35:1, 39:1, 48:1, 56:1, 42:1–42:2, 96:1, 28:1; five of them in Mushaf 25.0).

Every offset defect is in an Ayah containing the vocative يَـٰٓأَيُّهَا (at the start of 4:1, 22:1, 60:1, 73:1 and 74:1; after قُلْ in 109:1). Uthmani script writes it as one word and Imla'i as two, so the dataset's offsets appear to count Imla'i words there. That is an inference from the pattern; the authors have not confirmed it. The clip text itself is correct in these cases; only the offsets are wrong.

**Coverage per Mushaf** (Ayahs whose every word is covered by a matching clip)

| | Result |
|---|---|
| All 114 Surahs present | 26 of 27 Mushafs; **9.0 has 106 Surahs** |
| Al-Fatiha fully covered | 26 of 27; **9.0 has no Al-Fatiha** |
| Ayahs fully covered | 6,210–6,222 of 6,236 in 25 Mushafs; **25.0: 6,045**; **9.0: 5,741** |
| Juz 30 fully covered (of 564) | 563 in 21 Mushafs (only 109:1 missing); 559–561 in 19.0, 28.0, 29.0, 30.0; **25.0: 517**; **9.0: 538**, missing all of Surahs 82 and 114 |

109:1 is not fully covered in any Mushaf, because of the offset defect above.

### 11.5 API compared with the local shard analysis

- **Row level:** the 4 retained local shards (5,892 rows) were compared field by field, audio excluded, with the API rows matched on `segment_index`. **0 differences.**
- **Row level, continued:** after the full pass, all 11 retained shards (15,883 rows) were compared the same way. **0 differences.**
- **Count level:** for all 27 Mushafs (286,537 rows), all 12 counters agree exactly between the two methods. **0 differences.** These counters are rows, single-Ayah checked/match/mismatch, multi-Ayah span/match, out-of-range, Imla'i/Uthmani difference, null spans, and the three flags.
- **One expected difference, outside those counters:** the shard pass counts 16,707 overlapping clips and the API 16,717. The shard pass analyses each shard separately, so it cannot see an overlap between the last clip of one shard and the first clip of the next. Exactly 10 such shard-boundary overlaps exist in the API rows, which accounts for the gap. The API figure is the correct dataset total.

### 11.6 Answers to items marked UNKNOWN in §3 and §8

| Item | Answer (dataset-wide unless stated) |
|---|---|
| Does `index_type = "aya"` occur? | No. |
| Do `imlaey` and `uthmani` offsets differ? | Yes, in 20,941 clips. |
| Can a clip span more than one Ayah? | Yes, 525 clips; 58 cover three or more Ayahs. Every span stays within one Surah. |
| How are Basmala clips spanned? | Separate clips with null spans (`has_quran = false`); 8 Ayah-1 clips instead include Basmala words in their text. |
| `match_ratio` distribution | Minimum ≥ 0.85; 94.6% equal 1.0. |
| Text agreement with Tanzil | 99.86% exact for single-Ayah clips; the rest are explained above. |
| Span semantics (0-based, end-exclusive) | Consistent with every exactly matching clip in all 27 Mushafs. |

### 11.7 Compatibility with Noor-Al-Mushaf

- The mapping in §7 works for 99.86% of single-Ayah clips, using `WordRecord` IDs `surah:ayah:word` and zero-based positions from `assemble_passage()`.
- The adapter must:
  - quarantine the 80 out-of-range clips and the 31 real mismatches, not repair them;
  - strip trailing whitespace before comparing, which needs approval as part of the exact-match rule;
  - handle or reject spans of three or more Ayahs;
  - treat Basmala, Isti'adha and Sadaqa clips as non-Quran.
- **109:1 is the only Juz 30 Ayah with no usable clip in any Mushaf.** Mushafs 9.0 and 25.0 have the largest gaps.
- **Word-level alignment:** the dataset has none. Each clip gives a verified word range, so forced alignment of words inside a clip is technically possible. Its output would be derived, would need validation, and must not be presented as ground truth.

### 11.8 Recommendation

- **Technically, the dataset is suitable** as the primary candidate. It is consistent, its text matches the frozen Tanzil source almost exactly, and its defects are few, identified and easy to quarantine.
- **Licensing still blocks use for training** (§9).
- **The API approach is the better way to read text metadata:** about 3 active hours against 8.6 h of active downloading (≈2.5 days of wall-clock time on this connection) for the shard pass. Its results were identical for all 27 Mushafs. Audio checks needed the shard pass, which is now complete.
- Before any adapter work, the user needs to approve:
  - the Basmala offset convention (§8, item 0);
  - stripping trailing whitespace in the exact-match rule;
  - the quarantine rules above.

**Update 2026-12-16:** the user approved the adapter rules, recorded in `docs/DECISIONS.md`:
- `D-017`: +4 Basmala offset for Ayah 1 of Surahs other than 1 and 9.
- `D-018`: strip surrounding whitespace from the dataset text before the exact comparison.
- `D-019`: quarantine the 80 out-of-range and 31 mismatched clips, with saved reasons, and do not correct them.
- `D-020`: single-Ayah clips supported first; two-Ayah clips only after separate validation; 3–7-Ayah clips excluded.

### 11.9 Adapter implementation (2026-12-16)

Implemented after the user approved `D-017`–`D-020`. Code: `ml/data/mualem_adapter.py`. Tests: `ml/tests/test_mualem_adapter.py`, 35 tests, using 17 rows copied verbatim (audio column removed) from the saved API responses into `ml/tests/fixtures/mualem_rows_8e3fe50.json`.

- **Text only.** It never reads audio; clips are referenced by dataset, revision, Mushaf and segment index.
- **Read-only use of Phase 1.** Word IDs and display text come from the frozen corpus (`build_quran_word_corpus`, cached once per process).
- **Output.** Accepted clips become `NoorSegmentRecord`s, with `word_ids` in `surah:ayah:word` form, `license_status = "NOT_APPROVED"` and `word_timing = None`. Rejected clips become `QuarantineRecord`s with a reason code and detail.
- **Passage positions** are resolved at use time with `segment_passage_positions()`, which uses `get_position_by_word_id()`.
- **Two-Ayah clips:** `verify_two_ayah_span()` checks them for investigation only. The adapter still quarantines them.

**Full run** over all 286,537 saved rows (`python -m ml.data.mualem_adapter --responses-dir reports/eda/muaalem/api_analysis/responses/rows`, ≈100 s):
- Output goes to `data/processed/muaalem/` (gitignored): `segments.jsonl` (327 MB), `quarantine.jsonl`, `summary.json`.
- Phonemes and `sifat` are left out by default (≈3.7 GB if included; `--include-phonetics`).
- The run writes as it goes, because buffering every record exhausted memory and disk.

| Outcome | Clips |
|---|---|
| Accepted, Quran (single-Ayah, exact match) | 282,448 |
| Accepted, non-Quran (Isti'adha, Basmala, Sadaqa) | 3,454 |
| Quarantined: two-Ayah, pending validation | 467 |
| Quarantined: word offset out of range | 80 |
| Quarantined: 3–7 Ayahs, excluded | 58 |
| Quarantined: text mismatch | 30 |
| **Total** | **286,537** |

These counts agree exactly with §11.4: 282,089 exact matches + 359 trailing-space-only = 282,448.

**Two-Ayah investigation** (`verify_two_ayah_span` over all 467): 464 map exactly to Tanzil. 3 do not:
- 2 have a double space where the two Ayahs join (Mushaf 25.0 `020.0005`; Mushaf 29.0 `037.0116`);
- 1 includes Basmala words in its text (Mushaf 25.0 `042.0001`).

`D-018` strips only leading and trailing whitespace, so the two double-space clips count as mismatches. Whether to also collapse internal whitespace is a decision for when two-Ayah support is validated.

