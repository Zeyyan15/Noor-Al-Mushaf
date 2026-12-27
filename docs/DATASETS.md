# DATASETS — Audio Dataset Research and Licensing Register

Phase 2 (Audio Sourcing). Research started 2026-12-13. Scope revised 2026-12-17 (`D-029`): the FYP is an academic research prototype, and commercial deployment is out of scope.

**No dataset is approved for any use**: academic research, training or fine-tuning, redistribution, or commercial deployment.

Muaalem (`obadx/muaalem-annotated-v3`) audio was downloaded and verified for technical evaluation only, at the user's request (2026-12-13 to 2026-12-16; see "Download and technical verification" below). That did not change its status. No other dataset or audio has been downloaded.

## Scope and use requirements (revised 2026-12-17, `D-029`)

**Current scope:**
- The FYP is an academic research prototype.
- Commercial deployment is outside the current FYP scope.
- Future commercialisation remains possible but is neither promised nor authorised.

**What may be investigated.** Datasets and models whose licences permit academic research **and** model training may be investigated, even if they prohibit commercial use. **Nothing is approved automatically.** Before any download, training or fine-tuning, the licence **and** the underlying rights, including rights in the recordings, must be verified and recorded here, **separately for each permission level**:

| Level | Covers | Needed for |
|---|---|---|
| **Academic research use** | obtaining, inspecting, analysing and evaluating on the data for non-commercial academic work | any FYP use |
| **Training / fine-tuning** | using the data to change model weights | any FYP training |
| **Redistribution** | sharing the data, derived data, or trained weights with anyone outside the project | only if the FYP shares data or weights (e.g. thesis artefacts, public release) |
| **Commercial deployment** | shipping or serving a model or feature built on the data in a commercial product | **out of FYP scope**; required before any future commercial use |

Rules:
- A permission at one level does not imply another.
- A model trained under research-only terms **cannot** be deployed commercially later unless new commercial rights are obtained for its training data.
- The rules below (unclear licence ≠ permission; metadata licence ≠ audio rights; public availability ≠ permission; a badge alone is not evidence) apply at **every** level, not only to commercial use.

### Historical: commercial-use requirement (2026-12-13; retained for future commercial use)

The text below was the register's training requirement from 2026-12-13 until `D-029` (2026-12-17).
- It is kept unchanged.
- It no longer gates FYP research use.
- It remains the requirement for any future commercial use.

Noor-Al-Mushaf is intended to become a commercial product. A dataset may be used for model training only if:

1. Commercial use (including model training and fine-tuning) is explicitly permitted, **and**
2. Rights to the underlying recordings are established, not only rights to the metadata, annotations or a re-encoded mirror.

Rules applied in this register:

- An unclear or conflicting license is **not** permission.
- A dataset's metadata/annotation license is **not** assumed to cover its audio.
- Public availability is **not** commercial permission.
- A Hugging Face license badge alone is **not** sufficient evidence.
- Each fact is labelled **Verified** (read on the primary source page on the date shown), **Claimed** (stated by the dataset publisher but not independently established), or **Unknown** (not stated / not checked).

## Decision status values

| Status | Meaning |
|---|---|
| APPROVED FOR <levels> | Rights verified, for both data and underlying audio, for the named permission levels only (e.g. "APPROVED FOR RESEARCH USE AND TRAINING"). Added 2026-12-17 (`D-029`). No dataset has this status. |
| APPROVED | Historical value (2026-12-13): commercial training rights verified for both data and underlying audio. No dataset has this status. |
| INVESTIGATE | Potentially usable; licensing or rights questions open. Not usable for training. |
| WAITING FOR PERMISSION | Written permission requested from rights holders; not usable until received. |
| EXCLUDED | Not usable for commercial training under current terms. Since `D-029`, an EXCLUDED dataset's research use and training are assessed separately (see the Summary's research column); exclusion from commercial training does not by itself rule out research use. |
| RESEARCH REFERENCE / ARCHITECTURAL REFERENCE | A paper reviewed for methods, benchmarks or design. Not an approved audio source. |

## Summary

Two decision columns:
- **Commercial-training decision** applies the historical commercial requirement and is unchanged.
- **Research use and training (D-029)** is the status for FYP research. No dataset is approved at any level.

| # | Dataset | Claimed license | Underlying audio rights established? | Annotation | Commercial-training decision | Research use and training (`D-029`) |
|---|---|---|---|---|---|---|
| 1 | AQQD | CC0 1.0 (Dataverse terms not verified) | No | Surah/Ayah IDs in filenames only | INVESTIGATE — NOT APPROVED | INVESTIGATE — NOT APPROVED. Dataverse terms unverified; recording rights not established |
| 2 | EveryAyah WAV mirror | CC0 1.0 (uploader claim) | No | Ayah-level IDs, audio only | INVESTIGATE — NOT APPROVED | INVESTIGATE — NOT APPROVED. Recording rights not established |
| 3 | Tadabur | CC BY-NC 4.0 | No | Ayah text + automatic word timestamps | EXCLUDED (commercial training) | INVESTIGATE — NOT APPROVED. The NC licence would allow non-commercial use only if the licensor holds the rights; recording rights not established |
| 4 | Quran-Ayah-Corpus | Conflicting: apache-2.0 (metadata) vs CC BY-NC-SA 4.0 (card body) | No | Ayah-level text | EXCLUDED (commercial training) | INVESTIGATE — NOT APPROVED. Licence conflict unresolved; recording rights not established |
| 5 | Quranic Universal Audio (QUA) | QUA Dataset License 1.0 (timing data only) | No (explicitly not relicensed) | Ayah/word/letter timestamps | NOT APPROVED for paid alignment functionality | NOT ASSESSED — NOT APPROVED. Licence reviewed only for commercial conditions so far; audio explicitly not relicensed |
| Lead | 848-hour expert-recitation corpus (Abdelfttah et al., arXiv:2509.00094) | Not stated for the audio | No | Pause/waqf-segmented utterances with verified transcripts + phonetic script | INVESTIGATE — NOT APPROVED (high-priority licensing lead) | INVESTIGATE — NOT APPROVED. Research-training permission and recording rights unverified (see the lead section below) |

---

## 1. AQQD — Annotated Quranic Qira'at Dataset

| Field | Value |
|---|---|
| Source URLs | Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC13285623/ (Data in Brief 67:112972, doi:10.1016/j.dib.2026.112972). Repository: https://doi.org/10.7910/DVN/A8GM5Y (Harvard Dataverse) |
| Authors / maintainer | **Verified (paper):** Linda Smail (Zayed University, corresponding), Mohammed Lataifeh (University of Sharjah), Md Sohazur Islam Sozib, Arthur Diniz De Souza (Zayed University). Funded by Dubai Future Foundation grant 2024ZUNIV-SMA-047. |
| Number of reciters | **Verified (paper):** 309. Reciters identified by numeric ID (`R###`); names not stated. |
| Recordings / duration | **Verified (paper):** 24,183 WAV files (23,111 from public sources + 1,072 from a single reciter provided by Taibah University). Clips 6–17 s. Total duration **not stated**. |
| Surah/Ayah coverage | **Verified (paper):** 70 selected Surahs in three tiers — 19 complete short Surahs, 30 partial Surahs (opening/middle/closing passages), 21 targeted passages. Full Surah list not given in the paper. Not full-Quran coverage. |
| Qira'at coverage | **Verified (paper):** all ten canonical Qira'at, unevenly distributed (e.g. Nafi' 7,488 files; 'Asim 7,571; Ya'qub 57). Riwayah within 'Asim (Hafs vs Shu'bah) **not stated**. Most files are outside the project's Hafs 'an 'Asim scope (`D-002`). |
| Audio format | **Verified (paper):** WAV, 44.1 kHz, 16-bit, mono. |
| Annotation type | **Verified (paper):** none beyond filename metadata (`R[Reciter]_S[Qiraat]_Surah_[n]_Aya[n]_C[clip].wav`). Clips segmented manually at verse or phrase level. "No separate annotation, transcript … phonetic alignments". No timestamps. |
| Speaker identity | Reciter ID available; names not stated. |
| License claimed | **Claimed (paper):** "CC0 1.0 Public Domain license". Dataverse Terms tab **not verified**: the Dataverse page returned no content when fetched on 2026-12-13. |
| Commercial use explicitly allowed? | **Unclear.** CC0 would permit it, but the paper also states source materials are "distributed as Islamic endowment materials (Waqf) for educational and research use", which conflicts with an unrestricted CC0 grant. |
| Training / fine-tuning allowed? | Not separately stated. Depends on resolving the rights conflict above. |
| Redistribution allowed? | Claimed under CC0; same caveat. |
| Underlying audio rights established? | **No.** Most recordings were collected from "official pages of certified Quran reciters, the Midad Quran Audio repository, … MP3Quran website, and verified reciters' YouTube channels". The paper does not show that those reciters or sites granted CC0 or commercial rights. |
| Attribution | None required under CC0; dataset citation given in paper. |
| Privacy / consent | Paper: "No personal or sensitive data was collected." No reciter consent statement. |
| Technical suitability | Multi-reciter (309) and multi-Qira'at diversity is strong. Weaknesses: limited Surah coverage, mostly non-Hafs, no transcripts or timestamps, and a version label conflict ("V4" citation vs "AQQD V2.0" archive names). Of limited direct use for Hafs-only Ayah/word tracking. |
| Unresolved questions | (a) Dataverse license and version. (b) How CC0 reconciles with the "educational and research use" Waqf statement. (c) Did upstream sources/reciters authorise relicensing? (d) Which files are Hafs? (e) Rights to the Taibah University subset. |
| Current decision | **INVESTIGATE — NOT APPROVED** |
| Evidence / date checked | PMC article read 2026-12-13. Dataverse DOI: redirect not followed; dataset page returned empty response 2026-12-13 (unverified). |

## 2. EveryAyah WAV mirror (`dev-ahmedhany/everyayah-wav`)

| Field | Value |
|---|---|
| Source URLs | https://huggingface.co/datasets/dev-ahmedhany/everyayah-wav ; upstream https://everyayah.com/ |
| Authors / maintainer | **Verified:** HF account `dev-ahmedhany`; card says "Built for mehrab (mehrab-alquran.com)". No other contact. |
| Number of reciters | **Verified:** 45 reciter configs listed (card text says "~44"); viewer marks 3 (Ibrahim_Akhdar, Muhammad_AbdulKareem, Mustafa_Ismail) as unavailable. Includes murattal, mujawwad and muallim styles. |
| Recordings / duration | **Verified:** 261,912 rows (= 42 × 6,236). Card size 135 GB; API storage ≈ 156.9 GB. Total duration **not stated**. Created 2026-05-26, modified 2026-05-30. |
| Surah/Ayah coverage | **Claimed:** full Mushaf per reciter (consistent with 6,236 rows per subset). |
| Qira'at coverage | **Not stated.** Presumed Hafs for most reciters, but not verified. |
| Audio format | **Verified (card):** 16 kHz mono 16-bit WAV, re-encoded from everyayah.com MP3s (lossy source). |
| Annotation type | **Verified:** Ayah-level IDs only (`reciter`, `surah`, `ayah`, `duration`). "Intentionally audio-only — no transcription text and no alignment timings." No word-level timestamps. |
| Speaker identity | Yes (`reciter` config name). |
| License claimed | **Claimed:** `cc0-1.0` (YAML/badge); card: "Audio re-encoded from public-domain everyayah.com MP3s. CC0 1.0." No evidence given for the public-domain claim. |
| Commercial use explicitly allowed? | **Not established.** CC0 is the uploader's claim. No license, terms of use or copyright statement was found on the everyayah.com homepage (subpages not checked). |
| Training / fine-tuning allowed? | Not established; same as above. |
| Redistribution allowed? | Not established at the upstream source. |
| Underlying audio rights established? | **No.** Re-encoding or mirroring does not transfer rights. Recordings belong to reciters and their producers/publishers. |
| Attribution | Not stated. |
| Privacy / consent | No reciter permission statement. Reciters are well-known public figures; consent for ML training is not addressed. |
| Technical suitability | High technically: many reciters, full coverage, consistent Ayah IDs that map directly onto the frozen Phase 1 `surah:ayah` IDs, already 16 kHz mono. Lacks word-level timing. |
| Unresolved questions | (a) What are everyayah.com's terms (check subpages, old site, Zendesk contact)? (b) Who holds rights to each reciter's recordings? (c) Basis for the "public-domain" claim? |
| Current decision | **INVESTIGATE — NOT APPROVED** |
| Evidence / date checked | HF card, README, and API; everyayah.com homepage; all read 2026-12-13. |

## 3. Tadabur (`FaisaI/tadabur`)

| Field | Value |
|---|---|
| Source URLs | https://huggingface.co/datasets/FaisaI/tadabur ; paper arXiv:2604.18932 ("Tadabur: A Large-Scale Quran Audio Dataset"); code github.com/fherran/tadabur |
| Authors / maintainer | **Verified:** Faisal Alherran. |
| Number of reciters | **Claimed (card):** 600+ (numeric `reciter_id`). |
| Recordings / duration | **Claimed (card):** 1,400+ hours; 384,750 rows (card table elsewhere says "365,000+"; inconsistency). API storage ≈ 1.94 TB. |
| Surah/Ayah coverage | **Claimed:** complete Quran coverage. |
| Qira'at coverage | Not stated. Styles: murattal, mujawwad, others. |
| Audio format | Ayah-level `.wav` in Parquet; sample rate not stated. |
| Annotation type | **Verified (card):** Ayah text (simple + Uthmani); **automatic** word-level timestamps (WhisperX alignment); Ayah duration. |
| Speaker identity | Numeric `reciter_id`. |
| License claimed | **Verified (metadata + card):** CC BY-NC 4.0. "For research and educational purposes only. Attribution is required." |
| Commercial use explicitly allowed? | **No** (NonCommercial). |
| Training / fine-tuning allowed? | Only non-commercially. |
| Redistribution allowed? | Under CC BY-NC 4.0 terms. |
| Underlying audio rights established? | **No.** "Audio was collected from public Qur'anic repositories and archives"; specific sources not stated. |
| Attribution | Required; BibTeX citation provided. |
| Privacy / consent | Not stated. |
| Technical suitability | Technically strongest candidate (scale, diversity, word timestamps), but timestamps are automatic and unvalidated. |
| Unresolved questions | Would the author grant a written commercial license, and could they also convey upstream audio rights? (They likely cannot, given the sources.) |
| Current decision | **EXCLUDED FROM COMMERCIAL TRAINING** unless explicit written commercial permission is obtained (which would still not settle the underlying audio rights). |
| Evidence / date checked | HF card and API read 2026-12-13. |

## 4. Quran-Ayah-Corpus (`rabah2026/Quran-Ayah-Corpus`)

| Field | Value |
|---|---|
| Source URLs | https://huggingface.co/datasets/rabah2026/Quran-Ayah-Corpus |
| Authors / maintainer | **Verified:** "curated by Rabah" (HF `rabah2026`). No paper. |
| Number of reciters | **Verified (card):** 44 named reciters, reciter-disjoint splits (train 38 / validation 3 / test 3). |
| Recordings / duration | **Verified (card):** 263,263 samples (train 230,254; validation 14,416; test 18,593). Train split ≈ 1,102 h (card's own analysis). Page size 144 GB. |
| Surah/Ayah coverage | Not stated as a whole. |
| Qira'at coverage | Not stated. |
| Audio format | **Verified (card):** converted to 16 kHz WAV, stored in Parquet. |
| Annotation type | Ayah-level text with diacritics. No word-level timing. |
| Speaker identity | Yes (`reciter` name). |
| License claimed | **Conflicting:** metadata/badge `apache-2.0`; card body "CC BY-NC-SA 4.0". The more restrictive term is assumed until resolved. |
| Commercial use explicitly allowed? | **No** (card body says non-commercial only; conflict unresolved). |
| Training / fine-tuning allowed? | Only non-commercially, under the restrictive reading. |
| Redistribution allowed? | ShareAlike, non-commercial (under card body terms). |
| Underlying audio rights established? | **No.** "Sourced from … Al-Quran.cloud and EveryAyah.com", the same upstream as candidate 2. |
| Attribution | Required (credit, license link, ShareAlike). |
| Privacy / consent | Not stated. |
| Technical suitability | Useful reciter-disjoint splits and Ayah text; overlaps heavily with EveryAyah. |
| Unresolved questions | Which license is authoritative? Upstream rights are the same open question as candidate 2. |
| Current decision | **EXCLUDED FROM COMMERCIAL TRAINING** unless explicit written commercial permission is obtained (upstream audio rights would still need to be resolved). |
| Evidence / date checked | HF card and API read 2026-12-13. |

## 5. Quranic Universal Audio (QUA)

| Field | Value |
|---|---|
| Source URLs | https://github.com/QUD-Technologies/quranic-universal-audio (README, `LICENSE`, `NOTICE.md`); website audio.qud.dev |
| Authors / maintainer | **Verified:** QUD Technologies (https://qud.dev). Repository active (latest commit seen 2026-12-12). |
| Number of reciters | **Claimed (README badges):** 1,215 reciters, 19 riwayat, 48,000+ h catalogued; aligned/timed subset: 4 riwayat, 5,600+ h. |
| Recordings / duration | See above; per-release counts not verified. |
| Surah/Ayah coverage | **Claimed:** full Quran across many recitations. |
| Qira'at coverage | **Claimed:** 19 riwayat catalogued, 4 aligned. |
| Audio format | GitHub releases: JSON timing data, audio **not bundled** (original URLs in `catalog.json`). HF dataset `quranic-universal-ayahs`: Parquet with per-Ayah clips (not inspected). |
| Annotation type | **Verified (README/LICENSE):** Ayah-, word- and letter-level timestamps (20 ms precision), segmentation, pause/silence data. |
| Speaker identity | Per-recitation catalog (details not inspected). |
| License claimed | **Verified:** timing data under custom "QUA Dataset License 1.0". Code license not stated. Audio: "remains the property of its reciters and original upstream sources; not relicensed." |
| Commercial use explicitly allowed? | **Conditionally.** Allowed only if the application is free to obtain and use (§3a), every Covered Feature is available in full to every user (§3c), there is no charge for the Work or any Derivative (§3e), and no advertising blocks playback (§3d). |
| Training / fine-tuning allowed? | **Verified:** training permitted (§2), but "A Model is a Derivative" (§4a). Using such a model for a feature that is charged for, or reserved for a paid tier, is a breach (§4b). Published models must use the same license (§6c–d). Academic/non-profit research is permitted (§5). |
| Redistribution allowed? | **No** public redistribution of the Work or derivative data (§6a). Data may be obtained only from official channels; scraping is prohibited (§2A). |
| Underlying audio rights established? | **No.** Explicitly not relicensed. Sources listed: QuranicAudio, EveryAyah, MP3Quran, QUL, TVQuran, SurahQuran, Way2Quran. |
| Attribution | Required: "QUD Technologies - Qur'anic Universal Audio (https://qud.dev)" in applications (§8a); citation in publications/model cards (§8b); derivatives must state they were made using the Work (§7a). |
| Privacy / consent | Not addressed for reciters. Takedown via GitHub Issues/Discord. |
| Technical suitability | Most technically relevant to word-position tracking (word/letter timestamps, large catalogue). Licensing conflicts with any paid alignment or recognition feature. |
| Unresolved questions | (a) Is a separate commercial license available from QUD Technologies? (b) Underlying audio rights for each source. (c) Does using QUA only for evaluation (not training) still create a "Derivative"? (Evaluation and benchmarking are listed in the Model definition.) |
| Current decision | **NOT APPROVED for paid alignment functionality.** Could only be considered for a feature that stays free and ungated for every user, and then only once audio rights are resolved separately. |
| Evidence / date checked | GitHub README, LICENSE, NOTICE.md and commit history read 2026-12-13. |

---

## Technical suitability vs. permission to train commercially

These are two separate questions, and this register answers them separately:

- **Technical suitability** asks whether the data would help the model: reciter diversity, Quranic coverage, audio quality, Ayah references, segmentation and annotation. A paper's reported statistics are evidence only of this.
- **Permission to use the audio for commercial training** asks whether Noor-Al-Mushaf is legally allowed to train a commercial model on the recordings. It needs an explicit license or written permission that covers commercial training **and** an established chain of rights back to the recordings (reciters, producers, publishers).

A dataset can be excellent technically and still be unusable. Calling a release "open-source", publishing it in a paper, or using it in a shared task does not establish commercial training rights to its audio. No paper reviewed below establishes those rights.

**Since `D-029` (2026-12-17)** the same separation applies to FYP research use. Permission for academic research use and for training must be shown explicitly, including for the recordings, before data is used. No paper reviewed below establishes research-training rights to its audio either.

## Research Papers Reviewed — Phase 2

Reviewed 2026-12-13 from local copies in the project's `Papers` folder (outside the repository). Figures below are **paper-reported**: they were read in the PDF text but not independently verified against any released data. No licensing fact below was verified on a dataset's distribution page unless stated.

### P1. Automatic Pronunciation Error Detection and Correction of the Holy Quran's Learners Using Deep Learning

| Field | Value |
|---|---|
| File | `2509.00094v2.pdf` (arXiv:2509.00094v2 [eess.AS], dated 27 Aug 2026; preprint) |
| Authors | Abdullah Abdelfttah, Mahmoud I. Khalil, Hazem Abbas (Faculty of Engineering, Ain Shams University) |
| Dataset size (paper-reported) | 893 hours collected before filtering; final dataset 848 hours (Table 5 total 847.99 h), 286,537 annotated utterances, 27 complete Mushaf recitations (chapters 1–114) |
| Reciters (paper-reported) | 22 expert reciters (Egypt 15, Saudi Arabia 3, Syria, Somalia, Kuwait, UAE 1 each). Hafs riwayah only. Selection criteria: error-free recitation, studio (non-prayer) recording, complete Mushaf, high audio quality. Training data is **expert male reciters only**, which the paper notes may limit generalisation. |
| Audio source / provenance | Recordings were downloaded per chapter (`001.mp3` …) with a Streamlit tool. **The paper does not name the website(s) or rights holders the recordings came from.** EveryAyah (Ayah-segmented) audio was used as ground truth to prepare segmenter training data. |
| Annotation / segmentation | Pipeline: expert recitation collection → segmentation at pause (waqf) points with a fine-tuned Wav2Vec2-BERT model → transcription with the Tarteel Whisper ASR model → "Tasmeea" fuzzy-matching verification against Tanzil text (samples below 85% match go to human annotators) → encoding in an 11-level Quran Phonetic Script (phonemes + sifat). 5,400 of 286,537 samples were manually annotated (≈98% automated). Uses the Tanzil text, the same source family as Phase 1. |
| Related benchmark | `qdat_bench`: 159 real learner samples (120 female, 39 male) on Hugging Face as `obadx/qdat_bench` (not checked). |
| Technical relevance | **High.** Large Hafs-only expert corpus, complete Mushaf coverage (includes the MVP scope), pause-level segments aligned to Tanzil text, open segmentation tool (`github.com/obadx/recitations-segmenter`). Gaps: male-only, 22 reciters, no explicit word-level timestamps reported. |
| Licensing / commercial evidence | The paper says "We release our work as open-source" (project page `https://obadx.github.io/quran-muaalem/en/`). **No license for the audio dataset is stated in the paper.** No statement of recording ownership, reciter consent, commercial use or redistribution. "Open-source" applies to the work in general and is not evidence of rights to the recordings. |
| Unresolved questions | (a) Exact audio dataset license and where it is published. (b) Who owns each of the 27 recordings, and which websites they were downloaded from. (c) Whether commercial model training is permitted. (d) Redistribution rights. (e) Scope of reciter consent. (f) Whether the audio files themselves are actually available, or only annotations. |
| Current status | **INVESTIGATE — NOT APPROVED.** High-priority licensing investigation lead (see below). |

Minor inconsistency in the paper: its Related Work section says EveryAyah has "26 complete Moshafs"; this is about EveryAyah, not the authors' own 27-Mushaf corpus.

### P2. Iqra'Eval: A Shared Task on Qur'anic Pronunciation Assessment

| Field | Value |
|---|---|
| File | `2025.arabicnlp-sharedtasks.61.pdf` (Proceedings of the Third Arabic NLP Conference, pp. 443–452, November 2025, ACL) |
| Authors | Yassine El Kheir, Amit Meghanani, Hawau Olamide Toyin, Nada Almarwani, Omnia Ibrahim, Youssef Elshahawy, Mostafa Shahin, Ahmed Ali (DFKI, Sheffield, MBZUAI, Taibah University, Alexandria University, HUMAIN, UNSW) |
| Dataset size (paper-reported) | Training: 82.37-hour Common Voice (v12.0) Arabic MSA subset, augmented with samples from Quranic recitations. TTS augmentation: 26 h canonical + 26 h with systematically introduced mispronunciations, from seven in-house single-speaker TTS voices. Test (QuranMB): 98 Quranic verses, ≈2.2 hours. |
| Speakers (paper-reported) | QuranMB: 18 native Arabic speakers (14 female, 4 male) who **deliberately produced specified pronunciation errors**. Annotated by 3 Arabic linguistic annotators. |
| Audio source / provenance | Common Voice (crowd-sourced read MSA speech), in-house TTS, and the QuranMB recordings made with a custom recording tool. Some participating teams also trained on EveryAyah/QUL (94 h, 28 reciters). Resources are hosted at `huggingface.co/IqraEval` (not checked). |
| Annotation / segmentation | Phoneme-level transcriptions (62-phoneme Quranic Arabic set). Task: phoneme recognition and mispronunciation detection and diagnosis. |
| Technical relevance | **Low as an audio source; useful as a method reference.** It is a pronunciation-error benchmark built largely from non-Quranic MSA speech, TTS and deliberately mispronounced readings, not a natural multi-reciter Quran recitation corpus. It does not address passage-position tracking. |
| Licensing / commercial evidence | The paper states no license for any of its datasets. Common Voice's own license, the TTS data terms and the QuranMB terms were **not checked**. |
| Unresolved questions | License and commercial training rights for each component (Common Voice subset, Quranic recitation samples, TTS data, QuranMB) and their recording sources. |
| Current status | **RESEARCH REFERENCE — NOT APPROVED AS AN AUDIO SOURCE.** |

### P3. Enhancing Quranic Learning: A Multimodal Deep Learning Approach for Arabic Phoneme Recognition

| Field | Value |
|---|---|
| File | `applsci-16-09905.pdf` (Applied Sciences 2026, 16, 9905, doi:10.3390/app16199905; article itself CC BY) |
| Authors | Zeynep Hilal Kilimci, Ayhan Küçükmanisa, Derya Gelmez, Şükrü Selim Çalık (Kocaeli University; Maviay Consultancy Company) |
| Dataset size (paper-reported) | 1,015 recordings, adopted from Çalık et al.: 232 recorded directly from Hafiz participants + 783 collected from YouTube. "Dataset A" and "Dataset B" are two evaluation configurations of this one corpus, **not two independent datasets**. Recordings standardised to 16 kHz and padded/trimmed to 4 seconds. |
| Speakers | Hafiz participants (count not stated) plus unidentified YouTube sources. |
| Audio source / provenance | The 232 Hafiz recordings come from a Maviay company project. Participants "provided informed consent for their voice recordings to be used for scientific research purposes"; the recordings are confidential. The 783 others come from YouTube; the paper says "public access to YouTube material does not establish a license for redistribution". |
| Annotation / segmentation | Short isolated clips labelled with one of 29 pronunciation categories (indices 0–28). Hafiz labels come from the recording protocol; labelling of the YouTube subset is not documented. Not a passage-level or alignment dataset. |
| Technical relevance | **Low.** Isolated phoneme/sound classification on 4-second clips; no Ayah references, word positions or continuous recitation. |
| Licensing / commercial evidence | Data Availability: "The underlying voice recordings are not publicly redistributed." Third-party and confidential recordings "will not be redistributed". Consent covers scientific research only. No commercial permission is stated. Planned repository `github.com/ayhankm/MM-ARABIC` is not presented as containing the data. |
| Unresolved questions | Whether any separate commercial permission exists (none indicated). |
| Current status | **RESEARCH REFERENCE — NOT APPROVED AS AN AUDIO SOURCE.** |

### P4. A Hybrid Deep Learning and Knowledge-Based Framework for Tilawah-Oriented Qur'anic Recitation Feedback

| Field | Value |
|---|---|
| File | `A_Hybrid_Deep_Learning_and_Knowledge-Based_Framework_for_Tilawah-Oriented_Quranic_Recitation_Feedback.pdf` (2026 7th International Conference on AI and Data Sciences (AiDAS), IEEE, doi:10.1109/AiDAS71914.2026.11712700) |
| Authors | Shahrul Naem Abdul Mukti, Haziah Sa'ari, Razifah Othman (Universiti Teknologi MARA) |
| Dataset size / reciters | **None.** The paper describes itself as "a conceptual architecture and evaluation framework, not an implemented prototype"; model training and experiments are left to future work. |
| Audio source / provenance | Not applicable; no audio dataset. |
| Annotation / segmentation | Not applicable. |
| Technical relevance | **Architectural reference.** Proposes six layers: Recitation Input, Deep Learning Detection, Knowledge-Based Reasoning, Feedback Management, Expert Validation and Readiness Output, plus metrics for each layer. Separating detection from interpretation and expert review fits `D-007` (no Tajweed claims without qualified validation). |
| Licensing / commercial evidence | Not applicable. The local PDF is an IEEE Xplore download under institutional license; it should not be redistributed. |
| Unresolved questions | None for audio sourcing. |
| Current status | **ARCHITECTURAL REFERENCE — NOT AN AUDIO DATASET.** |

### High-priority licensing investigation lead: 848-hour expert-recitation corpus (P1)

This is the most technically relevant corpus found so far for Hafs-only, full-Mushaf, expert reference audio. It is **not approved and not a candidate for download** until all of the following are answered in writing:

1. Where the 848-hour audio is published (if anywhere), and under what license. Check the project page and the authors' repositories, not a badge alone.
2. The original source and rights holder of each of the 27 Mushaf recordings (22 reciters).
3. Whether those rights holders permit model training for academic research (the FYP scope, `D-029`) and, separately, commercial model training; and whether the authors had the right to relicense.
4. Whether redistribution is permitted, and what attribution is required.

If the audio came from the same public recitation websites as the other candidates, it inherits the same unresolved upstream rights question (see below).

**Update 2026-12-13 (see `docs/AUDIO_DATASET_INQUIRY.md`):** the corpus is published as Hugging Face dataset `obadx/muaalem-annotated-v3` (≈287k rows, 847.99 h, audio included, tagged `mit`). Its `moshaf_metadata` table lists the recordings' sources as IslamWay (23 Mushafs), MP3Quran and Zekr. No rights-holder, consent or commercial-training statement was found, and the project page says "All rights reserved", which conflicts with the MIT tag. Status remains **INVESTIGATE — NOT APPROVED**. A clarification email to the authors has been drafted but not sent.

#### Upstream Recording Source and Licensing Investigation

Checked 2026-12-13. Sources are the three upstream sites named in the `moshaf_metadata` table of `obadx/muaalem-annotated-v3` (see `docs/AUDIO_DATASET_INQUIRY.md`). The user researched them independently, and the statements below were then re-checked on the cited pages. No audio was downloaded and no rights holder was contacted.

Key to the columns: **Verified site statement** = text read on the official page on the date above. **Recording rights** = whether the site has been shown to own, or to be authorised to license, the specific recordings. **AI training** = explicit permission to train commercial ML models. **Redistribution / deployment** = permission to redistribute the audio or commercially deploy models trained on it.

| Source | Mushafs attributed in dataset | Verified site statement | Recording rights | AI training | Redistribution / deployment | Status |
|---|---|---|---|---|---|---|
| MP3Quran | 5.0, 13.0, 24.0 (primary); Surah files for 0.2, 30.0 | General permissive statement, including commercial use (Arabic contact page) | Unverified | Unresolved | Unresolved | INVESTIGATE — SITE COMMERCIAL-USE STATEMENT FOUND; AUDIO RIGHTS UNVERIFIED |
| Zekr | 7.0 (primary); Surah files for 6.0, 12.0 | GPLv2 for the Zekr desktop software. The site actually used (`zekr.online`) restricts reuse to personal non-commercial use (see below) | Unverified | Unresolved | Unresolved | INVESTIGATE — SOFTWARE LICENSE VERIFIED; AUDIO LICENSE UNVERIFIED |
| IslamWay | 23 Mushafs (primary) | None verified | Unverified | Unresolved | Unresolved | INVESTIGATE — AUDIO LICENSE NOT VERIFIED |

##### MP3Quran (`mp3quran.net`)

**Verified website statements:**
- Privacy/rights page, https://mp3quran.net/ar/privacy (English: https://mp3quran.net/eng/privacy): "الحقوق: جميع الحقوق متاحة للجميع و يحق لأي زائر أو مطور استخدام اي مادة أو رابط من الموقع". English version: "Copyrights: All rights are available to everyone, and we allow any visitor or developer to copy any material or use any link on the websites". The policy also names mp3quran.org and qurango.net.
- Arabic contact page, https://www.mp3quran.net/ar/contact-us: "حقوق الموقع متاحة للجميع حتى ولو كانت لإغراض تجارية" ("the site's rights are available to everyone, even for commercial purposes").
- The word "commercial" does not appear on the English privacy or contact pages (https://www.mp3quran.net/eng/contact-us). The explicit commercial wording is on the Arabic contact page only.

**Not established:**
- **Recording rights:** these are statements about the *website's* rights. They do not show that MP3Quran owns, or is authorised by the reciters, their estates or producers to sublicense, each recording it hosts. No reciter-permission or ownership statement was found.
- **Commercial AI training:** not mentioned; unresolved.
- **Redistribution and model deployment:** a general "copy any material" statement is not confirmed as covering redistribution of the audio inside a training dataset or commercial deployment of models trained on it; unresolved.
- No formal license document (e.g. a Creative Commons deed) was found.

**Required follow-up:** request written confirmation from MP3Quran that it has authority to grant commercial use, AI training, redistribution and model-deployment rights for each relevant recording (Mushafs 5.0, 13.0, 24.0 and the Surah files used in 0.2 and 30.0).

**Status: INVESTIGATE — SITE COMMERCIAL-USE STATEMENT FOUND; AUDIO RIGHTS UNVERIFIED.**

##### Zekr

**Verified website and software statements:**
- The original Zekr software (by Mohsen Saboorian, first released 2005) is licensed GPLv2. README: "Zekr is distributed under the **GNU General Public License version 2**." (https://github.com/mohsen/zekr). SourceForge: "License: GNU General Public License version 2.0 (GPLv2)" (https://sourceforge.net/projects/zekr/).
- **User-reported, not re-verified:** the README lists separate licenses for some bundled resources. The rendered README read on 2026-12-13 showed no such list; it may be in the repository's license documentation, which was not opened.
- The GPLv2 software license **must not** be applied to recitation audio, and no blanket commercial license for recitation audio was found.

**Important source-identity finding:** the dataset's Zekr audio came from **`zekr.online` / `cdns1.zekr.online`**, which presents itself as "جامع التلاوات" (Jami' al-Tilawat). None of the pages read link it to the original GPL Zekr software (whose site is zekr.org). It must be treated as a separate source. Its own terms page, https://zekr.online/pages/legal ("الشروط والأحكام"), states:
- Item 11: material may not be taken for reproduction "إلا لأغراض الاستعمال الشخصي غير التجاري" (except for personal, non-commercial use).
- Item 24: "إن جميع العلامات التجارية والصور والصوتيات هي ملك لأصحابها" (all trademarks, images and audio belong to their owners), and the site grants no licence or rights in them.
- Site footer: "حقوق النشر متاحة للجميع مع ذكر المصدر" ("publishing rights are open to all with attribution"), which conflicts with items 11 and 24.

Read literally, these terms **do not** permit commercial reuse of the audio, and they state that rights stay with the owners.

**Not established:** recording rights (owners not identified); commercial AI training (not addressed; item 11 points against it); redistribution and model deployment (unresolved; item 11 points against them).

**Required follow-up:** identify each relevant recitation pack (`zekr.online` Mushaf IDs 10341 for Mushaf 7.0, 10178 for 6.0, 11097 for 12.0, taken from the dataset's source URLs) and inspect its own metadata, source and license, then identify the rights holder of each.

**Status: INVESTIGATE — SOFTWARE LICENSE VERIFIED; AUDIO LICENSE UNVERIFIED.**

##### IslamWay (`ar.islamway.net`, `download.quran.islamway.net`)

**Verified website statements:** none. On 2026-12-13 https://ar.islamway.net returned an empty page and https://islamway.net returned HTTP 500, so no terms of use, copyright or rights page could be read.

**Source identity:** the dataset attributes recordings to **islamway.net** (collection pages `ar.islamway.net/collection/<id>` and archives `download.quran.islamway.net/archives/<id>-hi.zip`). Similarly named sites such as islamweb.net or islamhouse.com are **different sources**, and their terms must not be applied to these recordings.

**Not established:** an authoritative audio-specific license permitting commercial reuse; recording ownership; commercial AI training; redistribution and model deployment.

**Required follow-up:** verify the exact source URL of every recording the dataset attributes to IslamWay (23 primary Mushafs plus Surah files for 0.1 and 0.2, by collection ID from `moshaf_metadata`), then locate the terms or rights-holder permission that applies to each collection. Several collections appear to be broadcast or third-party productions (e.g. Mushaf 27.0, Egyptian Radio), whose rights may sit with the producer rather than the site.

**Status: INVESTIGATE — AUDIO LICENSE NOT VERIFIED.**

##### Effect on the 848-hour corpus

None of the three upstream sources has been shown to hold or grant commercial AI-training rights to the specific recordings. One source (`zekr.online`, 3 Mushafs) restricts reuse to personal non-commercial use. The corpus and all of its recordings therefore remain **INVESTIGATE — NOT APPROVED**.

**Research use (`D-029`, 2026-12-17):**
- None of the three sources has been shown to grant research-training rights either.
- `zekr.online` permits only personal non-commercial use. It is not established that this covers academic model training.
- Research-only training on the corpus may be considered only after its research-training permission and the recording rights are verified.

#### Download and technical verification (2026-12-13 to 2026-12-16)

Done at the user's request for technical evaluation only. **This does not approve the dataset**: commercial training, redistribution and model-deployment rights remain unresolved, as recorded above. Full details are in `docs/MUALEM_SCHEMA_ANALYSIS.md` §11.

**Download**
- The dataset (≈97.3 GB, 211 audio shards) does not fit on this machine.
- Each shard is downloaded, checked against its SHA-256, analysed, then deleted.
- Kept in `data/raw/muaalem/muaalem-annotated-v3/` (gitignored): the 2 metadata tables plus the last shard of 11 Mushafs (Juz 30).
- Shard pass: **COMPLETE** on 2026-12-16. All 211 shards (97.34 GB, 286,537 clips) passed verification and were analysed. Results agree exactly with the API analysis for all 27 Mushafs.

**Text metadata via the Dataset Viewer API**
- **COMPLETE:** all 27 Mushafs, 286,537 clips, audio not retrieved.
- Single-Ayah clip text matches the frozen Tanzil text exactly in 99.86% of cases, using a +4 Basmala word offset.
- 362 further clips differ only by a trailing space.
- **31 real mismatches and 80 out-of-range offsets**, all in Ayahs containing يَـٰٓأَيُّهَا or clips with Basmala text.
- 109:1 has no usable clip in any Mushaf.
- Mushaf 9.0 lacks 8 Surahs, including Al-Fatiha; Mushaf 25.0 has the lowest Ayah coverage.

**Audio** (COMPLETE, all 286,537 clips)
- Every clip is WAV PCM_16, 16 kHz, mono.
- Header durations equal the metadata durations (847.994 h in total).

**Annotations**
- Clip (pause-segment) level, with Ayah and word ranges.
- No word-level or phoneme-level timestamps.

**Status unchanged: INVESTIGATE — NOT APPROVED**:
- for commercial training;
- since `D-029`, also for academic research training, until its research-training permission and underlying audio rights are verified.

#### A9 licensing gate check (2026-12-25)

**Update 2026-12-26 (`D-043`): Muaalem permission levels.** Following `D-029` (3), the levels are recorded separately:
- **P-R, academic research use: GRANTED, user-reported.** The user reports confirmation from the dataset owners that non-commercial academic research use is permitted. Scope: obtaining and inspecting the audio; academic analysis and evaluation; non-commercial research experiments. No copy of the confirmation is held in the repository; filing one is recommended.
- **P-T, training and fine-tuning: NOT GRANTED** (not in the stated scope; `D-025` stands).
- **P-D, redistribution: NOT GRANTED. P-C, commercial use: NOT GRANTED.**
- Training-reciter audio may be used for labelled smoke tests only; test-reciter audio is excluded from them. The validation shards (Mushafs 4.0, 12.0, 27.0) may be re-downloaded only after the storage plan and destination are approved. See `docs/E0_MODEL_READINESS_REVIEW.md` §12 and §15.
- The frozen manifests keep their historical `license_status: "NOT_APPROVED"` field unchanged; `D-043` governs from 2026-12-26.

*Historical note, unchanged below:* Implementation Phase 1 A9 (temporary recognition provider) was checked against this register. **No status changed:** Muaalem and AQQD both remain **INVESTIGATE — NOT APPROVED** at every `D-029` level (research use, training/fine-tuning, redistribution, commercial deployment), and neither has documented recording rights. A9 is recorded as **BLOCKED** (`docs/PHASE1_APPLICATION_PLAN.md` §6.5). Nothing was downloaded or processed for this check.

## Cross-cutting finding: shared upstream sources

Candidates 2, 4 and 5 all draw on EveryAyah, and candidates 1 and 5 both draw on MP3Quran. The license printed on any of these derived datasets cannot be stronger than the rights at the original source. Resolving rights at the upstream sources (EveryAyah, MP3Quran, QuranicAudio, Midad) and with the reciters or their publishers is the critical path for every candidate.

## Data handling rules (carried over)

- Verify license terms from the original source before downloading or using any dataset.
- Record attribution and redistribution restrictions.
- Keep raw data read-only and outside Git.
- Do not use a dataset for training until its split and speaker identity policy are documented.
- Record download date and checksums at the time of any approved download.

## Phase 2 Selection Criteria

A training dataset for Noor-Al-Mushaf must satisfy all of the following:

1. **Verified rights for the intended use (revised 2026-12-17, `D-029`):** for the FYP, explicit permission for academic research use and model training/fine-tuning, plus redistribution if data or weights will be shared. The permission must cover both the dataset and the underlying recordings. This is a hard requirement; the technical criteria below cannot compensate for it.
   - *Historical wording (2026-12-13), now the requirement for any future commercial use:* "Verified commercial rights: explicit permission for commercial use, including model training and fine-tuning, covering both the dataset and the underlying recordings."
2. **Multi-reciter diversity:** many distinct reciters with speaker identity available, so evaluation splits can be reciter-disjoint and models generalise to new voices.
3. **Sufficient Quranic coverage:** at minimum the MVP scope (Al-Fatiha and Juz 30, `D-003`), in Hafs 'an 'Asim (`D-002`), with Riwayah stated per recording.
4. **Clean audio:** consistent quality, known sample rate and format, preferably lossless or high-bitrate sources, with minimal noise, music or crowd sound.
5. **Reliable Ayah references:** each recording maps unambiguously to `surah:ayah` IDs that match the frozen Phase 1 Tanzil Uthmani corpus.
6. **Useful segmentation:** Ayah-level segmentation at minimum. Word-level timestamps are highly valuable for position tracking but must be validated if produced automatically.
