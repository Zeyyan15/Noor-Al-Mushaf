# Audio Dataset Inquiry — 848-hour Expert-Recitation Corpus (Quran Muaalem)

Phase 2 (Audio Sourcing). Research date: 2026-12-13.

**Status: INVESTIGATE — NOT APPROVED.** No audio or dataset files were downloaded. Only web pages, Hugging Face API metadata, and the dataset's small text metadata tables (Mushaf and reciter lists) were read.

> **Updates.**
> - The download statement above describes this inquiry's research on 2026-12-13.
> - Afterwards, 2026-12-13 to 2026-12-16, the dataset was downloaded shard by shard, verified and deleted, for technical evaluation only, at the user's request (`docs/DATASETS.md`, "Download and technical verification"). The status did not change.
> - Scope revised 2026-12-17 (`D-029`): the FYP is an academic research prototype, and commercial deployment is out of scope. The inquiry now also asks whether **academic research use and model training** are permitted, separately from redistribution and future commercial use.
> - Status remains **INVESTIGATE — NOT APPROVED** for research training and for commercial use.

## Subject

| Item | Value |
|---|---|
| Paper | *Automatic Pronunciation Error Detection and Correction of the Holy Quran's Learners Using Deep Learning* |
| arXiv | 2509.00094, v2 last revised 27 Aug 2026 (v1: 27 Aug 2025). Paper licensed CC BY 4.0. https://arxiv.org/abs/2509.00094 |
| Authors | Abdullah Abdelfattah (spelled "Abdelfttah" in the PDF), Mahmoud I. Khalil, Hazem M. Abbas, Faculty of Engineering, Ain Shams University, Cairo |
| Project page | https://obadx.github.io/quran-muaalem/ (the `/en/` URL cited in the paper returned HTTP 404 on 2026-12-13) |
| Code | https://github.com/obadx/quran-muaalem |
| Dataset | https://huggingface.co/datasets/obadx/muaalem-annotated-v3 |

## Findings by question

Labels: **Confirmed** = stated on the cited source page or metadata on 2026-12-13. **Unanswered** = not stated in any source read. Confirmed means the source says it; it does not mean the claim is legally valid.

### 1. Where can the ≈848-hour dataset be accessed?

**Confirmed.** Hugging Face dataset `obadx/muaalem-annotated-v3`.

- The `quran-muaalem` README links its "Hugging Face Dataset" badge to it. https://github.com/obadx/quran-muaalem
- The dataset card lists 847.99 hours total, matching the paper's Table 5 total (847.99 h). https://huggingface.co/datasets/obadx/muaalem-annotated-v3/raw/main/README.md
- Size: ≈287k rows (the paper reports 286,537 utterances), `usedStorage` ≈126 GB, public and not gated. https://huggingface.co/obadx ; https://huggingface.co/api/datasets/obadx/muaalem-annotated-v3
- It contains 27 per-Mushaf configs (`moshaf_0.0` … `moshaf_30.0`) plus `moshaf_metadata` (27 rows) and `reciters_metadata` (22 rows), matching the paper's 27 recitations and 22 reciters.
- The model card for `obadx/muaalem-model-v3_2` states it was trained on this dataset. https://huggingface.co/obadx/muaalem-model-v3_2

### 2. Is the audio actually released?

**Confirmed: yes, the audio is publicly hosted.** The schema includes an `audio` feature (16 kHz) alongside `reciter_arabic_name`, `reciter_english_name`, `moshaf_name`, `tarteel_transcript`, `phonemes`, and `sifat`. Source: https://huggingface.co/api/datasets/obadx/muaalem-annotated-v3

Public hosting is **not** evidence of a right to use it (see Q4–Q8).

### 3. Original sources of the 27 complete recitations

**Confirmed from `moshaf_metadata`** (fields `publisher`, `sources`, `specific_sources`). All rows have `rewaya: hafs`. Source: https://datasets-server.huggingface.co/rows?dataset=obadx/muaalem-annotated-v3&config=moshaf_metadata&split=train&offset=0&length=30

| Source website | Mushafs (by ID) | Count |
|---|---|---|
| IslamWay (`ar.islamway.net`, archives on `download.quran.islamway.net`) | 0.0, 0.1, 0.2, 0.3, 1.0, 2.0, 2.1, 3.0, 4.0, 6.0, 8.0, 9.0, 11.0, 12.0, 19.0, 22.0, 25.0, 26.0, 26.1, 27.0, 28.0, 29.0, 30.0 | 23 (primary source) |
| MP3Quran (`mp3quran.net`) | 5.0, 13.0, 24.0 as primary; individual Surah files for 0.2 and 30.0 | 3 primary + 2 partial |
| Zekr (`zekr.online`) | 7.0 as primary; individual Surah files for 6.0 and 12.0 | 1 primary + 2 partial |

Notes:
- Rows 0.0–7.0 were read verbatim. Rows 8.0–30.0 came through a tool summary of the same JSON, so their exact URLs should be re-checked before being quoted externally. The source *domains* are consistent across both readings.
- The `moshaf_metadata` table has no `license` or `copyright` field.
- Reciters (from `reciters_metadata`, read in full; English names exactly as listed in `english_name`): Mahmoud Khalil Al-Husari (4 Mushafs), Mohammed Sidiq Al-Minshawi, Abdul Basit Abdus Samad (2), Mahmoud Ali Al-Banna, Mustafa Ismail, Ahmed Mohamed Amer, Ayman Rushdi Swaid, Ahmed Issa Al-Ma'srawi, Ali Al-Hudhaify, Mahmoud Abdel-Hakam, Abdel Rashid Soufi, Mohammed Ayoub, Ibrahim Al-Akhdar, Mishary Rashid Al-Fasi, Ahmed Khalil Shaheen, Khalifa A-Tunaiji, Yasser Slama, Saber Abd El-Hakam (2), Ahmed Al-Rozayky, Ahmed Mohammed Slamah, Ahmed Neanea, Ali Haggag Al-Swisie. Countries: EG 15, SA 3, SY 1, SO 1, KW 1, AE 1, matching the paper. Source: https://datasets-server.huggingface.co/rows?dataset=obadx/muaalem-annotated-v3&config=reciters_metadata&split=train&offset=0&length=30
- Some Mushaf names point to broadcast or third-party productions. Mushaf 27.0 is named "المصحف المرتل الإذاعة المصرية" (Egyptian Radio), and Mushaf 19.0's name refers to a Cairo recording. (These names come from the summarised rows; see the first note.)
- Separately, the segmentation model's training data uses 8 reciters from **everyayah.com** (`recitations.yml`). https://github.com/obadx/recitations-segmenter/blob/main/recitations.yml

### 4. Who owns or controls the rights to the recordings?

**Unanswered.** No source read names a rights holder.

- The source websites (IslamWay, MP3Quran, Zekr) are distribution sites. The original rights may sit with the reciters or their estates, recording producers, broadcasters (e.g. Egyptian Radio), or publishers. This could not be determined.
- The authors' own pages do not claim ownership of the recordings.

### 5. What license applies to the audio itself?

**Conflicting / not established.**

| Source | Statement |
|---|---|
| HF dataset card metadata | `license: mit` (https://huggingface.co/api/datasets/obadx/muaalem-annotated-v3) |
| `prepare-quran-dataset` project page footer | "© 2023 المعلم القرآني. جميع الحقوق محفوظة." (All rights reserved.) (https://obadx.github.io/prepare-quran-dataset/) |
| Upstream source websites | Not checked in this task; no license found in the dataset metadata |

The MIT tag was applied by the dataset uploader. Nothing read shows that the uploader held the rights needed to license third-party recordings under MIT, and MIT is a software license that says nothing specific about audio recordings or performers' rights. **The MIT tag is not accepted as establishing rights to the audio.**

Related licenses (for context, not the audio):
- Code `quran-muaalem` and model `muaalem-model-v3_2`: "Quran Muaalem License (QML) 1.0", which is Apache 2.0 plus additional conditions. Commercial use is permitted with conditions: an AI advisory notice to end users, use consistent with Islamic Sharia, no advertisements, and a free-access path if fees are charged. https://github.com/obadx/quran-muaalem/blob/main/LICENSE ; https://huggingface.co/obadx/muaalem-model-v3_2
- `recitations-segmenter` and `prepare-quran-dataset` code: MIT. https://github.com/obadx/recitations-segmenter/blob/main/LICENSE

### 6. Does the license explicitly permit commercial ML training on the audio?

**Unanswered.** MIT, if it validly applied, would not restrict commercial use, but there is no evidence it validly covers the recordings. No source explicitly addresses commercial model training on the audio.

### 6a. Does the license permit academic research use and model training on the audio? (added 2026-12-17, `D-029`)

**Unanswered.**
- No source read addresses research use or research training of the audio specifically.
- The MIT tag is not accepted as establishing rights to the recordings (question 5). It therefore does not establish research-training rights either.
- One upstream source (`zekr.online`) limits reuse to personal non-commercial use (`docs/DATASETS.md`). It is not established that this covers academic model training.

### 7. Redistribution or commercial deployment of models trained on it?

**Unanswered for the audio.** For the authors' *own* model, QML 1.0 permits commercial deployment under its conditions. That is the authors' license on their model weights; it does not settle rights in the underlying recordings.

### 8. Evidence of reciter or rights-holder consent or permission?

**Unanswered.** No consent or permission statement appears in the paper, README, dataset card, project pages, or metadata tables. The paper's Acknowledgement thanks Tajweed advisers but does not mention recording permissions.

## Assessment

The corpus is technically the strongest lead so far: Hafs only, 27 complete Mushafs, 22 expert reciters, 848 h, pause-level segments with verified transcripts. Its audio, however, consists of **third-party recordings collected from IslamWay, MP3Quran and Zekr**. The license question is therefore the same upstream-rights question that affects the other candidates in `docs/DATASETS.md`, now with named sources. The dataset's MIT tag, the "All rights reserved" footer, and the absence of any consent statement mean **commercial training rights are not established**. Under the revised scope (`D-029`), **research-training rights are not established either**. Research-only training may be considered only after they are verified.

## Authors' contact details (published sources only)

| Person | Contact | Published at |
|---|---|---|
| Abdullah Abdelfattah (corresponding author) | quran.muaalem@gmail.com | arXiv:2509.00094v2 PDF ("Correspondence to"); also the README contact section of https://github.com/obadx/quran-muaalem |
| Mahmoud I. Khalil | mahmoud.khalil@eng.asu.edu.eg | arXiv:2509.00094v2 PDF ("Correspondence to") |
| Hazem M. Abbas | hazem.abbas@eng.asu.edu.eg | arXiv:2509.00094v2 PDF ("Correspondence to") |
| Abdullah (project maintainer, GitHub/HF `obadx`) | abdullahmlyossef@gmail.com | https://obadx.github.io/prepare-quran-dataset/ (mailto link; project page, not the paper) |
| Project community | Discord invite linked from the README | https://github.com/obadx/quran-muaalem |

Recommended recipients: quran.muaalem@gmail.com (To), with the two Ain Shams University faculty addresses in CC.

## Revised draft email for the academic scope (2026-12-17, `D-029`; NOT SENT)

Written for the authors of the corpus. It replaces the original draft below, which is kept for the record. It must not be sent without user review.

> **To:** quran.muaalem@gmail.com
> **Cc:** mahmoud.khalil@eng.asu.edu.eg, hazem.abbas@eng.asu.edu.eg
> **Subject:** Research-use licensing question on muaalem-annotated-v3 (arXiv:2509.00094)
>
> Dear Mr. Abdelfattah, Dr. Khalil and Dr. Abbas,
>
> I am [NAME], a final-year student at [UNIVERSITY]. For my final-year project I am building Noor-Al-Mushaf, an academic research prototype that follows a reader's recitation of a selected Quran passage. Your paper "Automatic Pronunciation Error Detection and Correction of the Holy Quran's Learners Using Deep Learning" and the `obadx/muaalem-annotated-v3` dataset are very relevant to our work. Before we use any of the data, we want to be sure we are permitted to, and would be grateful for clarification on a few points:
>
> 1. Is `muaalem-annotated-v3` the 848-hour corpus described in the paper?
> 2. The dataset is tagged MIT on Hugging Face, while the project page states "all rights reserved". Which terms apply to the audio recordings themselves, as opposed to the annotations and code?
> 3. The metadata lists IslamWay, MP3Quran and Zekr as sources. Did you obtain permission from these sites, the reciters (or their estates), or the original producers and publishers for the recordings to be used in research and for model training?
> 4. May a university student use the audio for academic, non-commercial research, including training or fine-tuning a speech model whose weights are not released? Are there conditions, such as attribution or the QML conditions?
> 5. Separately: would sharing the trained model weights, for example as part of the thesis, be permitted? And, for our future planning only, could commercial use ever be permitted, or would that need the original rights holders' permission?
> 6. If the rights sit with others, could you point us to the rights holders we should contact?
>
> We would of course credit your work and the dataset in any use. Thank you for making this research available, and for your time.
>
> Kind regards,
> [NAME]
> [UNIVERSITY / PROGRAMME]
> [EMAIL]

## Original draft email (2026-12-13; superseded by the revised draft above; NOT SENT)

> **To:** quran.muaalem@gmail.com
> **Cc:** mahmoud.khalil@eng.asu.edu.eg, hazem.abbas@eng.asu.edu.eg
> **Subject:** Licensing question on muaalem-annotated-v3 (arXiv:2509.00094)
>
> Dear Mr. Abdelfattah, Dr. Khalil and Dr. Abbas,
>
> I am [NAME], a final-year student at [UNIVERSITY], working on Noor-Al-Mushaf, a Quran recitation-following application that we hope to develop into a commercial product. Your paper "Automatic Pronunciation Error Detection and Correction of the Holy Quran's Learners Using Deep Learning" and the `obadx/muaalem-annotated-v3` dataset are very relevant to our work. Before we use any of the data, we want to be sure we have the right to, and would be grateful for clarification on a few points:
>
> 1. Is `muaalem-annotated-v3` the 848-hour corpus described in the paper?
> 2. The dataset is tagged MIT on Hugging Face, while the project page states "all rights reserved". Which terms apply to the audio recordings themselves, as opposed to the annotations and code?
> 3. The metadata lists IslamWay, MP3Quran and Zekr as sources. Did you obtain permission from these sites, the reciters (or their estates), or the original producers and publishers to redistribute the recordings and allow model training on them? If so, does that permission extend to commercial use?
> 4. Does your understanding of the terms allow a third party to train, and commercially deploy, a model on this audio? Are there any conditions, such as attribution or the QML conditions?
> 5. If the rights sit with others, could you point us to the rights holders we should contact?
>
> We would of course credit your work and the dataset in any use. Thank you for making this research available, and for your time.
>
> Kind regards,
> [NAME]
> [UNIVERSITY / PROGRAMME]
> [EMAIL]

## Unanswered questions (open)

1. Who holds the rights to each of the 27 recordings (reciters or estates, producers, broadcasters, publishers)?
2. What terms of use do IslamWay, MP3Quran and Zekr apply to their downloads? Do they permit redistribution or ML training?
   - When this inquiry was written (2026-12-13, earlier in the day), they had not been checked.
   - The upstream investigation later recorded in `docs/DATASETS.md` (2026-12-13) found the following:
     - MP3Quran: a site-level commercial-use statement, but recording rights unverified;
     - `zekr.online`: personal non-commercial use only;
     - IslamWay: terms not verified.
   - ML training and redistribution remain unresolved for all three.
3. Was any permission obtained from reciters or rights holders? (No statement found.)
4. Which license governs the audio: the HF `mit` tag or the project page's "All rights reserved"?
5. Is commercial model training on the audio permitted, explicitly and in writing?
5a. Are academic research use and model training on the audio permitted, explicitly and in writing? (added 2026-12-17, `D-029`)
6. Is redistribution, and commercial deployment of models trained on the audio, permitted?
7. Exact URLs for rows 8.0–30.0 of `moshaf_metadata` should be re-verified verbatim before being cited externally.

## Sources read (2026-12-13)

- arXiv:2509.00094v2 PDF (local copy) and https://arxiv.org/abs/2509.00094
- https://obadx.github.io/quran-muaalem/ (and `/en/`, HTTP 404)
- https://obadx.github.io/prepare-quran-dataset/
- https://github.com/obadx ; https://github.com/obadx/quran-muaalem (README, LICENSE)
- https://github.com/obadx/recitations-segmenter (README, LICENSE, `recitations.yml`)
- https://github.com/obadx/prepare-quran-dataset (README, LICENSE)
- https://huggingface.co/obadx ; https://huggingface.co/api/datasets?author=obadx ; https://huggingface.co/api/models?author=obadx
- https://huggingface.co/datasets/obadx/muaalem-annotated-v3 (card, raw README, API)
- https://datasets-server.huggingface.co/rows?dataset=obadx/muaalem-annotated-v3&config=moshaf_metadata&split=train&offset=0&length=30
- https://datasets-server.huggingface.co/rows?dataset=obadx/muaalem-annotated-v3&config=reciters_metadata&split=train&offset=0&length=30
- https://huggingface.co/obadx/muaalem-model-v3_2 ; https://huggingface.co/obadx/recitation-segmenter-v2
