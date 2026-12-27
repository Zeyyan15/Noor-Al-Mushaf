# E0 Manual Word-Reference Annotation Protocol

Written 2026-12-26. **Status: PROPOSED, awaiting the user's review.** Documentation only.

> **What this document does not do.**
> - It does not start annotation. No audio was opened, decoded, played or exported to write it. Every count below comes from the frozen split manifest's metadata (`data/processed/muaalem/mualem_split_v1.jsonl`).
> - It does not approve a download. The validation shards still wait for the S7 storage review (`docs/E0_MODEL_READINESS_REVIEW.md` §15).
> - It does not choose the scoring-time schedule, the near tolerance or the false-confirmation limits. Those are proposed separately (`docs/E0_MODEL_READINESS_REVIEW.md` §14) and stay open until the user decides.
> - Permission basis: `D-043` (Muaalem non-commercial academic research use, user-reported, 2026-12-26). Annotation is academic analysis under that permission. It does not grant redistribution or commercial use.

## 1. Why manual references are needed

The S6 headline (`D-040`) is **chunk-level word-position accuracy**. It compares the tracker's single predicted word with a **manually verified** reference word at predefined scoring times. The manifest gives only each clip's word range (`start_word_id` to `end_word_id`), and its `word_timing` field is empty for every record (`docs/MUALEM_METADATA_INVENTORY.md`). Dataset-derived ranges are **not ground truth** and must never silently replace manual references.

So no headline figure can exist until a set of clips has manual word timings.

## 2. Scope of this first annotation set

| Item | Proposal |
|---|---|
| Split | **Validation only** (reciters 4, 12 and 27; Mushafs 4.0, 12.0 and 27.0) |
| Passage | Juz 30 (78:1–114:6), the content of the validation shards to be re-downloaded |
| Purpose | the E0 diagnostic headline on validation, and later validation tuning (S6 §11) |
| Not included | test reciters (1, 5, 8, 24), whose annotation is a separate later proposal (§10); training reciters, whose clips are used only for labelled smoke tests (`D-043` item 3) and never for headline figures |

Available validation material (metadata only):

| Mushaf | Reciter | Juz 30 clips | Juz 30 audio | Median clip | Longest clip | Juz 30 words in clips |
|---|---|---|---|---|---|---|
| 4.0 | 4 | 584 | 0.98 h | 5.7 s | 20.1 s | 2,305 |
| 12.0 | 12 | 574 | 1.08 h | 6.3 s | 21.2 s | 2,314 |
| 27.0 | 27 | 592 | 0.90 h | 5.1 s | 19.4 s | 2,305 |

All 37 Surahs of Juz 30 and all 12 Ayahs of the six `D-027` identical-Ayah pairs are present for each of the three reciters.

## 3. Proposed sample size

**40 clips per validation reciter, 120 clips in total.**

| Quantity | Estimate |
|---|---|
| Audio to annotate | about 120 × 6 s ≈ **12 minutes** |
| Words to time | about **480** (about 4 words per clip) |
| Annotation effort, first annotator | about 10–15 minutes of work per minute of audio: **2–3 hours** (an estimate, not measured) |
| Second-annotator effort (§7) | about 1 hour for the 36-clip overlap subset |

Why this size:
- It is small enough for one qualified annotator and one reviewer to finish in a few sessions.
- It gives roughly 1,000–1,400 scoring points under a 0.5-second schedule, enough to see where the tracker fails. It is **not** enough for a precise per-reciter estimate. With 3 validation reciters the reciter-cluster bootstrap has only 10 distinct resamples (S6 §10), and every report must say so.
- It can grow later without redoing anything, because selection is seeded and stratified (§4).

## 4. Clip-selection strategy

Selection uses **metadata only** and is fixed **before any model is run**. It never looks at model output.

For each validation reciter, 40 clips:

| Stratum | Clips | Why |
|---|---|---|
| Identical-Ayah clips (all 12 Ayahs of the six `D-027` pairs) | 12 | feed the separate `D-027` table (S6 §4.1). They are excluded from the headline by `D-040`, but their pause and boundary points still need references |
| First voiced Ayah after an unvoiced Basmala (`follows_unvoiced_basmala`) | 4 | the tracker must skip the unvoiced Basmala words (S6 §5) |
| Clips whose end word's matching text recurs elsewhere in Juz 30 (repeated words) | 4 | the S6 §4.2 error-analysis category |
| Clips containing a small-letter word (ۥ ۦ ۧ ۨ, absent from the E0 model vocabulary) | 4 | the accepted Uthmani-spelling limitation, reported separately (§8 of the E0 review, `D-043` item 6) |
| Remaining clips, stratified by duration tertile (short, medium, long) | 16 | the general case |

Rules:
1. **Seeded.** A fixed, recorded seed drives the random draws inside each stratum.
2. **Disjoint strata.** A clip counts in the first stratum it qualifies for, in table order.
3. **Excluded clips.** S5 exclusions (quarantined, unscored, unsupported mappings) are never selected. Clips with unreliable timestamps (S5 §4) are skipped.
4. **Selection manifest.** The selected `segment_uid`s, the strata, the seed and the manifest SHA-256 are written to a selection file before annotation begins. The file holds no audio. Its hash is recorded.
5. **No replacement after listening.** If a selected clip turns out to be unusable (§6.5), it is flagged and excluded with its reason. It is not swapped for an easier clip after the annotator has heard it.

## 5. Word-position reference definition

### 5.1 What is annotated

For every selected clip, the annotator marks a time interval for each **voiced passage word** in the clip, and every silent stretch between words.

- **Word interval:** `[start, end)` in seconds from the start of the clip, at 10-millisecond resolution, labelled with the word's stable ID (`surah:ayah:word`, for example `89:1:1`).
- **Pause interval:** a silence (breath, waqf or sakt) of at least 150 milliseconds between words, labelled `PAUSE`.
- **Leading and trailing silence:** labelled `PAUSE`.

The **reference at a scoring time *t*** is the word whose interval contains *t*. If *t* falls in a `PAUSE` interval, the point has no position reference. It is unscored for position and falls under the false-move check (S6 §2.1, §6.2).

### 5.2 Boundary rules

| Situation | Rule |
|---|---|
| A word starts | at the onset of its first audible sound |
| A word ends | at the offset of its last audible sound, **including** madd elongation and ghunna |
| Two words with no silence between them | the boundary is where the next word's first letter becomes audible |
| Idgham or iqlab across a word boundary (the sounds merge) | the boundary goes at the midpoint of the merged sound, and the word pair is flagged `MERGED` |
| A short silence under 150 ms | it belongs to the word before it; no `PAUSE` interval |
| Sakt (a brief stop without breath) | a `PAUSE` interval if it lasts at least 150 ms |

`MERGED` boundaries are kept and reported. Agreement is measured with and without them (§7.2). How the flag is stored is fixed by A-8 (§9.1).

### 5.3 Labels come from the frozen data, never from typing

The annotator never types Arabic. For each clip, a printed or on-screen list shows the clip's words in order, each with its word ID and its **canonical Tanzil display text** taken from the frozen passage data. The annotator chooses labels from that list. This keeps the canonical text untouched and prevents spelling slips.

### 5.4 What the annotator does not judge

- **No pronunciation or Tajweed judgement.** The annotation marks *where* each word is, not *how well* it was recited (`D-007`).
- **No model output** is shown to the annotator, before or during annotation.

### 5.5 Clips that cannot be annotated as specified

The annotator flags the clip, with a short reason, and moves on:
- `TEXT_MISMATCH`: the audio does not match the clip's word range (a missing, extra or different word);
- `REPEAT_IN_CLIP`: the reciter repeats a word or phrase within the clip. The repeated occurrence is labelled with the same word ID and flagged;
- `UNCLEAR_AUDIO`: noise or clipping prevents placing a boundary;
- `CUT_WORD`: the clip starts or ends in the middle of a word.

Flagged clips are excluded from the headline and counted in the report, with their reasons.

## 6. Annotation tool and workflow

### 6.1 Tool (proposal; nothing installed)

**Audacity label tracks**, or **Praat TextGrids** as the alternative. Both are free desktop programs that work fully offline.

- Audacity exports a plain-text label file: one `start<TAB>end<TAB>label` line per interval. That maps directly onto §5.1.
- **No cloud or hosted tool** (for example a hosted Label Studio) is used, because uploading dataset audio to a third party needs its own permission (S7 §4.4).
- **Installing either tool needs the user's approval.** Neither is installed by this proposal.

### 6.2 Audio for the annotator

The clips are embedded in Parquet shards, and annotation tools need a playable file. Annotation therefore needs **temporary WAV copies** of the selected clips only:

- written under `data/interim/annotation-<run-id>/` (gitignored, checked: `.gitignore` covers `data/interim/`);
- 16 kHz mono, about 32 KB per second, so about **23 MB** for 120 clips of about 6 s;
- deleted when annotation and review finish, following the S7 deletion procedure (§7.3 of the S7 plan), with the deletion logged.

S7 §4.3 says decoded audio is not written back to disk unless an approved step needs it. **This export is such a step and needs the user's explicit approval.**

### 6.3 Workflow

1. Generate the selection manifest (§4) and the per-clip word lists (§5.3).
2. Export the temporary WAV files for the selected clips only (after approval).
3. **First annotator** labels all 120 clips.
4. **Second annotator** independently labels the overlap subset (§7.1), without seeing the first annotator's labels.
5. Compute agreement (§7.2), and resolve disagreements (§8).
6. Convert the final label files into one reference file (§9), check it automatically (§6.4), and record its SHA-256.
7. Delete the temporary WAV files and log the deletion.

### 6.4 Automatic checks on each label file

- Every voiced word in the clip's range appears exactly once, in order (unless flagged `REPEAT_IN_CLIP`).
- Every label is a word ID from the clip's list, or `PAUSE`.
- Intervals don't overlap, have positive length, and cover the clip from 0 to its duration without gaps.
- No interval extends beyond the clip's duration.

## 7. Independent second review

### 7.1 Overlap subset

The second annotator independently labels **12 clips per reciter (36 in total, 30%)**. They are drawn with the seed from the selection manifest: 4 identical-Ayah clips and 8 from the other strata.

### 7.2 Agreement measures

| Measure | Definition | Proposed acceptance level |
|---|---|---|
| Scoring-point agreement (primary) | the share of scoring points (under the approved schedule) where both annotators give the same reference word or both give `PAUSE` | at least 95% |
| Boundary difference | the median and 90th percentile of the absolute time difference between matching boundaries | reported; median at most 50 ms is the expectation |
| `PAUSE` agreement | the share of `PAUSE` intervals of at least 150 ms found by both | reported |
| Flag agreement | whether both flagged the same clips | reported |

Agreement is reported with and without `MERGED` boundaries.

**If scoring-point agreement falls below 95%:**
1. compare the disagreements to find the cause;
2. refine the boundary rules in §5.2;
3. have the first annotator revise all 120 clips under the refined rules;
4. measure agreement again on a fresh overlap subset.

The 95% and 50 ms figures are **proposals** for the user to approve or change.

### 7.3 Annotator qualifications

Both annotators must be able to follow Quranic recitation word by word, for example a hafiz or a qualified Quran teacher. Annotators are identified in project records only by role pseudonyms (`ANN-1`, `ANN-2`, `ADJ`). Their names are not written into the repository.

## 8. Disagreement resolution

1. **Within tolerance.** Boundaries differing by 50 ms or less: the first annotator's boundary is kept.
2. **Larger boundary differences, or a different word at a scoring point:** both annotators listen together and agree a corrected boundary under §5.2.
3. **Still unresolved:** a third person (`ADJ`) with the same qualifications decides.
4. **Logged.** Every resolved disagreement is recorded in an adjudication log: clip, word, both original boundaries, the final boundary, who decided, and why. The log holds no audio.
5. **Rule changes** that come out of disagreements are written back into §5.2, with the date, and applied to all clips.

## 9. Reference file and its storage

### 9.1 Format

One JSON Lines file, one record per clip:

```json
{"segment_uid": "...", "reciter_id": 4, "duration_s": 5.72,
 "intervals": [{"start": 0.00, "end": 0.31, "label": "PAUSE"},
               {"start": 0.31, "end": 0.98, "label": "89:1:1"}],
 "flags": [], "annotator": "ANN-1", "reviewed_by": "ANN-2",
 "protocol_version": "e0-annotation-v1"}
```

**`MERGED` boundaries (A-8, approved 2026-12-26).** A merged boundary (§5.2) is stored as `"merged_with_next": true` on the **earlier** word's interval, for example `{"start": 0.98, "end": 1.42, "label": "89:1:2", "merged_with_next": true}`. It means the earlier word is merged with the word that immediately follows it, and it marks that one boundary, at the earlier interval's `end`. It may appear only on a word interval followed by another word interval: never on `PAUSE`, never on the last interval. If absent, it means `false`. It doesn't change the canonical text, word IDs or the §5.2 boundary rules.

The file holds **no audio and no Arabic text**: only clip IDs, times, word IDs, flags and role pseudonyms.

### 9.2 Storage and privacy

| Rule | Proposal |
|---|---|
| Location | `data/annotations/muaalem/<dataset-revision>/e0-validation-v1.jsonl` |
| Version control | **not committed.** `data/annotations/` is gitignored (A-6, `D-046`, applied 2026-12-26) |
| Why not committed | annotations are derived data and inherit the audio's permissions (S7 §6). `D-043` grants no redistribution, and a pushed repository would be redistribution |
| Integrity | its SHA-256 is recorded in the E0 run's frozen configuration (S6 §11.3) |
| Retention | no longer than the permission and the E0/E1 evaluation need it (S7 §7.1) |
| Personal data | the reciters are identified only by the dataset's numeric `reciter_id`. Annotators appear only by role pseudonym |
| Cloud | not stored in OneDrive or another synced folder. The project folder is not under the OneDrive folder (checked 2026-12-26) |
| Temporary audio | §6.2: deleted after annotation, with the deletion logged |
| Logs | annotation scripts log clip IDs and counts only, never audio (S7 §8.2) |

## 10. Later: test-set annotation (not proposed here)

The headline compared with the 85% target must come from the **test** reciters, annotated under this same protocol. That needs its own approval of size and timing. Points to settle then:
- annotating test clips doesn't tune anything, but the annotators must never see model output, and test results are computed only once per frozen configuration (S6 §11.4);
- the size should be decided against the confidence-interval widths that the validation results show.

## 11. Decisions needed before annotation can start

| # | Decision |
|---|---|
| A-1 | Approve this protocol (sample size, strata, reference definition and boundary rules) or change it. **Approved 2026-12-26 (`D-046`)**, with the values in `docs/E0_ANNOTATION_WORKFLOW.md` §1.1 |
| A-2 | Choose the tool (Audacity or Praat) and approve installing it. **Approved 2026-12-26 (`D-046`): Praat**; installed when the annotators are arranged |
| A-3 | Approve exporting temporary WAV copies of the selected clips only (§6.2). **Approved 2026-12-26 (`D-046`)** |
| A-4 | Name who acts as `ANN-1`, `ANN-2` and `ADJ` (recorded in the project only by these pseudonyms). **Open**: the people are not yet arranged |
| A-5 | Approve the agreement levels (95% scoring-point agreement; 50 ms boundary tolerance). **Approved 2026-12-26 (`D-046`)** |
| A-6 | Approve adding `data/annotations/` to `.gitignore`. **Approved and applied 2026-12-26 (`D-046`)** |
| A-7 | Fix the scoring-time schedule (S6 Q1a), because the agreement measure uses it. **Settled 2026-12-26 by `D-045`** (Q1a): a fixed 0.5-s audio-time grid from each clip's start |
| A-8 | How a `MERGED` boundary is stored. **Approved 2026-12-26: option (a)**, `"merged_with_next": true` on the earlier word (§9.1; `docs/DECISIONS.md`) |

Annotation also needs the validation shards on disk. The storage plan is approved (`D-042`, 2026-12-26); the validation download itself still waits for G4. A-1 to A-6 remain open.
