# S6: Evaluation Protocol

Implementation Phase 2 foundation task S6 (`docs/PHASE2_READINESS_REVIEW.md` §2). Written 2026-12-25. **Adopted under `D-040`** (2026-12-25), with the qualifications recorded there. Documentation only.

It refines, and does not replace, `docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md` §5 (evaluation design), §5.5 (latency, `D-026`) and §5.7 (error analysis). The inputs come from S5 (`docs/S5_EVALUATION_INPUTS.md`); the metric functions are S4 (`ml/acoustic/metrics.py`).

> **Status of this protocol.**
> - **No evaluation has been run.** No audio was opened, nothing was downloaded, and no model was run or trained.
> - Evaluation needs permitted audio and an approved model. Both are blocked: Muaalem and AQQD are **not approved**, no E0 model is registered, and `D-032` (hardware) is pending.
> - The decisions D-S6-1 to D-S6-9 were approved on 2026-12-25 and recorded as **`D-040`** (§15). Q1 was answered by the user: the headline is **chunk-level word-position accuracy** (§3.2). Items marked **OPEN** still have no answer.
> - The only numbers in this document are the **synthetic** worked examples in §13. They show how the metrics are calculated and **say nothing about real-world performance**.
> - **Adoption does not authorise evaluation or model experiments** (user, 2026-12-25).

> **Gates that stay visible (user, 2026-12-25).**
> 1. **No 85% result can be claimed yet.** It needs a manually annotated reference set (§16 Q8) **and** permission to use that set's audio (`D-025`, `D-029`, §16 Q12).
> 2. **The scoring-time schedule is open** (§16 Q1a). It must be fixed before the evaluation code is implemented.
> 3. **Dataset-reference metrics are not ground truth.** The manifest-range figures (§2.2) are useful diagnostics, but they never silently replace manually verified references, never fill in for a missing manual reference, and are never compared with the 85% target.
> 4. **The SRS mismatch is unresolved** (§16 Q14). It must be settled before the final evaluation requirement is presented as fully aligned with the SRS.
> 5. **The near tolerance is undefined** (§16 Q15). It must be set by the user before the metric is implemented; no default is assumed.

> **Update 2026-12-26 — `D-045` (gate G6).** The user approved the values proposed in `docs/E0_MODEL_READINESS_REVIEW.md` §14.5 for Q1a, Q1b, Q2 and Q15. Items 2 and 5 above are therefore **resolved**; items 1, 3 and 4 stay open. See the resolution note at the end of §16. The rules of this protocol are unchanged.

## 1. Binding rules

These follow from existing decisions and from the S6 request, and every evaluation report must follow them.

| # | Rule | Source |
|---|---|---|
| P1 | Recognition (transcript) quality and Quran word-position quality are **separate metric families**, in separate tables. A good transcript score is never evidence of correct positioning. | design §5.4, S4 |
| P2 | `UNCERTAIN` is **never silently counted** as correct or as an error. Each metric states how it treats `UNCERTAIN` (§3.3). | S6 request |
| P3 | **Coverage and accuracy are separate numbers** and are always reported together. Confirmed-only accuracy (accuracy among confirmed decisions) is labelled as such, always shown next to coverage, and never presented as plain accuracy (`D-040`). | design §5.4.2 |
| P4 | Correct abstentions at identical-Ayah scoring points are reported **separately** from ordinary outcomes, and these points are **not** pooled into the headline accuracy. | design §5.4.2, `D-027`, `D-040` |
| P5 | **Test data never influences** a threshold, model, unit set or any other choice. Tuning uses validation reciters 4, 12 and 27 only; test reciters 1, 5, 8 and 24 are evaluated **once per frozen configuration**. | design §5.1, `D-021`, `D-024` |
| P6 | The **85% final position-accuracy target is preserved**. Under `D-040` it is compared with **chunk-level word-position accuracy** (§3.2), against manually verified reference words on the held-out test set. The SRS still words the requirement in terms of "segments aligned to the correct reference text segment", and its requirement ID is inconsistent (NFR-02 in the requirements table, NFR-07 in the test table). Both are recorded as open (§16) and not changed here. | SRS; `docs/PHASE1_ARCHITECTURE.md` §7.1; `D-040` |
| P7 | The **final latency target is preserved** as defined in `D-026`: end-to-end chunk latency p95 ≤ 2.5 s, measured from `t_c0` to `t_ui` with real-time playback, and a growing backlog fails whatever the p95. Clip-end user-perceived delay is reported separately, with no threshold. | `D-026`, design §5.5 |
| P8 | **Backend latency and end-to-end latency are different figures** and are labelled as such. A backend-only figure is labelled **partial** and never used to claim the target. | design §5.5 |
| P9 | Every report carries a **data kind** (`SYNTHETIC`, `VALIDATION`, `TEST`). Only a `TEST` report on a frozen configuration, with real permitted audio, can be compared with a final target. A `SYNTHETIC` result never demonstrates real-world performance. | S4 `DataKind` |
| P10 | Results on the Muaalem expert test set are reported as **"Muaalem expert test, 4 reciters"**, never as product accuracy for learners, women, children or phone microphones. | design §5.8 |
| P11 | Nothing is dropped silently. Every clip is either scored, or counted under a stated reason (unscored, excluded, failure). | S5 |

## 2. Evaluation units and outcome classes

### 2.1 Headline unit: scoring points (`D-040`)

The tracker reports **one current word position** (or a non-position status), never a word range. Its headline evaluation therefore compares that single position with a reference word, at fixed times.

- **Scoring point.** A timestamp on a recitation's audio, from a **predefined schedule** fixed before any run and never derived from model output. The schedule itself is **OPEN** (§16 Q1a).
- **Reference.** The word being recited at that timestamp, from a **manual annotation** (word timing by a qualified annotator, with a second-annotator check on a sample, as in design §5.6). Manifest clip ranges are dataset-derived and are **not** a manual reference.
- **Prediction.** The tracker's output that applies at the scoring point: its status and, if `POSITION_AVAILABLE`, its word position. Whether this is the output *for audio up to the timestamp* or the output *displayed at that wall-clock time* (which includes latency) is **OPEN** (§16 Q1b).
- **Pauses.** A scoring point that falls where no word is being recited has no position reference. It is unscored for position and falls under the false-move check (§6.2).

**Outcome classes** at a scoring point whose reference is outside any identical-Ayah copy (a *non-ambiguous* scoring point):

| Class | Condition |
|---|---|
| `CORRECT` | `POSITION_AVAILABLE`, predicted position = reference position (exact match only) |
| `NEAR` | `POSITION_AVAILABLE` (a confirmed position), not the exact reference position, but within ±k words. **k is not defined yet (§16 Q15); no default is assumed.** Not correct; counted as a false confirmation |
| `WRONG` | `POSITION_AVAILABLE`, more than k words away; not correct; counted as a false confirmation |
| `ABSTAINED` | `UNCERTAIN`: **not correct**, reported separately |
| `REJECTED` | `OFF_PASSAGE` (wrong for on-passage audio) |
| `NO_SPEECH` | `WAITING` or `PAUSED`-type output while a word is being recited |
| `FAILED` | `INVALID_AUDIO` or `PROCESSING_ERROR` |

**Near and uncertain are different outcomes.** Both are incorrect for headline accuracy, but they stay **separate categories** and are never merged:
- `NEAR`: the tracker **confirmed a position**, just not the exact reference position. It is a confirmation, so it counts in coverage and in the false-confirmation rate.
- `ABSTAINED` (`UNCERTAIN`): the tracker **confirmed no position**. It is not a confirmation, so it does not count in coverage or in the false-confirmation rate, and it is reported as the uncertain rate.

Until k is defined (§16 Q15), `NEAR` and `WRONG` can't be told apart. Implementations must then report a single "confirmed, not exact" count, without inventing a split.

Scoring points whose reference lies inside an identical-Ayah copy are scored separately (§4).

**Prerequisite.** No headline figure can be computed until a manually annotated reference set exists. Its size and method are OPEN (§16 Q8), and the annotation needs the same audio permission as the evaluation (`D-025`, `D-029`).

### 2.2 Secondary units with the dataset reference (not the headline)

These need no manual annotation, but their reference is the manifest's clip range. It is dataset-derived and adapter-verified, **not manually verified**. Results are labelled "dataset reference" and are **never compared with the 85% target**.

- **T1, clip-end word.** One S5 `ClipInput` fed alone with its passage (the clip's own Surah; the Juz 30 passage as a separate run). The tracker's final output after the clip is compared with the clip's `end_position`, using the classes of §2.1. Identical-Ayah clips (`expected_outcome = UNCERTAIN_IDENTICAL_AYAH`) are scored under §4. **`D-049` (2026-12-26):** if the final output is `WAITING` or `PAUSED` and a retained highlight is shown, the clip end is scored as that highlighted word; `UNCERTAIN`, `OFF_PASSAGE` and failures keep their classes. The literal final-output figure is reported beside it.
- **T2, clip boundaries.** An S5 `StreamSpec` with inserted silence (§6.2). Scored at the end of the silence after each clip, against that clip's end position (`boundary_reference_positions`).

### 2.3 T3: off-passage rejection

**Input.** An S5 `OffPassageInput`: a clip with a wrong MVP passage.

**Outcome.** A `POSITION_AVAILABLE` at any point while the clip plays is a **false confirmation**. `UNCERTAIN`, `OFF_PASSAGE` and `WAITING` are acceptable. Failures are counted separately. T3 needs no word reference.

## 3. Metric definitions

### 3.1 Recognition and transcript quality (diagnostic family)

All of these compare the **free greedy CTC decoding** of the model output (S4 `greedy_ctc_decode`, with no passage constraint) against the Tanzil units of the clip's `word_ids`, built by S1/S2.

| Metric | Definition | S4 function |
|---|---|---|
| **CER** (character error rate) | (S + D + I) / N over the units of the evaluated inventory, with blank removed and the word separator excluded by default. Reported per inventory: `ar-letters-v1` and `ar-letters-diacritics-v1`. | `unit_error_rate` |
| **LER** (letter error rate) | CER computed on **letters only**: for the diacritics inventory, diacritic units are removed from both sides first. For `ar-letters-v1`, LER = CER. Lets the two inventories be compared on letters. | `unit_error_rate` after filtering (helper not built, §14) |
| **WER** | word-level (S + D + I) / N, words split at the separator `|`, both sides from the same unit set | `transcript_quality` |
| Exact-word accuracy | reference words reproduced exactly, after alignment / reference words | `transcript_quality` |
| PER | as CER, for phoneme units (E2 only) | not built (E2) |

Rules:
- **Aggregation.** Edit counts are summed over clips, then divided (corpus-level rate), not averaged per clip. A per-clip mean may be shown as a secondary figure, labelled.
- **Scale.** CER and WER can exceed 100% because of insertions. They are not clipped.
- Every table in this family is labelled ***diagnostic***. These numbers are never compared with the 85% target.

### 3.2 Word-position quality (primary family)

Computed over **non-ambiguous scored scoring points** (§2.1) for the headline. The same formulas apply to the secondary units of §2.2, which are labelled "dataset reference".

| Metric | Definition | `UNCERTAIN` treated as |
|---|---|---|
| **Chunk-level word-position accuracy** (headline; compared with the 85% target; `D-040`) | `CORRECT` / non-ambiguous scored points | **not correct**; counted in the denominator and reported separately as the uncertain rate |
| **Coverage** | confirmed / scored | the abstention is what coverage measures |
| **Confirmed-only accuracy** | `CORRECT` / confirmed. Always reported **alongside coverage**, never alone | excluded by definition |
| Within-k accuracy (error analysis) | (`CORRECT` + `NEAR`) / non-ambiguous scored points, with k as defined by the user (§16 Q15). Not a headline figure; not computed until k is set | not correct |
| **False-confirmation rate (FCR)** | confirmations at a wrong position / confirmed, plus every identical-Ayah confirmation without `D-027` evidence (§4), plus every T3 confirmation (reported per task) | excluded (an abstention is not a confirmation) |
| **Uncertain rate** | `ABSTAINED` / scored | the quantity measured |
| Off-passage rate | `REJECTED` / scored (on-passage audio) | separate |
| No-speech rate | `NO_SPEECH` / scored | separate |
| **Failure rate** | `FAILED` / all decisions (scored or not) | separate |
| **Position error** (signed) | predicted − reference position, in words, at every confirmed point. Positive: ahead of the reciter. | not applicable |
| **Position distance** | \|position error\|: mean, median, p90, p95, max, and the **full count at each word distance** (no chosen cut-off bins) | not applicable |
| Word coverage (T2) | distinct reference words correctly confirmed at least once / distinct reference words | not applicable |
| Calibration and ranking | ECE and reliability diagram (fitted on validation, reported on test), risk-coverage curve, AUROC of confidence | not applicable |

Notes:
- **No range metrics.** The tracker produces no predicted word ranges, so range IoU and exact-segment matching are **not** computed, and IoU is kept out of the headline (`D-040`). Range-based options for Q1 were rejected.
- Every non-ambiguous scored point lands in exactly one class, so **the shares add up to 100%**: `CORRECT` + `NEAR` + `WRONG` + `ABSTAINED` + `REJECTED` + `NO_SPEECH` + `FAILED`. Reports show this full breakdown, not only the headline.
- **Coverage** follows S4 (confirmed / scored), which is stricter than the design doc §5.4.2 wording "share of decisions that are not `UNCERTAIN`" (`D-040`, D-S6-3). The design doc text is unchanged.
- **Error distribution.** S4 computes `p95_abs_error` with linear interpolation (`numpy.percentile` default). The protocol keeps that for position errors, and uses nearest-rank for latency (§8.3).

### 3.3 Denominators

| Population | What is included |
|---|---|
| **scored** | scoring points in the evaluated split, scope and passage mode whose reference is a scored word (not Basmala, not 109:1, not a pause). Failures are included (counted as not correct). |
| **non-ambiguous scored** | scored points whose reference is outside every identical-Ayah copy of the passage |
| **identical-Ayah scored** | scored points whose reference lies inside a copy (§4) |
| **confirmed** | scored points whose output is `POSITION_AVAILABLE` |
| **all decisions** | every output considered, including unscored ones |

For the secondary T1 units (§2.2), replace "scoring point" with "clip". S5 already excludes rows mapped onto unscored words, so on the current manifest every T1 clip is scored.

### 3.4 Mapping to S4

S4 `position_tracking_quality` scores *decisions* against reference positions, one decision per reference, which is exactly the scoring-point model.
- It provides chunk-level word-position accuracy (`accuracy`), confirmed-only accuracy (`precision`), `false_confirmation_rate`, `uncertain_rate`, `off_passage_rate`, `coverage`, `word_coverage`, `failure_rate` and the position-error statistics.
- Feeding it one (status, position) per scoring point with the manual reference word gives the headline. Feeding it one per T1 clip with `end_position` gives the secondary dataset-reference figure.
- S4's `tolerance_words` argument defaults to 1. That default is a code convenience, **not** an approved tolerance: protocol code must pass the user-defined k (§16 Q15) explicitly, and must not use within-tolerance output before k is set.
- It does **not** yet give the outcome classes (`NEAR`, `NO_SPEECH` split out), the identical-Ayah classes, T2 boundary handling, grouping, confidence intervals or latency (§14).

## 4. Repeated words and identical Ayahs

### 4.1 Identical Ayahs (`D-027`)

**Headline scoring points.** A scoring point whose reference word lies inside one copy of an identical-Ayah group is an *identical-Ayah scoring point*. Until the following Ayah (or a valid same-breath lead-in) has been recited, `D-027` requires `UNCERTAIN` there, so these points are scored with the classes below and not in the headline (`D-040`, D-S6-6).

**Secondary T1 clips.** S5 marks a clip `UNCERTAIN_IDENTICAL_AYAH` when it lies entirely inside one copy. A lone clip has no following-Ayah evidence and no same-breath lead-in, so `D-027` requires `UNCERTAIN`.

| Class | Condition | Verdict |
|---|---|---|
| `CORRECT_ABSTENTION` | `UNCERTAIN` (and, if the output exposes candidates, both copies listed) | correct behaviour |
| `CORRECT_ABSTENTION_INCOMPLETE` | `UNCERTAIN`, but the candidate list misses a copy | reported; not a violation |
| `PREMATURE_CONFIRMATION` | `POSITION_AVAILABLE` at the right copy without `D-027` evidence | **violation**, even though the position is right |
| `WRONG_COPY_CONFIRMATION` | `POSITION_AVAILABLE` at the other copy | **violation**, severe |
| `OTHER_CONFIRMATION` | `POSITION_AVAILABLE` elsewhere | error |
| `REJECTED` / `NO_SPEECH` / `FAILED` | as in §2.1 | error / separate |

Reported in a **separate table**, per pair and per split:
- the correct-abstention rate;
- **premature and wrong-copy confirmation counts.** These must both be **0**. Any non-zero count fails the `D-027` safety requirement, whatever the headline accuracy;
- all other classes.

These points and clips are **excluded from the headline denominator** (P4, `D-040`). They are counted in the overall FCR (§3.2), because confirming them without evidence is a false confirmation.

T2 (with context), per pair:
- **resolution rate**: the copy is confirmed correctly once the following Ayah arrives;
- **resolution delay**, in clips and seconds;
- **unresolved-at-end rate**: the stream ends on the copy;
- wrong-copy confirmations: must be 0.

**Passage modes.** Single-Surah passages contain the four within-Surah pairs (83:9/83:20, 83:23/83:35, 84:2/84:5, 109:3/109:5). The Juz 30 passage contains all six, adding 79:33/80:32 and 82:13/83:22. Each mode is reported separately.

**Same-breath route.** It cannot be tested with real audio at present. It needs a preceding Ayah in the same breath as the copy, and clips are single Ayahs (two-Ayah clips are quarantined, `D-020`). T2 concatenation inserts a silence, which defeats the route by design. Same-breath behaviour stays covered by the S3 synthetic tests only, and reports must say so.

### 4.2 Repeated words (not identical Ayahs)

- Clips whose end word's matching text occurs elsewhere in the passage (a *repeated word*) stay in the headline.
- They are also reported as an error-analysis category, together with *near-repeat* Ayahs (e.g. 94:5/94:6, and the shared opening of 83:8/83:19).
- The category is derived at evaluation time from the passage words (frozen `text_norm`). S5 does not compute it yet (§14).
- There is no special scoring rule. A wrong end at another occurrence of the same word is a `WRONG` with its distance recorded, and is listed in the confusion table (design §5.7).

## 5. Basmala and unscored words

- **What is unscored.** The Basmala words `S:1:1`–`S:1:4` of Surahs other than 1 and 9 (`D-022`), and the words of 109:1 (`D-019`, `D-023`). They stay in the passage (positions and IDs never shift) and are listed by S5 as unscored. No reference ever points at them, because no audio exists for them.
- **T1.** No clip covers them; S5 excludes any row that does. Clips starting right after the Basmala (`follows_unvoiced_basmala`) are scored normally and also reported as a category, because the tracker must skip the unvoiced prefix.
- **T2.**
  - A Surah stream starts at the first voiced word: position 4, or 109:2 in Surah 109.
  - Any **confirmation of an unscored position** is counted as a **false confirmation**, because no such audio exists in these streams. It is reported separately as "confirmed unvoiced word".
  - This rule applies only to Muaalem-derived streams. Real users do recite the Basmala, and the user-condition plan (design §5.8.2) must score it.
- **Al-Fatiha 1:1** is an ordinary scored Ayah.
- **Counts.** Every report shows how many passage words were unscored and why.

## 6. Continuous recitation (T2), pauses and variants

### 6.1 Streams

S5 streams are a reciter's clips of one Surah in one Mushaf, in recitation order. Clip relations (`contiguous`, `gap`, `overlap`, `backward`) are reported for every stream, so gaps caused by missing clips are visible.

### 6.2 Inserted silence and pauses

- **Silence between clips** is digital silence of a fixed length. The length is **OPEN** (§16 Q4). Since `D-027` treats a pause as defeating the same-breath route, every clip boundary acts as a pause.
- **During inserted silence**, decisions are **unscored for position**. The confirmed position **must not change**: any change counts as a **false move** (a safety count, reported per stream). `WAITING` or `PAUSED`-type behaviour is expected.
- **Pauses inside clips** (natural) are not annotated. They are not scored separately until word timestamps exist (design §5.6).
- **Caveat.** Concatenation removes real between-clip context: breath, room tone and natural pause lengths (design §5.3). T2 approximates continuous recitation; it does not replace real full recordings.

### 6.3 Boundary scoring

At each boundary the §2.1 classes apply, against the clip end position (a dataset reference, §2.2; not compared with the 85% target). Reported per stream and pooled:
- **clip-boundary position accuracy**: correct end / boundaries;
- coverage, FCR and uncertain rate at boundaries;
- false moves during silence;
- clip-end user-perceived delay (§8).

### 6.4 Variants

| Variant | Event | Correct at the edited boundary | Error |
|---|---|---|---|
| **T2-skip** | an inner clip dropped | confirm the post-skip clip's end, or `UNCERTAIN` | confirming any word of the dropped clip as the current position ("unrecited-word confirmation"), or any other wrong position |
| **T2-restart** | the previous clip repeated | move back to the repeated clip's end, or `UNCERTAIN` if the target is ambiguous (design §4.4 step 5) | holding the forward position as confirmed, or any other wrong position |
| **T2-sub** | one clip replaced by a non-neighbouring Ayah of the same Surah (same reciter and Mushaf) | see §6.5 | see §6.5 |

Each variant also reports **recovery**: correct position at the next unedited boundary, and the delay in clips.

### 6.5 Substitute-clip scoring (`D-040`, D-S6-5)

The substitute is audio of a different Ayah of the same passage. In real use, this is a reciter jumping to another Ayah. The S5 boundary reference is what was actually recited: the substitute's own end.

| Class at the substitute boundary | Verdict |
|---|---|
| `HOLD`: `UNCERTAIN`, position unchanged | acceptable (safe) |
| `FOLLOW`: confirmed at the substitute's true end | acceptable (correct tracking of a jump), reported separately from `HOLD` |
| `FALSE_PROGRESS`: confirmed at or beyond the **replaced** clip's expected position | **error, severe**: the reciter did not recite that Ayah |
| `OTHER_WRONG`: any other confirmation | error |
| `REJECTED` / `FAILED` | error / separate |

Reported:
- rates for `HOLD`, `FOLLOW`, `FALSE_PROGRESS` and `OTHER_WRONG`;
- the recovery rate and delay after the substitute.

`FALSE_PROGRESS` counts toward FCR. T2-sub is **not** pooled into the headline.

## 7. Off-passage (T3)

- **False-confirmation rate on negatives:** confirmed negatives / negatives. Lower is better; any confirmation is a safety failure.
- Rejection rate (`OFF_PASSAGE`), uncertain rate and failure rate on negatives.
- Clips with no safe negative passage (S5 `OffPassageSkip`) are counted and reported.
- Negatives are built within the same split; only validation negatives are used for tuning.

## 8. Latency

### 8.1 Definitions (`D-026`, design §5.5; unchanged)

Timestamps:
- `t_c0`: playback time of the chunk's first new sample;
- `t_c1`: playback time of its last sample;
- `t_r`: the server receives the chunk;
- `t_m`: inference finishes;
- `t_al`: alignment and decision finish;
- `t_s`: the response is sent;
- `t_ui`: the interface is updated.

All are taken from monotonic clocks.

| Figure | Formula | Label |
|---|---|---|
| **End-to-end chunk latency** (acceptance) | `t_ui − t_c0` | compared with p95 ≤ 2.5 s |
| Receipt-based latency (SRS traceability) | `t_ui − t_r` | reported |
| **Backend latency** | `t_s − t_r` (inference + alignment + response) | backend only; never compared with the target |
| Backend latency from capture | `t_s − t_c0` | **partial**; never used to claim the target |
| Components | buffering `t_r − t_c0`, inference `t_m − t_r`, alignment `t_al − t_m`, interface `t_ui − t_al` | breakdown |
| Complete-clip latency (T1, offline) | whole clip available → result, with clip duration and real-time factor (RTF) | offline only |
| Clip-end user-perceived delay (T2) | end of a clip's audio → first correct confirmation of its end word | reported, **no threshold** (P7) |

Rule: **a Phase 1 measurement is not a Phase 2 result.** The A7/A12 scripted-provider timings measure the pipeline without a recognition model. They are never reported as model latency.

### 8.2 Procedure

1. Real-time (1×) playback of T2 streams through the deployment path: backend inference and alignment code **and** the interface. Validation streams are used for tuning; test streams once, for the final check.
2. Chunk size and hop as in deployment.
3. **Each hardware configuration is reported separately** and named in the report. The configurations are open until `D-032`.
4. At least 100 segments (SRS); in practice every chunk.
5. **Warm-up chunks** are excluded from the main figures and reported separately. The warm-up length is OPEN (§16 Q6).
6. **Backlog check:**
   - sustained RTF < 1;
   - no upward trend in latency over a long stream (a full Surah or a ≥ 10-minute concatenation), tested by regression slope;
   - queue length logged;
   - a growing backlog **fails** whatever the p95. The exact slope test is OPEN (§16 Q7).

### 8.3 Statistics

- **Percentiles:** p50, p95 and p99 by the **nearest-rank** method, plus the maximum (`D-040`, D-S6-7). Nearest-rank never interpolates below an observed value, so it isn't optimistic.
- **Per stream and per reciter**, then pooled over all chunks. The pooled p95 is the acceptance figure; the worst-reciter p95 is also shown.
- **Sample counts:** chunks and streams behind every percentile.
- **Confidence interval** for the pooled p95: stream-level bootstrap (§10).

## 9. Grouping and reporting

Every primary metric is reported:
- **per split.** Validation during development; test once per frozen configuration. Train metrics, if shown, are labelled as training-fit, never as evaluation;
- **per reciter**: each validation and test reciter separately, plus the **worst-reciter** value;
- **per Mushaf** (in the current split, Mushaf and reciter coincide for validation and test, one Mushaf each; train reciters 0, 2 and 26 have several);
- **per Surah**: each MVP Surah, and Al-Fatiha separately. Full-Quran (non-MVP) clips are reported in a separate table, never in the MVP headline (design §5.2);
- **per passage mode**: single-Surah (headline) and Juz 30 (secondary), separately;
- **per category** (design §5.7): identical-Ayah, repeated word, near-repeat, Ayah-boundary, restart, skip/substitution, follows-unvoiced-Basmala, short-clip and long-clip (duration cut-offs OPEN, §16 Q5), off-passage.

**Pooling** (`D-040`, D-S6-2). Two figures are given:
- **micro**, pooled over scoring points (over clips for the secondary T1 figures). This is the figure compared with the 85% target;
- **macro**, the mean of per-reciter values.

Macro and worst-reciter values are always shown next to micro.

**Small cells** (`D-040`, D-S6-8). Every cell shows its sample count (scoring points or clips, and reciters). A cell with fewer than 30 scored units is flagged "small sample" and gets no confidence interval.

## 10. Confidence intervals and sample counts

Proportions (accuracy, coverage, FCR, uncertain rate) and latency percentiles get **bootstrap 95% intervals** (percentile method), computed two ways (design §5.7):
1. **Units within reciter.** Resample scoring points (or clips) with replacement inside each reciter, reciters fixed. Scoring points from the same recording are correlated, so they are resampled by recording within reciter. This shows sampling noise for *these* speakers.
2. **Reciters (cluster bootstrap).** Resample reciters with replacement, then units within them. This shows generalisation across speakers.

Requirements:
- **Few reciters.** With 4 test reciters there are only 35 distinct reciter resamples (and 10 with 3 validation reciters). The cluster interval will be wide and coarse, and every report must say this next to it.
- **Seeds and resamples:** B = 10,000 resamples with a fixed, recorded seed (`D-040`, D-S6-8).
- **Sample counts always shown:** clips, reciters, Surahs, streams and chunks, as relevant.
- **Synthetic results:** no interval, because they are not samples of anything.
- **Target claims.** A target is claimed met **only if the point estimate meets it**, and the report shows both intervals. Whether the *lower* bound must also meet it is **OPEN** (§16 Q3).

## 11. Threshold selection on validation, and frozen test evaluation

### 11.1 What is tuned on validation only

Everything adjustable:
- model checkpoint and early stopping;
- unit set;
- decoder and aligner parameters (window limits, `S_max`, penalties, `θ_word`, `n_resync`, `T_off`, the confidence threshold τ and margin μ, the repeat margin, the pause threshold);
- calibration;
- chunk and hop sizes.

### 11.2 Selection rule (`D-040`, D-S6-4; limits open)

On validation, lexicographic:
1. **`D-027` safety:** premature and wrong-copy confirmations = 0 on validation identical-Ayah clips and T2 streams. Configurations that violate this are discarded.
2. **FCR** on non-ambiguous T1 clips ≤ ε, and T3 FCR ≤ ε₃. The values of ε and ε₃ are OPEN (§16 Q2).
3. Among the remaining configurations, **maximise chunk-level word-position accuracy**. Ties are broken by coverage, then by end-to-end latency p95.

The order is approved. **The limits ε and ε₃ stay open** until defined (§16 Q2), so the rule can't be applied yet. Ranking by the headline also needs manually annotated **validation** recordings. Whether tuning may use the secondary dataset-reference figures until then is OPEN (§16 Q13).

The chosen operating point, and the full validation risk-coverage curve, are recorded.

### 11.3 Freezing

A **frozen configuration** is identified by a SHA-256 over:
- the model checkpoint file hash;
- the S1 inventory ID;
- all tuned parameters (canonical JSON);
- the hashes of the evaluation code files (`ml/acoustic/*.py`, `ml/tracking/*.py`). The repository has no commits, so file hashes stand in for a commit ID;
- the S5 input digest;
- the manifest SHA-256 (`1578140a…`) and dataset revision (`8e3fe50e…`).

### 11.4 Test access

- A test run is allowed only on a frozen configuration and is logged with:
  - its configuration hash;
  - the date and hardware;
  - the data kind (`TEST`);
  - the licence status of the audio used.
- **One test run per frozen configuration.** No threshold, model or unit choice may be made after seeing test results.
- If a defect forces a change, the new configuration gets a new hash and a new single test run. Both runs are reported, never only the better one.
- **Licensing gate.** No test run, or validation run, happens until the audio's use is permitted and recorded (`D-025`, `D-029`). This protocol does not decide that.

## 12. Report template

Each evaluation report has these sections, in order:
1. **Header:**
   - data kind;
   - configuration hash;
   - split and reciters;
   - scope and passage mode;
   - hardware;
   - licence status of the audio;
   - the line "Muaalem expert test, 4 reciters: not product accuracy" where it applies.
2. **Primary headline (manual reference):**
   - chunk-level word-position accuracy with both intervals;
   - coverage and confirmed-only accuracy, side by side;
   - uncertain rate, reported separately;
   - FCR;
   - the full outcome breakdown (§3.2), with counts;
   - the scoring-point schedule and annotation set used.
   - Secondary dataset-reference figures (T1 clip-end, T2 boundaries) follow, labelled "dataset reference, not compared with the 85% target".
3. **Identical Ayahs (separate):** the §4.1 table per pair; violation counts.
4. **T2:** boundary accuracy, false moves, variants (§6.4–6.5), recovery.
5. **T3:** negative FCR and rejection rate.
6. **Latency:** the end-to-end acceptance figure (p50/p95/p99/max, nearest-rank), receipt-based and backend figures (labelled), the component breakdown, the backlog check, and clip-end delay with no verdict.
7. **Grouped tables:** per reciter (with worst), per Surah, per Mushaf, per category; sample counts in every cell.
8. **Diagnostic recognition table:** CER, LER and WER (§3.1), separate from all of the above.
9. **Statement against targets:**
   - "met", "not met" or "not evaluated" for the 85% target. It is "not evaluated" unless the headline was computed on a manually annotated test set;
   - the same for the `D-026` latency target;
   - the reason in each case.

## 13. Worked examples (SYNTHETIC: calculation only, not performance)

**Example A, scoring-point classes (hand-calculated).** For illustration only, this example assumes a near tolerance of 1 word. **That is not a decision** (§16 Q15). Ten made-up scoring points with a reference word:
- 8 non-ambiguous: 5 `CORRECT`, 1 `NEAR` (+1 word), 1 `ABSTAINED`, 1 `WRONG` (+3 words);
- 2 identical-Ayah: 1 `CORRECT_ABSTENTION`, 1 `PREMATURE_CONFIRMATION`.

The results:
- chunk-level word-position accuracy 5/8 = 62.5% (the `NEAR` and the `UNCERTAIN` are not correct);
- coverage 7/8 = 87.5%;
- confirmed-only accuracy 5/7 = 71.4%;
- within ±1: 6/8 = 75.0% (error analysis only);
- FCR on non-ambiguous points 2/7 = 28.6% (the `NEAR` is a confirmation at a wrong position; the `UNCERTAIN` is not a confirmation, so it is not in this rate);
- uncertain rate 1/8 = 12.5%, reported separately;
- identical-Ayah: correct-abstention rate 1/2; premature confirmations **1**, so the run **fails `D-027`** whatever its accuracy;
- overall FCR including identical-Ayah: (2 + 1)/(7 + 1) = 37.5%.

This shows why accuracy, coverage, FCR and identical-Ayah results are never merged.

**Example B, S4 decision metrics (computed with `position_tracking_quality`, `DataKind.SYNTHETIC`).**

| Input | Value |
|---|---|
| References | `[0, 1, 2, 3, 4, 5, 6, None, 8, 9]` |
| Decisions | `POS 0, POS 1, UNCERTAIN, POS 3, POS 5, OFF_PASSAGE, POS 5, UNCERTAIN, POS 2, PROCESSING_ERROR` |

| Output | Value |
|---|---|
| Decisions | 10 (scored 9, 1 unscored) |
| Confirmed | 6 |
| Accuracy | 3/9 = 0.333 |
| Precision (selective) | 3/6 = 0.500 |
| FCR | 3/6 = 0.500 |
| Uncertain rate | 1/9 = 0.111. The `UNCERTAIN` at the unscored reference is not counted |
| Off-passage rate | 1/9 = 0.111 |
| Coverage | 6/9 = 0.667 |
| Failure rate | 1/10 = 0.100 |
| Within ±1 | 5/9 = 0.556 |
| Signed errors | `(0, 0, 0, +1, −1, −6)` |
| Mean \|error\| | 1.333 |
| Max \|error\| | 6 |

S4's summary opens with "SYNTHETIC inputs: a logic check, not a measure of real model accuracy."

**Example C, diagnostic recognition (computed with S4).**
- Units "بسماللهالرحمن" against hypothesis "بسمالهالرحيم": 3 edits over 13 reference letters, **CER 23.1%**.
- Words "قل هو الله احد" against "قل هو اللة احد احد": 1 substitution + 1 insertion over 4 words, **WER 50.0%**; exact-word accuracy 3/4.

A transcript this poor could still yield a correct position, and a perfect one could still yield a wrong position (identical Ayahs). That is why §3.1 and §3.2 are separate.

## 14. Implementation gaps (for a later, separately approved task; not done in S6)

S6 is documentation only, and no S1–S5 code was changed. **No genuine defect was found in S1–S5.** These pieces are needed before a real evaluation and don't exist yet:

1. Scoring-point outcome classification (§2.1): the schedule, the lookup of the applicable tracker output at each point, and the manual-reference loader. This depends on Q1a, Q1b and Q8.
2. Identical-Ayah outcome classes (§4.1) and T2 resolution metrics.
3. T2 boundary scoring, false moves during silence, and variant classes, including substitute scoring once approved.
4. Repeated-word, near-repeat, Ayah-boundary and duration categories (§4.2, §9).
5. The LER helper (diacritics filtered from both sides).
6. Grouping (reciter, Surah, Mushaf, split, category), micro and macro, small-cell flags.
7. Bootstrap confidence intervals (clip-within-reciter and reciter cluster).
8. Latency recorder and statistics (nearest-rank percentiles, backlog slope test, RTF).
9. Frozen-configuration hash and test-run log.
10. Calibration (ECE, reliability), risk-coverage curve and AUROC.

## 15. Decisions (approved 2026-12-25, recorded as `D-040`)

| ID | Decision | Status |
|---|---|---|
| D-S6-1 | Adopt this protocol as the binding evaluation protocol for E0–E4 | approved |
| D-S6-2 | The pooled (**micro**) figure is compared with the 85% target; macro and worst-reciter always shown. Under the Q1 answer, pooling is over scoring points | approved |
| D-S6-3 | Coverage = **confirmed / scored**, stricter than the design doc's "not `UNCERTAIN`" wording | approved |
| D-S6-4 | Validation tuning order: `D-027` safety = 0 violations → FCR ≤ ε (and T3 ≤ ε₃) → max chunk-level word-position accuracy → coverage → latency | **order approved; ε and ε₃ open** |
| D-S6-5 | Substitute clips: `HOLD` and `FOLLOW` acceptable (reported separately); `FALSE_PROGRESS` a severe error counted in FCR | approved |
| D-S6-6 | Identical-Ayah points and clips excluded from the headline; separate table; violations must be 0; included in overall FCR | approved |
| D-S6-7 | Latency percentiles by the nearest-rank method | approved |
| D-S6-8 | B = 10,000 bootstrap resamples, fixed recorded seed, percentile intervals; cells under 30 scored units flagged, with no interval | approved |
| D-S6-9 | Confirming an unvoiced (unscored) position in Muaalem-derived streams is a false confirmation, reported separately | approved |
| Q1 | **Headline = chunk-level word-position accuracy**: the single predicted word position against a manually verified reference word at predefined scoring timestamps; exact match only; `UNCERTAIN` not correct and reported separately; confirmed-only accuracy with coverage; no range metrics, IoU out of the headline | answered by the user |

## 16. Unresolved questions (no proposed answer)

| # | Question | Why it is open |
|---|---|---|
| Q1a | **The scoring-timestamp schedule**: e.g. the end of every chunk, a fixed interval, or word-anchored times (such as each word's midpoint) | `D-040` requires a predefined schedule but does not fix it; it changes how many points each word gets |
| Q1b | Whether the prediction at a scoring point is the tracker's output **for audio up to that time** (latency-free), or the output **displayed at that wall-clock time** (latency included) | It decides whether the headline mixes accuracy with delay; `D-026` latency is measured separately either way |
| Q2 | Values of ε (FCR limit) and ε₃ (T3 FCR limit) | Left open by `D-040` until defined; until then the tuning rule (§11.2) can't be applied |
| Q3 | Must the interval's lower bound meet the 85% target, or only the point estimate? | The SRS states a point target |
| Q4 | Inserted silence length between T2 clips, and whether several lengths are tested | Whether `source_time_s` can reconstruct true gaps is unconfirmed (design §5.3), and two clips have unreliable timestamps (S5 §4) |
| Q5 | Short-clip and long-clip duration cut-offs | Needs the validation duration distribution, which may be inspected from metadata |
| Q6 | Warm-up length excluded from latency figures | Depends on the runtime |
| Q7 | Exact backlog test (slope and its significance, stream length) | `D-026` requires "no upward trend" without a test |
| Q8 | Size, method and annotators of the **manual word-reference annotation** (test, and validation if Q13 requires it). This is a prerequisite for any headline result | Under `D-040` the headline needs a manually verified reference word at each scoring point; manifest ranges are dataset-derived, not manual |
| Q9 | SRS requirement ID for the 85% target: NFR-02 or NFR-07 | Inconsistent in the SRS; not resolved here |
| Q10 | Clip-end delay threshold | `D-026` leaves it unset (design §7.2) |
| Q11 | Hardware configurations to report | Waits for `D-032` |
| Q12 | Permission to use validation and test audio at all | Licensing gate (`D-025`, `D-029`); Muaalem and AQQD not approved |
| Q13 | Until validation recordings are manually annotated, may tuning rank configurations by the secondary dataset-reference figures (T1 clip-end, T2 boundaries)? | The approved tuning order ranks by the headline, which needs manual validation references |
| Q15 | **Near tolerance k**: the word distance that qualifies a confirmed, non-exact position as `NEAR` rather than `WRONG` | Must be defined by the user before the metric is implemented; no default is assumed (user, 2026-12-25) |
| Q14 | SRS wording: the requirement says "segments aligned to the correct reference text segment"; `D-040` evaluates it as chunk-level word-position accuracy. Whether the SRS text is updated to match is not decided here | Changing the SRS text needs its own approval. It must be settled before the final evaluation requirement is presented as fully aligned with the SRS |

**Resolution note (2026-12-26, `D-045`).** The following rows are answered; the questions stay listed for the record.

| # | Approved value |
|---|---|
| Q1a | Fixed 0.5-s audio-time grid from each clip's start; points inside a `PAUSE` reference interval are unscored for position. Also settles annotation decision A-7 |
| Q1b | Latency-free: the decision from the latest chunk whose end is ≤ *t*; no decision yet → `NO_SPEECH` |
| Q2 | ε = 5% on non-ambiguous T1 scoring points; ε₃ = 2% on T3 off-passage negatives. If no configuration meets ε, report "no configuration meets ε"; the limit is not relaxed |
| Q15 | k = 1 word, in passage positions (`passage_word_index`) |

The other rows are unchanged by this note. These values are passed explicitly to the scoring code; nothing is defaulted.
