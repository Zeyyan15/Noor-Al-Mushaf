# Tajweed assessment MVP

Status (2026-12-28): **research prototype, not validated, not shown in the live app.** Every result carries `validated: false`. Proposal `D-052` is open. Under `D-007`, nothing here may be presented as a Tajweed finding until qualified reviewers validate it (§6).

## 1. What the MVP is

The MVP is a small, honest audio check of *length* rules. It is not a general Tajweed judge.

For each rule site in the selected passage, it answers one question: was the sound held about as long as the rule requires, measured against this reciter's own tempo? Each answer is one of four outcomes:

| Outcome | Meaning |
|---|---|
| `POSSIBLE_ISSUE` | The measured length is clearly shorter than required (below the halfway point between natural length and the required length). |
| `NO_ISSUE_DETECTED` | No problem was found **within the supported check**. This is not a statement that the recitation is correct. |
| `UNCERTAIN` | Not enough audio evidence: the tempo is not calibrated yet, a pause falls inside the measured span, or the alignment is unusable. |
| `NOT_ASSESSED` | The rule is detected in the text but the MVP has no validated way to judge it. |

Code:
- `ml/analysis/tajweed.py`: rule sites, measurement, decision.
- `ml/analysis/tajweed_live.py`: non-blocking live analyser.
- `ml/analysis/tajweed_study.py`: offline study.
- Backend hook in `backend/app/services/recitation_sessions.py` and API-19.
- Frontend: `frontend/src/recitation/TajweedPanel.tsx`.

## 2. Resources investigated

| Resource | What it offers | Used? |
|---|---|---|
| Canonical Tanzil Uthmani text | Maddah (U+0653), shadda, sukun (U+0652 / U+06E1) and hamza marks fix where each rule applies | **Yes**: rule sites come only from these marks |
| E0 Arabic CTC model (`D-044`, research inference only) | Letter posteriors at 20 ms per frame | **Yes**: forced alignment gives letter onsets |
| Muaalem `moshaf_metadata` (`D-043`) | Each Mushaf's madd settings (muttasil, munfasil lengths) | **Yes**, as the known expectation in the study |
| Muaalem `phonemes` and `sifat` columns | Phoneme strings and articulation attributes per clip | **No**. They describe the expert recitation itself, not mistakes. They could later support a phoneme-level model (E2); they need no new download |
| Papers P1–P3 (`docs/DATASETS.md`) | Methods for pronunciation-error detection | Reference only; their data is not obtained |
| Learner recordings with labelled Tajweed mistakes | Needed to measure detection accuracy | **None exist in the project** |

No model or dataset was downloaded for this work, and nothing was trained (`D-025`).

## 3. Rules

| Rule | Where it applies (from the text) | Required length | MVP status |
|---|---|---|---|
| Natural madd | Madd letter without maddah | 2 counts | Calibration only (sets the tempo) |
| Madd muttasil | Maddah, then a hamza in the same word | Mushaf setting (4 counts for the validation Mushafs) | **Assessed** |
| Madd lazim | Maddah, then a letter with shadda or sukun | 6 counts | **Assessed** |
| Madd munfasil | Maddah at the end of a word, next word in the same Ayah starts with a hamza | Depends on the recitation style | Assessed **only if a style is set**; otherwise `NOT_ASSESSED` |
| Ghunnah | ن or م with shadda | 2 counts | Measured (length only); **off in the MVP settings** (5.7% false alarms, §5.5) |
| Qalqalah | ق ط ب ج د with sukun | An audible rebound | Rebound energy **measured, but `NOT_ASSESSED`** (no validated threshold) |
| Noon sakinah and tanween rules, Makharij, Sifaat, nasality quality | | | `NOT_ASSESSED` |

Sites in Juz 30: 654 natural madd, 56 muttasil, 4 lazim, 58 munfasil, 145 ghunnah, 121 qalqalah. Al-Fatiha has 11 natural madd sites and one lazim (`1:7:9`).

Cross-word rules are applied only within one Ayah.

## 4. How a rule is measured

1. **Alignment.** The model's letter posteriors are force-aligned (CTC Viterbi) to the passage's letter units. This gives an onset frame for each letter.
2. **Length.** The span of the rule letter runs from its onset to the next letter's onset.
3. **Pause check.** If the frame energy stays below (peak − 35 dB) for more than 8 frames inside the span, it is a pause, not a held sound. The measurement is then unusable, so the outcome is `UNCERTAIN`.
4. **Tempo.** The reciter's natural madds, at 2 counts each, give the length of one count. Their median is used after at least 3 natural madds. Until then every result is `UNCERTAIN`, and waiting results are re-assessed once the tempo is known.
5. **Decision.** counts = span ÷ (natural median ÷ 2). A madd site gives `POSSIBLE_ISSUE` if counts < (2 + required) ÷ 2. Ghunnah gives it if counts < required ÷ 2.

All thresholds were fixed in advance, before the study was run (§5). None was tuned on its results.

**Limitations:**
- CTC letter onsets are approximate. CTC peaks are not timed boundaries.
- Tempo changes within a recitation shift the count unit.
- The check covers length only, never articulation quality.
- An alignment error moves the span.

## 5. Offline study on expert audio

`python -m ml.analysis.tajweed_study`:
- Data: validation reciters 4, 12 and 27 (Mushafs 4.0, 12.0, 27.0). The 120 headline annotation clips are held out; the test reciters are never opened.
- Run under `D-043` (academic research) and `D-044` (research inference).
- Output in `reports/tajweed/` (not committed).

These are expert recitations. Here a `POSSIBLE_ISSUE` is most likely a **false alarm**, so the study estimates the false-alarm behaviour and the measurement spread. **It does not measure how well real learner mistakes are detected.**

### 5.1 Run

- Report `reports/tajweed/tajweed-study-20261227T204643Z.json`.
- 1,630 clips: 1,328 had rule sites and were analysed; 302 had none.
- Runtime 4,155 s on the project laptop (CPU).

**Correction:** that report's `natural_madd_leave_one_out_counts` values are doubled by a summary bug, since fixed in `tajweed_study.py`. The true values are half those printed. No outcome or other measured count was affected. The figures below are corrected.

### 5.2 Measured length in counts (median, interquartile range)

| Rule | Mushaf 4.0 | Mushaf 12.0 | Mushaf 27.0 | Mushaf setting |
|---|---|---|---|---|
| Natural madd, leave-one-out (calibration check) | 2.1 (1.9–2.4), n 584 | 1.9 (1.6–2.7), n 583 | 2.0 (1.7–3.2), n 576 | 2 |
| Madd munfasil | 2.2 (2.0–2.4), n 48 | **11.6** (10.6–12.5), n 48 | 2.3 (2.2–2.6), n 49 | 2 / **4** / 2 |
| Madd muttasil | 9.5 (8.3–10.4), n 49 | 12.3 (11.2–13.3), n 49 | 14.7 (12.4–16.0), n 50 | 4 |
| Madd lazim | 19.0, n 4 | 20.6, n 4 | 27.0, n 4 | 6 |
| Ghunnah | 1.6 (1.1–1.9), n 137 | 1.5 (1.1–1.7), n 134 | 1.8 (1.3–2.2), n 134 | 2 |
| Qalqalah rebound (dB, measured only) | 15.6 (11.5–18.1) | 11.0 (8.7–12.6) | 10.2 (7.7–13.4) | (none) |

### 5.3 Outcomes on expert audio

Since the audio is expert recitation, every `POSSIBLE_ISSUE` here is treated as a false alarm. Rates exclude `UNCERTAIN` results. Intervals are Wilson 95%.

| Rule | False alarms | `UNCERTAIN` |
|---|---|---|
| Madd muttasil (4 counts) | 6 / 148 = 4.1% (1.9–8.6%) | 3 |
| Ghunnah (2 counts) | 23 / 404 = 5.7% (3.8–8.4%) | 2 |
| Madd lazim (6 counts) | 0 / 12 (0–24.3%) | 0 |
| Madd munfasil, each Mushaf's own style | 2 / 145 = 1.4% (0.4–4.9%) | 0 |

**Known-difference check (munfasil):** the munfasil length separates Mushaf 12.0 (4 counts) from Mushafs 4.0 and 27.0 (2 counts) with AUC 0.98. When all three are judged against a 4-count style:
- 96 of 97 two-count munfasils are flagged (99.0%, 94.4–99.8%);
- 1 of 48 four-count munfasils is flagged (2.1%, 0.4–10.9%).

This is the only evidence that the check can detect a real shortening. It comes from different correct styles, not from learner mistakes.

### 5.4 Interpretation

1. **The calibration holds.** Each natural madd, measured against the same reciter's earlier natural madds, comes out at about 2 counts.
2. **Short against long works.** A 2-count madd measures about 2.2, and the 4-count style is clearly separated from the 2-count style.
3. **Long lengths are not on a linear scale.** Madds that should be 4 or 6 counts measure 9 to 27 counts. They are held for a long time, but the measured number is not a true count. The likely causes:
   - the CTC model emits mostly blanks during a long held vowel;
   - the onset of the next letter (often a hamza) is placed late;
   - expert reciters lengthen these madds more than the minimum.

   **Consequence:** the halfway threshold catches a madd cut down to about natural length, but not a moderate shortening, such as 3 counts where 4 are required. The MVP must be described as detecting *"not lengthened"*, not as measuring the exact count.
4. **Ghunnah reads slightly short** (median 1.5–1.8 against 2). This gives a 5.7% false-alarm rate on expert audio, which is too high to show learners without a better boundary measure.
5. **Lazim has only 12 sites.** Its rate is not meaningful.
6. **Qalqalah rebounds are present** (10–16 dB), but there is no labelled weak-qalqalah data to set a threshold, so it stays `NOT_ASSESSED`.
7. **Nothing here measures learner-mistake detection.** That needs §6.

### 5.5 Rule-by-rule verdict for the MVP

| Rule | Measurement meaningful? | Assessable from this audio? | Main limitation | In the MVP? |
|---|---|---|---|---|
| Madd muttasil | Partly. It cleanly separates "lengthened" from "natural length", but not true counts | Yes, after 3 natural madds calibrate the tempo | Cannot tell 3 counts from 4; 4.1% false alarms on expert audio | **Yes**, as a "not lengthened" check |
| Madd lazim | Same as muttasil | Yes, but rare (4 sites in Juz 30) | Only 12 study sites, so the false-alarm rate is unknown (0/12) | **Yes**, same wording, but its evidence is the weakest |
| Madd munfasil | Yes, for 2 against 4 counts (AUC 0.98) | Only if the learner chooses a style (2 or 4 counts) | Both styles are correct Hafs recitation; a style must never be assumed | **Only with a chosen style**, otherwise `NOT_ASSESSED` |
| Ghunnah | Weak. It reads short (median 1.5–1.8 against 2) | Length only, not nasality | 5.7% false alarms on expert audio | **No** (`NOT_ASSESSED` in the MVP settings) |
| Qalqalah | A bounce is measurable (10–16 dB) | No decision rule | No labelled weak-qalqalah data to set a threshold | **No** (`NOT_ASSESSED`) |
| Noon sakinah and tanween, Makharij, Sifaat | Not measured | No | Needs phoneme-level models and expert labels | **No** |

**Confidence.** The MVP reports no confidence number. A per-result number would imply a calibration that does not exist. Confidence is expressed through:
- the outcome itself: `UNCERTAIN` whenever the tempo is not calibrated, a pause falls inside the span, or the alignment fails;
- the evidence text.

The decision margin is visible as the measured count against the halfway threshold for possible issues. After the §6 validation, a calibrated confidence can be fitted from the reviewers' labels.

**Wording (changed 2026-12-28).** "No issue" results no longer show a count, because long holds are not measured as true counts. The text says the vowel "was held longer than your natural madd" and that only lengthening is checked. Possible-issue results keep the count, since those values are near natural length, where the scale holds.

**MVP settings.** `ml/analysis/tajweed_live.py`, `mvp_live_settings()`:
- muttasil 4 counts and lazim 6 counts;
- munfasil only when given a style;
- ghunnah off;
- calibration after 3 natural madds;
- all values fixed before the study.

Live activation needs **both**:
1. `TAJWEED_ASSESSMENT_APPROVAL="D-007:<decision id>"`. Any other value stops startup, and without it Tajweed is off.
2. A posterior-emitting provider, which needs G10.

The scripted TEST MODE provider never produces Tajweed results.

## 6. Validation needed before any result is shown

1. **Reviewers:** at least two qualified Quran teachers, recorded by role only, as for A-4.
2. **Data:** learner recitations with consent under S7 / `D-042`, covering each assessed rule, both correct and too-short.
3. **Labels:** the reviewers label each rule site independently, as correct, too short, or cannot judge. Agreement is measured and disagreements are adjudicated.
4. **Metrics:** per rule:
   - false-alarm rate on correct sites;
   - detection rate on too-short sites;
   - the share of `UNCERTAIN` results;
   - each with sample counts and confidence intervals.
5. **Acceptance:** thresholds agreed with the reviewers *before* the run. Thresholds must not be changed after seeing the results.
6. **Activation:** only after (5) is met, `D-007` is approved for that rule, and G10 is approved (the live analyser needs the real provider's posteriors).

## 7. Live behaviour

- `LiveTajweedAnalyzer` receives each chunk's audio and posteriors after tracking. It never changes tracking results; this is tested.
- It runs at most one job at a time on its own worker thread, and skips work when busy.
- It keeps bounded buffers and drops the audio when the session ends.
- API-19 returns the results.
- In the current live app, `build_recitation_service` passes Tajweed settings only with a `D-007:` approval (none is recorded), and even then only a posterior-emitting provider (G10) creates an analyser, and the scripted TEST MODE provider emits no posteriors. API-19 therefore always reports the assessment as unavailable, and the panel says so.
