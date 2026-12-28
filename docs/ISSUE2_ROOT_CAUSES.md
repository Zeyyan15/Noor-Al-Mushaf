# Issue 2: why correct words are flagged and missed Ayahs are not reported

Investigation of 2026-12-28 (after `D-060`). No frozen module was changed. All audio is
validation-reciter recitation (D-043 research use; the 120 headline clips held out; test
reciters never opened), so every recitation is expert and **correct**: any flag on it is a
false flag.

## Evidence

**A. Word-level study** (`ml/analysis/forced_alignment` + `mistakes.greedy_reading`):
real model C1, 316 Ayah clips, 1,850 s, 1,195 words, Surahs 87, 91, 92, 93, 95, 97, 100,
103, 108, 112, 113, 114; 3 validation reciters. Each word's segment, read greedily, was
compared with its S1 letter target.

- The model's reading differs from the target letters in **495 / 1,195 words (41%)**.
- By spelling feature (rate of mismatch in correct recitation):

| Feature | Mismatch |
|---|---|
| small waw / ya `ۥ ۦ` | 40 / 40 = **100%** |
| dagger alif `ٰ` (not after `ى`) | 61 / 70 = 87% |
| silent-letter mark `۟` | 14 / 18 = 78% |
| tanween | 56 / 91 = 62% |
| `ىٰ` (pronounced ā) | 82 / 170 = 48% |
| wasla `ٱ` | 126 / 267 = 47% |
| none of these | 111 / 380 = 29% |

- Most frequent letter differences (expected → heard): extra `ا` 117; missing `ا` 56;
  `ي`→`ا` 43; missing `ن` 28; extra `و` 24; missing `ۥ` 21; extra `ي` 21; `ح`→`ع` 18;
  `خ`→`غ` 14; `ش`→`ج` 13; `س`→`ز` 13; `خ`→`ق` 11.
- 19% of mismatched words are fully explained by spelling-vs-sound rules; 81% include an
  acoustic confusion of the model.

**B. Live-pipeline replay** (real provider + posterior aligner + frozen tracker, in process):
Surahs 112, 93, 97, 103, as recited and with one Ayah cut out.

- Explicit skips reported: **0** in every run, including the cut ones.
- In correct recitation, most passed words are *unaccounted* (neither matched nor skipped by
  the confirming path): 112/4.0 10 of 14, 93/4.0 24 of 44, 97/12.0 24 of 32.
- Cut Ayahs look the same (93/4.0 with Ayah 5 cut: 28 of 43 unaccounted).
- "Unclear match" flags on correct recitation: 7 over 142 passed words (about 5%).

## Root causes

**RC1. Impossible target letters (defect).** S1 targets contain `ۥ ۦ ۧ ۨ`; the model has no
output for them, and the mapping floors them at log-prob −27.6 (`absent_units`, policy
`FLOOR`). Every word containing one has a letter that can never match. The model actually
hears them as `و` / `ي`. *Frozen: `ctc_vocab.py`, `letter_units.py`.*

**RC2. Targets follow spelling, the model hears pronunciation.** `ىٰ` targets `ي` but is
said ā (heard `ا`); the dagger alif is dropped from targets but said as ā (heard `ا`); the
wasla alif is in targets but silent in connected speech; tanween is said as `ن`.
*Frozen: `letter_units.py`, `ctc_targets.py`, `posterior_aligner.py`.*

**RC3. Acoustic confusions of the model.** `ح/ع`, `خ/غ/ق`, `ش/ج`, `س/ز`, `ص/ف`, dropped
`ر`/`ل`: the checkpoint was trained on Modern Standard Arabic speech, not Quranic
recitation. Only fine-tuning (E1) addresses this. *Needs a training approval.*

**RC4. Omissions are structurally invisible.** The tracker reports `SKIP_DETECTED` only for
words the path skips *inside* its window (`max_skip_words = 3`). Longer jumps start a fresh
path (an "entry"), and the words before an entry are not evidence. Because confirmations are
sparse, most correctly recited words are passed the same way, so a missing Ayah cannot be
told apart from normal tracking. *Frozen: `posterior_aligner.py`, `word_tracker.py`.*

## Proposed changes (none applied; each needs approval)

| ID | Change | Where | Expected effect | Safety check before adoption |
|---|---|---|---|---|
| P1 | Map `ۥ`→`و`, `ۦ`/`ۧ`→`ي`, `ۨ`→`ن` (shared model sources instead of a floor) | `ctc_vocab.py` (frozen) | removes the 100% failure on these words | re-run the E0 validation diagnostics: `D-027` violations 0, FCR ≤ 5%, wrong-passage ≤ 2% |
| P2 | Pronunciation variants per word: `ىٰ`/dagger alif may be `ا`; word-initial wasla alif optional after a preceding word; tanween may add `ن`. The aligner takes the best variant | `letter_units.py` / `ctc_targets.py` / `posterior_aligner.py` (frozen) | targets the 19% spelling-explained mismatches and raises word credit | same as P1, plus the same validation clips before and after |
| P3 | Omission check (new module, off by default): when a confirmation jumps over at least one whole Ayah with no evidence, force-align the buffered posteriors with and without those words; report "possibly missed" only if "without" wins by a fixed margin | new, outside frozen code (reads tracker output only) | detects whole-Ayah omissions without guessing from gaps | measure on the as-recited vs cut sets (as above) before enabling; false-flag limit to be agreed |
| P4 | Fine-tune C1 on Muaalem training reciters (E1) | training (needs approval) | addresses RC3, the largest share (81%) | the approved S6 protocol |

Uncertain recognition stays separate from confirmed mistakes throughout: a flag is shown only
from a confirmed tracker decision and remains "Possible, not confirmed".
