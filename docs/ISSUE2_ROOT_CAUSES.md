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

## Proposed changes (P1-P3 approved and applied 2026-12-29, D-062; P4 separate)

| ID | Change | Where | Expected effect | Safety check before adoption |
|---|---|---|---|---|
| P1 | Map `ۥ`→`و`, `ۦ`/`ۧ`→`ي`, `ۨ`→`ن` (shared model sources instead of a floor) | `ctc_vocab.py` (frozen) | removes the 100% failure on these words | re-run the E0 validation diagnostics: `D-027` violations 0, FCR ≤ 5%, wrong-passage ≤ 2% |
| P2 | Pronunciation variants per word: `ىٰ`/dagger alif may be `ا`; word-initial wasla alif optional after a preceding word; tanween may add `ن`. The aligner takes the best variant | `letter_units.py` / `ctc_targets.py` / `posterior_aligner.py` (frozen) | targets the 19% spelling-explained mismatches and raises word credit | same as P1, plus the same validation clips before and after |
| P3 | Omission check (new module, off by default): when a confirmation jumps over at least one whole Ayah with no evidence, force-align the buffered posteriors with and without those words; report "possibly missed" only if "without" wins by a fixed margin | new, outside frozen code (reads tracker output only) | detects whole-Ayah omissions without guessing from gaps | measure on the as-recited vs cut sets (as above) before enabling; false-flag limit to be agreed |
| P4 | Fine-tune C1 on Muaalem training reciters (E1) | training (needs approval) | addresses RC3, the largest share (81%) | the approved S6 protocol |

Uncertain recognition stays separate from confirmed mistakes throughout: a flag is shown only
from a confirmed tracker decision and remains "Possible, not confirmed".

## Results after P1-P3 (D-062, 2026-12-29)

Measured on validation reciters 4, 12 and 27 only (headline clips held out, test reciters never
opened). Dataset-reference diagnostics (D-050), not the 85% headline. Same sets, seed and
default tracker/aligner settings as the E0 tuning run.

| Set | Settings | Exact | Coverage | Confirmed-only | FCR | Wrong-passage FCR | D-027 | Align p95 |
|---|---|---|---|---|---|---|---|---|
| A | previous | 43.0% | 63.7% | 67.5% | 32.5% | 0.7% | 0 | 43 ms |
| A | P1 | 43.3% | 62.7% | 69.1% | 30.9% | 0.7% | 0 | 43 ms |
| A | P1+P2 | 56.7% | 69.7% | 81.3% | 18.7% | 1.7% | 0 | 48 ms |
| B | previous | 46.3% | 60.7% | 76.4% | 23.6% | 1.3% | 0 | 44 ms |
| B | P1 | 47.0% | 60.7% | 77.5% | 22.5% | 1.3% | 0 | 46 ms |
| B | P1+P2 | 61.0% | 71.3% | 85.5% | 14.5% | 1.7% | 0 | 47 ms |

- P1 alone changes little; P1+P2 together is the large gain. The full D-027 synthetic suite
  (84 tests, six pairs) passes with variants on and off.
- "Unclear" flags on the 300 correctly recited set A clips: 36 words (previous) and 37 (P1+P2).
  Those flags come mostly from the model's acoustic confusions (RC3), which only P4 can address.
- Wrong-passage FCR rose to 1.7%: within the 2% limit, but close to it.

P3 omission check, calibrated on 60 complete Juz 30 recitations (as recited) and 255 runs with
one interior Ayah cut, replayed through aligner, tracker and check (P1+P2 on):

- correct recitation: no report at any threshold ≥ 0; highest margin −1.87 nats/letter;
- with one margin per Ayah, the twin of a cut Ayah (94:5/94:6, 102:3/102:4, 102:6/102:7) was
  sometimes the better fit, so the check reports only the best Ayah of a jump and withholds
  Ayahs with a near-identical neighbour (letter similarity ≥ 0.8);
- with margin ≥ 4.0: 196/255 cut Ayahs named, 0 named wrongly, 10 withheld as ambiguous; the
  other 49 were never jumped over by a confirmation, so no check could run.

Real-time streaming check through the live API (backend with all three on): as recited, 0 of 9
streams gave a missed-Ayah report; with one Ayah cut, 3 of 9 reported it (93:5, 97:3 twice) and
none named a wrong Ayah. The six misses had too few confirmations after the gap (short Surahs
112 and 103), so the check never ran: omission detection depends on the tracker confirming a
word after the missed Ayah.

Not yet done: a physical-microphone test by the project owner.
