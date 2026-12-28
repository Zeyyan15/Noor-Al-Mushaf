# Approval gates: what can proceed and what needs a decision (2026-12-28)

This is a single list compiled from `docs/DECISIONS.md`, `docs/PHASE2_MASTER_EXECUTION_PLAN.md` §5 and `docs/E0_EXECUTION_AND_ROADMAP.md`. It records no new approvals: an earlier implementation is never treated as approval.

## Can proceed without a new decision

| Work | Covered by |
|---|---|
| Offline research on validation audio: E0 diagnostics, tuning under `D-050` rules, the Tajweed study, latency benchmarks | `D-043` (academic research), `D-044` (research inference), `D-050`, `D-053`, `D-054` |
| Code behind disabled gates, with tests: the `ctc-baseline` provider, windowed inference and its `min_step_s`, L1/L2 settings (off by default), the Tajweed analyser | `D-052`, `D-054` |
| Frontend wording and layout that adds no claims | ordinary work |
| Documentation, synthetic tests, refactoring outside frozen modules | ordinary work |

## Needs your explicit decision

| Gate | What it unlocks | Exact requirement | Status |
|---|---|---|---|
| **G10** | The real model in the live app | Wire posterior-output providers into the live session service and choose `PosteriorAligner` for them (`PHASE2_MASTER_EXECUTION_PLAN.md` §5). The E0 report should come first. On this laptop it also needs a speed decision (see the latency results in `RECITATION_ANALYSIS_DESIGN.md` §8.3) | **Approved 2026-12-28 (`D-055`).** `ctc-baseline` loads C1 locally and uses `PosteriorAligner`; L1/L2/L3 off; Tajweed not included |
| **D-007** | Showing Tajweed results as findings | "No Tajweed/pronunciation claims without qualified validation … Feature remains gated." Validation plan in `TAJWEED_ASSESSMENT.md` §6 (qualified reviewers, consented learner audio). The switch is `TAJWEED_ASSESSMENT_APPROVAL="D-007:<id>"` | **Not approved.** No reviewers or learner data exist |
| **A-4** | The manual headline (the only valid basis for 85%) and any change to defaults | ANN-1, ANN-2 and ADJ arranged (`D-051`) | **Waiting for people** |
| **L1 / L2 defaults** | Turning L1 or L2 on by default | `D-054`: only if a configuration meets every `D-045` limit, re-selected on the headline | Implemented and off; awaiting A-4 |
| **Q1** | Validation reciters as offline Qari-comparison references | `RECITATION_ANALYSIS_DESIGN.md` §2.4 item 4 | **Not approved.** Registry empty, no Qari selector |
| **G5** | Deleting the stale 73.4 MB partial download | S7 deletion procedure | Open (optional) |
| **G11** | Experiment tracker (MLflow, local) | `D-009` | Open |
| **G12** | GPU or cloud spending (`D-032`) | Any cost | Open: relevant to real-time speed |
| **G13** | Fine-tuning data (E1) | `D-025`: no training on Muaalem without separate approval | Open |
| **G14, G16, G17** | Encoder, phonetiser and Whisper licences (E1–E3) | Licence evidence | Open |
| **G15** | Storage for training audio | About 97 GB needed | Open |
| **G18** | E4 streaming evaluation | After E1 meets its targets | Open |
| **G19, G20** | Test-set annotation; SRS wording (Q9, Q14) | Before any final claim | Open |
| **G21, G22** | Reference-Qari audio; expert Tajweed data and feedback features | Track Q and T proposals | Open |

## Frozen modules (changes only with approval)

- Quran foundation: `quran_parser.py`, `quran_words.py`, `quran_passages.py`, `arabic_text.py`, the Tanzil file (checksum `aa0bf9278a17…`).
- Data: `mualem_adapter.py`, `mualem_split.py`, and the manifest and split files.
- S1–S6: `letter_units.py`, `ctc_targets.py`, `posterior_aligner.py`, `metrics.py`, `eval_inputs.py`, `ctc_vocab.py`.
- A4: `text_aligner.py`, `identical_ayahs.py`, `text_matching.py`, `word_tracker.py`.

The only approved changes so far are the `D-054` opt-in settings in `posterior_aligner.py` and `word_tracker.py`, which are off by default.
