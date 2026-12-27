# E0 Annotation Workflow (prepared, not started)

Written 2026-12-26. **Status: method approved (`D-046`); clips selected; annotation not started.** No audio has been exported, and no annotation has been done.

> **Update 2026-12-26: A-1, A-2 (Praat), A-3, A-5 and A-6 approved (`D-046`). R-1 and S-1 approved (`D-047`).**
> - Workflow steps 2–4 are done, from metadata only:
>   - 1,771 validation T1 records (reciters 4 / 12 / 27: 591 / 581 / 599);
>   - **120 clips selected**: 40 per reciter, every quota filled, no shortfalls, 36 in the overlap subset. Each reciter's 12 identical-Ayah clips are the 12 Ayahs of the six `D-027` pairs. Skipped: 21 Al-Fatiha clips (outside Juz 30) and 11 with unreliable timestamps;
>   - **clip sheets written**: 439 words, 11.9 minutes of audio.
> - Files, gitignored and never rewritten:
>   - `data/annotations/muaalem/8e3fe50e/selection-v1.json`: selection digest `44a38c2e81bc99f3d1692f806c8eb0ad110bb1f96cbb9aead76c26e7da7d3d93`, file SHA-256 `1011026b20d1912061d789c2e401a6fbf8583b58d9bba2b38a00fa8b06cacd72`;
>   - `clip-sheets-v1.jsonl`: SHA-256 `2c3e6f2a646c7bf7c527b1229b60516114fe8ed46f3602a4c207b15f3dab2485`.
> - The selection rests on manifest SHA-256 `1578140a…` and seed 20261226.
> - Remaining: G4 (validation audio), then the WAV export (A-3), Praat installation (A-2) and annotation, all of which wait for A-4. The protocol itself is `docs/E0_MANUAL_ANNOTATION_PROTOCOL.md`; this document is the operator's runbook for it. Code: `ml/acoustic/annotation.py` (checks, selection) and `ml/acoustic/annotation_workflow.py` (sheets, converters, commands).

Authoritative decisions used here: `D-042` (storage, temp files, deletion), `D-043` (Muaalem research use), `D-045` (scoring values; settles A-7), `D-046` (A-1, A-2 Praat, A-3, A-5, A-6), `D-047` (R-1, S-1), `D-048` (G4 done), A-8 (`MERGED` format). Still open: A-4 (people).

## 1. A-1 to A-6 reviewed against D-042, D-044 and D-045

| ID | Question | Effect of D-042 / D-044 / D-045 | Needs annotators? | Recommendation |
|---|---|---|---|---|
| A-1 | Approve the protocol: 120 validation clips (40 per reciter), strata, reference definition, boundary rules, and the rule values below | `D-045` fixes the scoring grid, so the expected point count (about 1,000–1,400) and the agreement measure are now fully defined. `D-044` is not involved (annotation never sees model output, protocol §5.4). Consistent with all three | No | Approve, with the §1.1 values |
| A-2 | Choose Praat or Audacity, and approve installing it | Installing is outside these decisions and still needs your approval. Both exports are now converted by the same command, so the choice changes no code | No (but ask the annotators which they know) | Praat |
| A-3 | Temporary WAV copies of the selected clips only (about 23 MB) | `D-042` supplies the rules: a per-run folder under `data/interim/` (gitignored), deletion on every exit path (D-S7-7), and a deletion-log entry (D-S7-5). A-3 is the approval that the export step itself may run | No | Approve |
| A-4 | Who acts as `ANN-1`, `ANN-2` and `ADJ` | None. Names never enter the repository; the tools refuse anything but a role pseudonym | **Yes** | Arrange two qualified annotators and one adjudicator |
| A-5 | Agreement levels: ≥ 95% scoring-point agreement; median boundary difference ≤ 50 ms | `D-045` fixes the grid the 95% is measured on (0.5 s from clip start) | No | Approve |
| A-6 | Add `data/annotations/` to `.gitignore` | Supported by D-S7-4 (derived data inherits the audio's permissions) and D-S7-2 (never in version control). Without it, a reference file could be committed by mistake | No | Approve; it is a one-line change made only after approval |

### 1.1 Rule values that A-1 would approve

These are the protocol's values, plus the two it left implicit. The code takes every one as an explicit argument; none is a default.

| Value | Proposed | Source |
|---|---|---|
| Protocol version | `e0-annotation-v1` | protocol §9.1 |
| Time resolution | 10 ms | protocol §5.1 |
| Minimum inner pause | 150 ms | protocol §5.1 |
| Duration tolerance (label end vs. metadata duration) | **10 ms** (one resolution step) | not stated in the protocol; proposed here |
| Unreliable-timestamp cut-off for selection | **0.01 s**, the approved S5 `TIMING_DISCREPANCY_TOLERANCE_S` | S5 §4 |
| Selection seed | any fixed integer, recorded in the selection manifest; proposed `20261226` | protocol §4 rule 1 |
| Quotas | 12 / 4 / 4 / 4, then 16 split across the three duration tertiles (proposed 6 / 5 / 5) | protocol §4; the tertile split is not stated there |
| Overlap subset | 4 identical-Ayah + 8 other clips per reciter | protocol §7.1 |

### 1.2 One further point: keeping the validation shards

`D-042` makes **shard-by-shard** processing the default (D-S7-3): download, verify, process, delete. Annotation and E0 both need the three validation shards on disk for some weeks. Under the S7 plan that is the **stored-subset** mode, which needs its retention recorded. **Proposed retention (R-1):** keep Mushafs 4.0, 12.0 and 27.0 until the E0 report and any E1 validation runs are finished, or until the permission changes, then delete them under D-S7-5. This needs your approval together with G4.

## 2. Workflow (in order; each step's gate in brackets)

| # | Step | Command or action | Output | Check |
|---|---|---|---|---|
| 1 | Download the validation shards [G4, R-1] | §4 of `docs/E0_EXECUTION_AND_ROADMAP.md` | three verified shards; storage-manifest entries | SHA-256 against revision `8e3fe50e…` |
| 2 | Build S5 inputs for validation (metadata only) [none] | existing S5 builder | `ClipInput` records | S5 digests |
| 3 | Select clips [A-1] | `select_annotation_clips(...)` then `write_selection_manifest(...)` with the §1.1 values | `data/annotations/muaalem/8e3fe50e/selection-v1.json` (no audio) | digest recorded; written once, never rewritten |
| 4 | Write clip sheets [A-1] | `write_clip_sheets(selection, clips, juz30, path)` | `.../clip-sheets-v1.jsonl`: per clip, word IDs with canonical display text | one sheet per selected clip |
| 5 | Export temporary WAVs [A-3] | `python -m ml.acoustic.annotation_export export` (§7) | `data/interim/annotation-<run-id>/*.wav` | 120 files; deleted at step 10 |
| 6 | Install the tool [A-2] | your approval, then a manual install | Praat (or Audacity) | — |
| 7 | First annotation [A-4] | `ANN-1` labels all clips in the tool, one tier named `words` | one TextGrid (or label file) per clip | — |
| 8 | Convert and check [A-1] | `convert` then `check` (§3) | `.../e0-validation-v1.ann1.jsonl` | `check` prints `OK` and the SHA-256 |
| 9 | Second annotation and agreement [A-4, A-5] | `ANN-2` labels the overlap subset blind; `convert`, then `agree` (§3) | `.../e0-validation-v1.ann2.jsonl`; agreement figures | exit code 0 only if both levels are met |
| 10 | Adjudicate, finalise, clean up [A-4, D-042] | `ADJ` resolves disagreements (protocol §8), with the adjudication log; final `check`; delete the WAV folder and log the deletion | `.../e0-validation-v1.jsonl` and its SHA-256 | the SHA-256 goes into the E0 run's frozen configuration |

## 3. Commands

All run from the project root with `.venv\Scripts\python.exe`. They read label files and sheets only, never audio. `check` and `agree` refuse any training or test reciter.

```powershell
# Convert one clip's Praat TextGrid into a reference record (appended; a clip can't be added twice)
.\.venv\Scripts\python.exe -m ml.acoustic.annotation_workflow convert `
  --tool praat --labels <clip>.TextGrid --tier words `
  --sheets data\annotations\muaalem\8e3fe50e\clip-sheets-v1.jsonl --segment-uid <uid> `
  --annotator ANN-1 --protocol-version e0-annotation-v1 `
  [--flag REPEAT_IN_CLIP] [--merged-after 89:1:2] `
  --out data\annotations\muaalem\8e3fe50e\e0-validation-v1.ann1.jsonl

# Check a whole reference file (protocol §6.4); prints OK and the SHA-256, or REFUSED with every problem
.\.venv\Scripts\python.exe -m ml.acoustic.annotation_workflow check `
  --reference data\annotations\muaalem\8e3fe50e\e0-validation-v1.ann1.jsonl `
  --sheets data\annotations\muaalem\8e3fe50e\clip-sheets-v1.jsonl `
  --protocol-version e0-annotation-v1 --resolution-ms 10 --min-inner-pause-ms 150 --duration-tolerance-ms 10

# Agreement between the two annotators on the overlap subset (scoring times: the D-045 grid)
.\.venv\Scripts\python.exe -m ml.acoustic.annotation_workflow agree `
  --first  data\annotations\muaalem\8e3fe50e\e0-validation-v1.ann1.jsonl `
  --second data\annotations\muaalem\8e3fe50e\e0-validation-v1.ann2.jsonl `
  --sheets data\annotations\muaalem\8e3fe50e\clip-sheets-v1.jsonl `
  --min-point-agreement 0.95 --max-median-boundary-ms 50 `
  --protocol-version e0-annotation-v1 --resolution-ms 10 --min-inner-pause-ms 150 --duration-tolerance-ms 10
```

For Audacity, use `--tool audacity --labels <clip>.txt`. The numeric values shown are the approved A-1 and A-5 values (`D-046`).

## 4. Templates

**Tool setup.** One interval tier named `words` (Praat), or one label track (Audacity). Every stretch of the clip gets a label: a word ID copied from the clip sheet, or `PAUSE`. No Arabic is typed.

**Clip sheet** (generated at step 4, read-only for the annotator):

```json
{"sheet_version": "e0-clip-sheet-v1", "segment_uid": "<uid>", "reciter_id": 4, "duration_s": 5.72,
 "selection_digest": "<sha256>",
 "words": [{"word_id": "89:1:1", "display_text": "<canonical Tanzil text>"},
           {"word_id": "89:1:2", "display_text": "<canonical Tanzil text>"}]}
```

**Flags and `MERGED` boundaries** are given on the `convert` command (`--flag`, `--merged-after <earlier word ID>`), not typed into the tool. The converter stores a merged boundary as `"merged_with_next": true` on the earlier word (A-8). How the annotator notes them while working, for example a column on a printed sheet, is for the annotators and does not reach the reference file.

**Reference record** (one line per clip, protocol §9.1; no audio, no Arabic):

```json
{"segment_uid": "<uid>", "reciter_id": 4, "duration_s": 5.72,
 "intervals": [{"start": 0.0, "end": 0.31, "label": "PAUSE"},
               {"start": 0.31, "end": 0.98, "label": "89:1:1", "merged_with_next": true},
               {"start": 0.98, "end": 1.42, "label": "89:1:2"}],
 "flags": [], "annotator": "ANN-1", "reviewed_by": null, "protocol_version": "e0-annotation-v1"}
```

**Adjudication log** (protocol §8 item 4; one line per resolved disagreement, no audio):

```json
{"segment_uid": "<uid>", "word_id": "89:1:2", "boundary": "end",
 "ann1_s": 1.42, "ann2_s": 1.51, "final_s": 1.45, "decided_by": "ADJ", "reason": "<short>"}
```

## 5. What only the annotators can do

- Confirm they meet protocol §7.3 (they can follow recitation word by word).
- Label the 120 clips (`ANN-1`, about 2–3 hours, estimated) and the 36-clip overlap subset (`ANN-2`, about 1 hour, estimated).
- Resolve disagreements together, and use `ADJ` for anything still open.
- Flag unusable clips. A flagged clip is excluded with its reason; it is never swapped for an easier one (protocol §4 rule 5).

## 6. Tests (synthetic only)

`ml/tests/test_acoustic_annotation_workflow.py` (18 tests) covers:
- sheets from frozen text;
- Praat and Audacity parsing;
- the A-8 mapping;
- the pseudonym rule;
- refusal of test and training reciters;
- off-grid times;
- an end-to-end convert, check and agree run.

`ml/tests/test_acoustic_annotation.py` covers the underlying checks.

## 7. A-4 readiness checklist (2026-12-27; annotation not started)

**Done (verified):**
- [x] Method approved: `D-046` (A-1, A-2 Praat, A-3, A-5, A-6); storage `D-042`, `D-047`.
- [x] Validation audio on disk and verified (`D-048`, G4); every selected clip is present in the three shards.
- [x] Selection and clip sheets written (hashes at the top of this document).
- [x] `convert`, `check` and `agree` commands (§3) and their 18 synthetic tests.
- [x] Model outputs and per-clip timelines of the default configuration for all 1,750 validation clips, including the 120 selected (`reports/e0/e0-validation-20261227T064303Z.clips.jsonl`), so the default headline can be scored without rerunning the model.

**Needs you (no technical work can replace it):**
- [ ] **A-4: name three people privately** (never in the repository): `ANN-1`, `ANN-2` (independent of `ANN-1`), `ADJ`. Each must meet protocol §7.3.
- [ ] Approve installing Praat on the annotators' machine (A-2 says it is installed only when A-4 is arranged).

**Written 2026-12-27 (synthetic-tested; not yet run on real audio or real annotations):**
- [x] **WAV export** (step 5, A-3): `python -m ml.acoustic.annotation_export export --expected-selection-sha256 <selection hash above> --duration-tolerance-s <value>`. Writes the 120 selected clips to `data/interim/annotation-<run-id>/` as 16 kHz mono 16-bit PCM WAV, named `r<reciter>_m<mushaf>_<segment>.wav`, with `export-manifest.json` (exact `segment_uid`, reciter, Mushaf, segment, samples, durations, SHA-256; no Arabic, no names). Every clip passes the validation guard before any audio is read; shards are checked against the storage manifest; each file is read back and checked; a duration that differs from the sheet beyond the tolerance stops the export. An existing folder is never reused; any failure deletes the whole folder. `verify --run-dir <dir>` re-checks it; `delete --run-dir <dir> --who operator` deletes it and appends to `data/manifests/private/deletions.jsonl` (`D-042`). The duration tolerance has no default: it is chosen when the export is run (the sheets' durations come from the dataset metadata). 14 tests (`ml/tests/test_annotation_export.py`).
- [x] **Finalise** (step 10): `python -m ml.acoustic.annotation_finalise --ann1 …ann1.jsonl --log …adjudication.jsonl [--ann2 …ann2.jsonl] --sheets clip-sheets-v1.jsonl --out …e0-validation-v1.jsonl --audit …e0-validation-v1.audit.json <rules>`. Checks the `ANN-1` file in full, checks each log line (exact fields; `decided_by` `ANN-1+ANN-2` or `ADJ`; a reason; times on the grid; one decision per boundary; `ann1_s` equal to `ANN-1`'s boundary; with `--ann2`, `ann2_s` equal to `ANN-2`'s), moves each shared edge so intervals stay contiguous, keeps `merged_with_next` (A-8) and flags, re-checks every record, and writes the output only after a full `load_reference_file` check. Inputs are confirmed unchanged by hash; output and audit are never overwritten. Clip-level changes (flags, word sequence) are made in `ANN-1`'s labels and converted again, not in the log. 18 tests (`ml/tests/test_annotation_finalise.py`).
- [x] **Headline scoring** (roadmap step 9): `python -m ml.acoustic.e0_headline score --expected-reference-sha256 <finalised hash> --config default=reports/e0/e0-validation-20261227T064303Z.clips.jsonl [--config min_score_1.5=<rerun file>] <rules>`. Scores the raw tracker outputs (no `D-049` substitution) at the `D-045` points against the finalised file; single-Surah mode is the headline, Juz 30 beside it. Reports every outcome class separately, accuracy, coverage, confirmed-only accuracy, uncertain rate, FCR (non-ambiguous, checked against ε) and overall FCR, failure rate, position distance, the `D-027` table, T3 FCR, per-reciter cells and bootstrap intervals in both S6 §10 schemes. Each configuration gets a limits check with the `D-045` values; **nothing is selected or applied**: choosing an operating point (S6 §11.2) stays a separate decision. The 85% and latency targets are reported as NOT_EVALUATED. The candidate's timelines come from `python -m ml.acoustic.e0_headline rerun --name min_score_1.5 --tracker min_score=1.5` (runs the model on the 120 selected clips only, both modes plus T3; `D-048`). Checked: the existing validation file holds timelines for all 120 selected clips in both modes and T3, so the default needs no rerun. 8 tests (`ml/tests/test_acoustic_e0_headline.py`).
- The export's duration tolerance is 0.01 s (`D-051`; measured audio lengths match the sheets exactly).
- Still open for these tools: nothing technical. The export's duration tolerance (passed at export time) and the rules arguments (`--protocol-version e0-annotation-v1 --resolution-ms 10 --min-inner-pause-ms 150 --duration-tolerance-ms 10`, the A-1 values) are passed on the command line, never defaulted.

**When the annotators are available, in order:**

| # | Who | Action | Command / file | Expected output |
|---|---|---|---|---|
| 1 | me | Export the WAVs | `annotation_export export`, then `verify` | 120 `.wav` files in `data/interim/annotation-<run-id>/` |
| 1b | me | Hand over on an encrypted USB drive (`D-051`) | `python -m ml.acoustic.annotation_export handover --run-dir data/interim/annotation-<run-id> --destination <folder on the encrypted drive> --label USB-1 --encrypted-drive-confirmed --who operator` | a copy re-checked by SHA-256; one line in `data/manifests/private/transfers.jsonl` |
| 2 | you | Install Praat on the annotators' own computer (`D-051`) | manual | Praat opens a WAV |
| 3 | `ANN-1` | Label all 120 clips: one `words` tier; word IDs from the clip sheet, or `PAUSE` | one `.TextGrid` per clip | 120 TextGrids |
| 4 | me | Convert and check | `convert` per clip, then `check` (§3), output `…\e0-validation-v1.ann1.jsonl` | `OK` and a SHA-256 |
| 5 | `ANN-2` | Label the 36 overlap clips **blind** (without seeing `ANN-1`'s files) | one `.TextGrid` per clip | 36 TextGrids |
| 6 | me | Convert and measure agreement | `convert` (`--annotator ANN-2`, `…ann2.jsonl`), then `agree` (§3) | exit code 0 only if point agreement ≥ 95% and median boundary difference ≤ 50 ms |
| 7 | `ANN-1`, `ANN-2`, then `ADJ` | Resolve disagreements; `ADJ` decides what remains | adjudication log (template §4) | one line per resolved disagreement |
| 7b | ANN-1 or operator | Delete the USB and annotation-computer copies, then record it (`D-051`) | `python -m ml.acoustic.annotation_export external-deletion --run-id <run-id> --label USB-1 --who operator --details "USB copy and annotation computer copy deleted"` | the handover is closed; until then the project copy cannot be deleted |
| 8 | me | Finalise, check, delete the WAVs | `annotation_finalise`, then `check`; `annotation_export delete` logs the deletion (`D-042`) | `e0-validation-v1.jsonl`, its SHA-256; empty `data/interim/` |
| 9 | me | Headline | `e0_headline rerun` for the candidate, then `e0_headline score` | S6 §12 report in `reports/e0/`: headline, coverage, FCR, intervals, limits check per configuration; no selection (a separate decision) |

If agreement in step 6 fails A-5, the rules are refined and the clips re-annotated (protocol §7.2); the thresholds are not changed. A clip flagged unusable is excluded with its reason, never replaced.
