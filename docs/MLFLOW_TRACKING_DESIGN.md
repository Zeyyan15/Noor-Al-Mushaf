# Local MLflow Tracking: Integration Design (proposal under `D-009`)

**Status:** DESIGN ONLY, 2026-12-26. `D-009` (MLflow vs W&B) is **still open**: this document doesn't choose. Under gate G11 the master plan recommends local MLflow. This is the design that would follow if the user approves it. MLflow is **not installed**, and nothing here runs.

Until `D-009` is closed, E0 uses the JSON run records of `ml/acoustic/experiment_record.py` (E0-4) and nothing else. Those records stay the source of truth after MLflow arrives, too: MLflow would mirror them, never replace them.

## 1. Why local, and what must never leave the machine

| Constraint | Source | Consequence |
|---|---|---|
| No audio, and no audio-derived data, uploaded to a hosted service | S7 plan, D-S7-9 (proposed under `D-042`) | Tracking store on local disk only. No remote tracking server, no hosted MLflow, no W&B |
| `D-043` grants no redistribution | `D-043` | Logged items must not contain audio, waveforms, spectrograms or per-frame posteriors of Muaalem clips |
| Checkpoints, outputs and raw audio stay out of Git | master prompt; `.gitignore` | Store under `reports/`, which is already gitignored (`reports/**/*`). No `.gitignore` change needed |
| No personal data | S7 §8 | No user names, emails or machine user paths in tags or parameters. Hardware is logged by model name only |

## 2. Layout

```
reports/phase2/runs/<run_id>.json      E0-4 run records (source of truth; digest-checked)
reports/mlflow/                        local MLflow file store (mirror), if approved
```

- **Tracking URI:** `file:` URI pointing at `reports/mlflow`, set explicitly in code, never from an environment default. If the URI isn't a local `file:` path, the logger refuses to start.
- **Experiments:** one per milestone and purpose, e.g. `E0/VALIDATION_DIAGNOSTIC`, `E0/TRAINING_RECITER_DIAGNOSTIC`, `E0/SYNTHETIC_LOGIC_TEST`. Test runs go to `E0/FROZEN_TEST` and are logged only after the record passes its checks.

## 3. What is logged (mapped from the E0-4 run record)

| MLflow field | From the run record | Notes |
|---|---|---|
| run name | `run_id` | |
| tags | `purpose`, `data_kind`, `label`, `schema_version`, `model_id`, `revision`, `mapping_id`, `inventory_id`, `split`, `config_hash`, `used_for_tuning` | The purpose label is always a tag, so a synthetic run can't be shown without it |
| params | `parameters`, `scoring_parameters` (flattened), `seed`, `dataset_revision`, `manifest_sha256`, `checkpoint_sha256` | Scoring parameters show exactly which S6 values were used; `near_tolerance_words = None` is logged as the text `undefined` |
| metrics | numeric entries of `metrics` | Diagnostics, never target verdicts |
| artifact | the run-record JSON itself | The only artifact. No audio, no arrays, no model files |

Target statements (85% and `D-026`) are logged as tags copied from the record. MLflow is never used to compute or upgrade a verdict.

## 4. Integration point (code, after approval)

A small module, e.g. `ml/acoustic/tracking_mlflow.py`:
1. imports `mlflow` lazily inside one function, as the model loader does with PyTorch;
2. takes a **written and digest-checked** run record (`read_run_record`), so only records that passed the E0-4 rules reach MLflow;
3. refuses a non-`file:` tracking URI, and refuses an artifact that isn't the record JSON;
4. is optional: if `mlflow` isn't installed, the run still completes and its JSON record is kept.

Tests (when written) would use a temporary `file:` store and synthetic records only.

## 5. Decisions needed

| # | Decision | Recommendation |
|---|---|---|
| T-1 | Close `D-009`: local MLflow or W&B | Local MLflow (G11): hosted tracking conflicts with D-S7-9 |
| T-2 | Approve installing `mlflow` (a significant dependency, with a web UI and many transitive packages) | Install only before E1, when tuning runs multiply. E0 doesn't need it |
| T-3 | Approve the store location `reports/mlflow/` | Yes: already gitignored, on the project disk, not synced to OneDrive (checked 2026-12-26) |
| T-4 | Whether the MLflow UI may be started locally (binds to `127.0.0.1` only) | Yes, local only, never exposed |
