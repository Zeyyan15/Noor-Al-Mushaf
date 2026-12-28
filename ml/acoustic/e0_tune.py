"""Provisional E0 tuning of the aligner and tracker on validation data (``D-050``).

``python -m ml.acoustic.e0_tune [--per-reciter 100] [--workers 2]``

**Provisional.** Ranking uses the secondary *dataset reference* (T1 clip-end under ``D-049``,
T3), because manual references (A-4) do not exist yet. S6 §16 Q13 is answered by ``D-050`` for
this provisional step only: the final operating point is re-selected on the manual-reference
headline once it exists. Nothing here is compared with the 85% target or ``D-026``.

Data (validation reciters 4, 12, 27 only; ``VALIDATION_DIAGNOSTIC`` guard):

- The 120 clips of the annotation selection (``selection-v1.json``) are **held out** from
  ranking, so the later headline is not scored on clips used to rank configurations.
- The remaining ordinary (non-identical) Juz 30 clips are shuffled with the E0 seed into a
  **tuning set A** and a disjoint **check set B** of ``--per-reciter`` clips per reciter.
- Identical-Ayah clips (all in the selection) are used **only as the ``D-027`` veto**: any
  premature or wrong-copy confirmation, at clip end or anywhere in the clip, in Surah or Juz 30
  mode, discards the configuration. They never contribute to accuracy.
- T3: each set clip against a wrong Surah passage (``build_t3_inputs``).

Selection: ``select_operating_point`` with ``D045_FCR_LIMITS`` (S6 §11.2; limits never
relaxed). Configurations differ only in ``TrackerConfig`` and ``PosteriorAlignerConfig`` values
(S6 §11.1); no code of the frozen tracker or aligner changes. Model log-probabilities are
computed once per clip and reused by every configuration.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml.acoustic import e0_execute as ex
from ml.acoustic.ctc_vocab import build_vocabulary_mapping, jonatasgrosman_vocabulary
from ml.acoustic.e0_evaluation import score_clip_end, score_off_passage, summarise_off_passage
from ml.acoustic.e0_parameters import (
    D045_FCR_LIMITS,
    D045_SCORING_PARAMETERS,
    ConfigurationResult,
    SelectionOutcome,
    select_operating_point,
)
from ml.acoustic.e0_runner import E0Clip, E0Runner, ModelInfo
from ml.acoustic.eval_inputs import (
    ClipInput,
    ExpectedOutcome,
    OffPassageInput,
    PassageCatalog,
    PassageMode,
    build_t3_inputs,
)
from ml.acoustic.experiment_record import write_run_record
from ml.acoustic.metrics import DataKind
from ml.acoustic.posterior_aligner import PosteriorAlignerConfig
from ml.acoustic.protocol_stats import nearest_rank_percentile
from ml.acoustic.run_guard import ClipAccessGuard, RunPurpose
from ml.acoustic.scoring_points import D027_VIOLATIONS, summarise
from ml.tracking.word_tracker import TrackerConfig

SELECTION = ex.ROOT / "data" / "annotations" / "muaalem" / "8e3fe50e" / "selection-v1.json"
PROVISIONAL = "PROVISIONAL (D-050): ranked on the dataset reference; re-select on the headline"

TRACKER_GRID = {
    "min_score": (2.0, 1.5, 1.0),
    "min_margin": (1.0, 0.5),
    "jump_min_score": (3.0, 2.0),
}
ALIGNER_GRID = {"word_match_credit": (0.5, 1.0)}

L3_PAUSE_MS = (400, 250)
"""L3 CANDIDATE (disabled): ``pause_ms`` values added to the aligner grid only with an
L3 approval reference (``docs/RECITATION_ANALYSIS_DESIGN.md`` L3). 400 is the default."""
L3_GATE = "L3"


class CandidateRefusedError(RuntimeError):
    """A disabled candidate was requested without its approval reference."""


def check_l3(approval: str | None) -> str:
    if not approval or not approval.strip().startswith(f"{L3_GATE}:"):
        raise CandidateRefusedError(
            "pause_ms tuning (L3) is disabled until L3 is approved and recorded; "
            f"pass --l3-approval '{L3_GATE}:<decision id>'"
        )
    return approval.strip()


LAG_GATE = "D-054"
LAG_GRID_TRACKER = {"min_score": (2.0, 1.5), "min_margin": (1.0, 0.5)}
LAG_L1_LOGPROB = (None, math.log(0.9), math.log(0.7))
LAG_L2 = (None, (0.8, 0.8))
"""L1/L2 grid (``D-054``), fixed before any run: tracker ``min_score`` and ``min_margin``
as above (``jump_min_score`` 3.0, ``word_match_credit`` 0.5, ``pause_ms`` 400 default);
L1 last-letter probability off, 0.9 or 0.7; L2 off or mean credit 0.8 with score floor 0.8."""


def check_lag(approval: str | None) -> str:
    if not approval or approval.strip() != LAG_GATE:
        raise CandidateRefusedError(f"the L1/L2 grid needs --lag-approval {LAG_GATE}")
    return approval.strip()


def lag_grid() -> list[tuple[str, dict, dict]]:
    """The 24-configuration L1/L2 grid; the defaults are included."""
    out = []
    for min_score, min_margin, l1, l2 in itertools.product(
        *LAG_GRID_TRACKER.values(), LAG_L1_LOGPROB, LAG_L2
    ):
        tracker: dict = {"min_score": min_score, "min_margin": min_margin}
        aligner: dict = {}
        if l1 is not None:
            aligner["provisional_complete_logprob"] = l1
        if l2 is not None:
            tracker["normalised_min_mean"], tracker["normalised_min_score"] = l2
        TrackerConfig(**tracker)
        PosteriorAlignerConfig(**aligner)
        l1_id = "off" if l1 is None else f"{math.exp(l1):.1f}"
        l2_id = "off" if l2 is None else f"{l2[0]:g}"
        out.append((f"t{min_score:g}-{min_margin:g}-L1{l1_id}-L2{l2_id}", tracker, aligner))
    return out


def grid(*, l3_approval: str | None = None) -> list[tuple[str, dict, dict]]:
    """(config_id, tracker overrides, aligner overrides); the defaults are included.

    Without an L3 approval the grid is the D-050 grid exactly (24 configurations).
    """
    out = []
    aligner_grid = dict(ALIGNER_GRID)
    if l3_approval is not None:
        check_l3(l3_approval)
        aligner_grid["pause_ms"] = L3_PAUSE_MS
    keys = (*TRACKER_GRID, *aligner_grid)
    for values in itertools.product(*TRACKER_GRID.values(), *aligner_grid.values()):
        chosen = dict(zip(keys, values, strict=True))
        tracker = {k: chosen[k] for k in TRACKER_GRID}
        aligner = {k: chosen[k] for k in aligner_grid}
        if tracker["jump_min_score"] < tracker["min_score"]:
            continue
        TrackerConfig(**tracker)  # validates (D-027 repeat margin stays stricter)
        PosteriorAlignerConfig(**aligner)
        config_id = "t" + "-".join(f"{chosen[k]:g}" for k in keys)
        out.append((config_id, tracker, aligner))
    return out


def is_default(tracker: dict, aligner: dict) -> bool:
    t, a = TrackerConfig(), PosteriorAlignerConfig()
    return all(getattr(t, k) == v for k, v in tracker.items()) and all(
        getattr(a, k) == v for k, v in aligner.items()
    )


class PrecomputedModel:
    """Returns stored log-probabilities for the clip whose samples were just requested."""

    def __init__(self, info: ModelInfo, log_probs: dict[str, np.ndarray]) -> None:
        self._info = info
        self._log_probs = log_probs
        self.current: str | None = None

    @property
    def info(self) -> ModelInfo:
        return self._info

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        if self.current is None:
            raise RuntimeError("no clip selected")
        out, self.current = self._log_probs[self.current], None
        return out


def _stand_in_samples(model: PrecomputedModel, uid: str, length: int):
    def samples() -> np.ndarray:
        model.current = uid
        return np.zeros(length, dtype=np.float32)  # length only; the model ignores samples

    return samples


# -- worker ----------------------------------------------------------------------------------

_W: dict = {}


def _init(info: ModelInfo, log_probs, lengths, inputs_by_mode, sets, negatives) -> None:
    _W.update(
        info=info,
        log_probs=log_probs,
        lengths=lengths,
        inputs=inputs_by_mode,
        sets=sets,
        negatives=negatives,
        catalog=PassageCatalog(),
        mapping=build_vocabulary_mapping(jonatasgrosman_vocabulary()),
    )


def _evaluate(config_id: str, tracker: dict, aligner: dict, set_name: str) -> dict:
    catalog: PassageCatalog = _W["catalog"]
    model = PrecomputedModel(_W["info"], _W["log_probs"])
    runner = E0Runner(
        model,
        _W["mapping"],
        data_kind=DataKind.VALIDATION,
        chunk_ms=ex.CHUNK_MS,
        aligner_config=PosteriorAlignerConfig(**aligner),
        tracker_config=TrackerConfig(**tracker),
        guard=ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC),
    )
    classifier_for = ex._classifiers(catalog)

    def run(clips: Sequence[ClipInput], mode: PassageMode, passage_of=None):
        passages = {
            c.segment_uid: (
                passage_of(c) if passage_of else catalog.passage_for(c.surah_number, mode)
            )
            for c in clips
        }
        records = runner.run(
            [
                E0Clip(
                    c.segment_uid,
                    c.reciter_id,
                    passages[c.segment_uid],
                    _stand_in_samples(model, c.segment_uid, _W["lengths"][c.segment_uid]),
                )
                for c in clips
            ]
        )
        return records, passages

    started = time.perf_counter()
    ordinary = _W["sets"][set_name]
    records, passages = run(ordinary, PassageMode.SURAH)
    by_uid = {c.segment_uid: c for c in ordinary}
    points = [
        score_clip_end(
            classifier_for(passages[r.clip_id]), r, by_uid[r.clip_id], retained_highlight=True
        )
        for r in records
    ]
    summary = summarise(points, data_kind=DataKind.VALIDATION, parameters=D045_SCORING_PARAMETERS)
    chunk_ms = [c.mapping_ms + c.align_ms for r in records for c in r.timeline]

    negatives: list[OffPassageInput] = _W["negatives"][set_name]
    t3_records, _ = run(
        [by_uid[n.segment_uid] for n in negatives],
        PassageMode.SURAH,
        passage_of=lambda c, neg={n.segment_uid: n for n in negatives}: catalog.surah_passage(
            int(neg[c.segment_uid].negative_passage_id.split(":")[0])
        ),
    )
    off = summarise_off_passage(
        [score_off_passage(r, n) for r, n in zip(t3_records, negatives, strict=True)],
        data_kind=DataKind.VALIDATION,
        skipped_without_negative=0,
    )

    # D-027 veto: identical-Ayah clips in both passage modes, clip end and whole clip.
    violations = 0
    identical_clips = 0
    for mode in (PassageMode.SURAH, PassageMode.JUZ30):
        clips = _W["inputs"][mode.value]
        ident_records, ident_passages = run(clips, mode)
        ident_by_uid = {c.segment_uid: c for c in clips}
        for r in ident_records:
            identical_clips += 1
            point = score_clip_end(
                classifier_for(ident_passages[r.clip_id]),
                r,
                ident_by_uid[r.clip_id],
                retained_highlight=True,
            )
            violations += point.outcome in D027_VIOLATIONS
        whole = ex._whole_clip(ident_records, ident_by_uid, ident_passages, classifier_for)
        violations += whole["identical_clips_with_any_confirmation_in_their_group"]

    return {
        "config_id": config_id,
        "set": set_name,
        "tracker": tracker,
        "aligner": aligner,
        "default": is_default(tracker, aligner),
        "scored": summary.scored,
        "accuracy": summary.accuracy,
        "coverage": summary.coverage,
        "confirmed_only_accuracy": summary.confirmed_only_accuracy,
        "fcr": summary.false_confirmation_rate,
        "within_k_accuracy": summary.within_k_accuracy,
        "uncertain_rate": summary.uncertain_rate,
        "t3_negatives": off.negatives,
        "t3_fcr": off.false_confirmation_rate,
        "d027_violations": int(violations),
        "identical_clip_runs": identical_clips,
        "chunk_align_ms_p95": nearest_rank_percentile(chunk_ms, 95) if chunk_ms else None,
        "seconds": round(time.perf_counter() - started, 1),
    }


def _result(row: dict) -> ConfigurationResult:
    return ConfigurationResult(
        config_id=row["config_id"],
        data_kind=DataKind.VALIDATION,
        d027_violations=row["d027_violations"],
        fcr=row["fcr"],
        t3_fcr=row["t3_fcr"],
        accuracy=row["accuracy"],
        coverage=row["coverage"],
        latency_p95_s=None,  # offline chunk timing is not end-to-end latency
    )


# -- driver ----------------------------------------------------------------------------------


def split_sets(
    ordinary: Sequence[ClipInput], held_out: frozenset[str], *, per_reciter: int, seed: int
) -> dict[str, list[ClipInput]]:
    """Disjoint tuning set A and check set B, ``per_reciter`` clips per reciter each.

    Held-out clips and identical-Ayah clips are refused rather than silently dropped, so a
    caller can't put them into the ranking by mistake."""
    for c in ordinary:
        if c.segment_uid in held_out:
            raise ValueError(f"{c.segment_uid} is held out (annotation selection)")
        if c.expected_outcome is not ExpectedOutcome.POSITION:
            raise ValueError(f"{c.segment_uid} is an identical-Ayah clip (veto only)")
    rng = random.Random(seed)
    sets: dict[str, list[ClipInput]] = {"A": [], "B": []}
    for reciter in sorted({c.reciter_id for c in ordinary}):
        pool = sorted((c for c in ordinary if c.reciter_id == reciter), key=lambda c: c.sort_key)
        rng.shuffle(pool)
        if len(pool) < 2 * per_reciter:
            raise SystemExit(f"reciter {reciter}: only {len(pool)} clips for two sets")
        sets["A"] += pool[:per_reciter]
        sets["B"] += pool[per_reciter : 2 * per_reciter]
    return sets


def selection_fields(outcome: SelectionOutcome) -> dict[str, object]:
    """Record fields: ``selected`` is a configuration only if the S6 rule chose one.

    A lowest-FCR fallback is never written as ``selected`` (it does not meet the limits)."""
    chosen = outcome.chosen if outcome.meets_limits else None
    fallback = outcome.lowest_fcr_fallback
    return {
        "meets_limits": outcome.meets_limits,
        "selected": chosen.config_id if chosen else None,
        "lowest_fcr_fallback_not_meeting_limits": (
            None if chosen else (fallback.config_id if fallback else None)
        ),
    }


def selection_lines(outcome: SelectionOutcome) -> list[str]:
    fields = selection_fields(outcome)
    if fields["selected"]:
        return [f"selected operating point (meets every limit): **{fields['selected']}**"]
    out = ["selected: **none** (no configuration meets the D-045 limits)"]
    if fields["lowest_fcr_fallback_not_meeting_limits"]:
        out.append(
            "lowest-FCR configuration, reported only, NOT selected and NOT meeting the limits: "
            f"{fields['lowest_fcr_fallback_not_meeting_limits']}"
        )
    return out


def _headline_uids() -> frozenset[str]:
    data = json.loads(SELECTION.read_text(encoding="utf-8"))
    return frozenset(c["segment_uid"] for c in data["clips"])


def tune(
    per_reciter: int,
    workers: int,
    l3_approval: str | None = None,
    lag_approval: str | None = None,
) -> Path:
    started = time.perf_counter()
    setup = ex._setup(RunPurpose.VALIDATION_DIAGNOSTIC, "validation")
    held_out = _headline_uids()

    def local(c: ClipInput) -> bool:
        reader = setup.readers.get(c.moshaf_id)
        return reader is not None and c.segment_index in reader.segment_indexes

    surah = [
        c for c in ex._t1(PassageMode.SURAH, setup.catalog) if c.split == "validation" and local(c)
    ]
    juz = [
        c for c in ex._t1(PassageMode.JUZ30, setup.catalog) if c.split == "validation" and local(c)
    ]
    ordinary = [
        c
        for c in surah
        if c.expected_outcome is ExpectedOutcome.POSITION and c.segment_uid not in held_out
    ]
    identical = {
        "surah": [
            c for c in surah if c.expected_outcome is ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH
        ],
        "juz30": [c for c in juz if c.expected_outcome is ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH],
    }
    sets = split_sets(ordinary, held_out, per_reciter=per_reciter, seed=ex.SEED)
    negatives = {}
    for name, clips in sets.items():
        negs, skips = build_t3_inputs(clips, catalog=setup.catalog)
        if skips:
            raise SystemExit(f"set {name}: {len(skips)} clips without a safe negative")
        negatives[name] = negs

    needed = {
        c.segment_uid: c for c in (*sets["A"], *sets["B"], *identical["surah"], *identical["juz30"])
    }
    log_probs: dict[str, np.ndarray] = {}
    lengths: dict[str, int] = {}
    t0 = time.perf_counter()
    for uid, c in sorted(needed.items()):
        samples = setup.readers[c.moshaf_id].samples(c.segment_index)
        lengths[uid] = int(samples.size)
        log_probs[uid] = setup.model.log_probs(samples)
    model_s = time.perf_counter() - t0
    if setup.model.non_finite_outputs:
        raise SystemExit("non-finite model outputs")
    print(f"model outputs for {len(needed)} clips in {model_s:.0f} s", flush=True)

    if lag_approval is not None:
        check_lag(lag_approval)
        configs = lag_grid()
    else:
        configs = grid(l3_approval=l3_approval)
    init = (setup.model.info, log_probs, lengths, identical, sets, negatives)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=init) as pool:
        rows_a = list(
            pool.map(_evaluate, *zip(*[(i, t, a, "A") for i, t, a in configs], strict=True))
        )
        for row in rows_a:
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "config_id",
                            "accuracy",
                            "coverage",
                            "fcr",
                            "t3_fcr",
                            "d027_violations",
                        )
                    }
                ),
                flush=True,
            )
        outcome = select_operating_point([_result(r) for r in rows_a], limits=D045_FCR_LIMITS)
        reference = outcome.chosen or outcome.lowest_fcr_fallback  # rechecked on set B only
        safe = [
            r
            for r in rows_a
            if r["d027_violations"] == 0
            and r["t3_fcr"] is not None
            and r["t3_fcr"] <= D045_FCR_LIMITS.epsilon3
        ]
        by_accuracy = max(
            safe or rows_a, key=lambda r: (r["accuracy"] or 0.0, r["coverage"] or 0.0)
        )
        check_ids = (
            {r["config_id"] for r in rows_a if r["default"]}
            | {
                by_accuracy["config_id"],
            }
            | ({reference.config_id} if reference else set())
        )
        check = [(i, t, a, "B") for i, t, a in configs if i in check_ids]
        rows_b = list(pool.map(_evaluate, *zip(*check, strict=True)))

    run_id = f"e0-tuning-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    record = ex._record(
        setup,
        run_id=run_id,
        split="validation",
        clips=[*sets["A"], *sets["B"]],
        parameters={
            "chunk_ms": ex.CHUNK_MS,
            "tracker_grid": TRACKER_GRID if lag_approval is None else LAG_GRID_TRACKER,
            "aligner_grid": (
                {**ALIGNER_GRID, **({"pause_ms": L3_PAUSE_MS} if l3_approval else {})}
                if lag_approval is None
                else {"provisional_complete_logprob": LAG_L1_LOGPROB}
            ),
            "lag_candidates": (
                None
                if lag_approval is None
                else {"approval": lag_approval, "l2_normalised_mean_and_floor": LAG_L2}
            ),
            "per_reciter": per_reciter,
            "held_out_headline_clips": len(held_out),
            "identical_clips_veto_only": {k: len(v) for k, v in identical.items()},
            "ranking_reference": "dataset reference: T1 clip-end (D-049) and T3",
        },
        scoring=D045_SCORING_PARAMETERS.to_dict(),
        duration_s=time.perf_counter() - started,
        metrics={
            "status": PROVISIONAL,
            "selection": outcome.lines(),
            **selection_fields(outcome),
            "best_accuracy_within_t3_limit": by_accuracy["config_id"],
            "set_a": rows_a,
            "set_b": rows_b,
        },
        limitations=ex.COMMON_LIMITATIONS[:1]
        + ex.COMMON_LIMITATIONS[2:]
        + (
            PROVISIONAL,
            "Clip-end FCR counts a highlight still one word behind as a false confirmation "
            "(D-049, k = 1 near is still a confirmation); lag dominates it.",
            "Identical-Ayah clips are a veto only, and are part of the held-out selection.",
        ),
    )
    record = replace(record, used_for_tuning=True)  # validation diagnostics may tune (S6 §11.1)
    path = write_run_record(record, ex.REPORTS)
    text = _report(
        run_id,
        outcome,
        by_accuracy["config_id"],
        rows_a,
        rows_b,
        held_out,
        identical,
        per_reciter,
    )
    (ex.REPORTS / f"{run_id}.md").write_text(text, encoding="utf-8")
    print(text)
    return path


def _pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _report(run_id, outcome, best_acc, rows_a, rows_b, held_out, identical, per_reciter) -> str:
    head = "| config | tracker | aligner | exact | coverage | conf.-only | FCR | T3 FCR | D-027 |"
    sep = "|---|---|---|---|---|---|---|---|---|"

    def row(r):
        mark = " (default)" if r["default"] else ""
        return (
            f"| {r['config_id']}{mark} | {json.dumps(r['tracker'])} | {json.dumps(r['aligner'])} | "
            f"{_pct(r['accuracy'])} | {_pct(r['coverage'])} | {_pct(r['confirmed_only_accuracy'])} | "
            f"{_pct(r['fcr'])} | {_pct(r['t3_fcr'])} | {r['d027_violations']} |"
        )

    lines = [
        f"# E0 provisional tuning: {run_id}",
        "",
        f"**{PROVISIONAL}.** Validation diagnostic; dataset reference; never compared with the 85% "
        "target or D-026.",
        "",
        f"- tuning set A and check set B: {per_reciter} ordinary clips per reciter each, disjoint; "
        f"the {len(held_out)} annotation-selection clips are held out",
        f"- D-027 veto: {len(identical['surah'])} Surah-mode and {len(identical['juz30'])} Juz 30-mode "
        "identical-Ayah clips, clip end and whole clip",
        "",
        "## Selection (S6 §11.2, D-045 limits)",
        *[f"- {line}" for line in outcome.lines()],
        *[f"- {line}" for line in selection_lines(outcome)],
        f"- highest exact accuracy among D-027-safe configurations within ε₃: **{best_acc}**",
        "",
        "## Set A (tuning)",
        head,
        sep,
        *[row(r) for r in sorted(rows_a, key=lambda r: -(r["accuracy"] or 0))],
        "",
        "## Set B (check, unseen by the ranking)",
        head,
        sep,
        *[row(r) for r in rows_b],
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-reciter", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--l3-approval", default=None, help="L3:<decision id> (disabled candidate until approved)"
    )
    parser.add_argument(
        "--lag-approval", default=None, help=f"{LAG_GATE}: run the L1/L2 grid instead"
    )
    args = parser.parse_args(argv)
    if args.l3_approval is not None:
        check_l3(args.l3_approval)
    if args.lag_approval is not None:
        check_lag(args.lag_approval)
        if args.l3_approval is not None:
            parser.error("--lag-approval and --l3-approval are separate grids")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # the report uses ε and ₃
    tune(args.per_reciter, args.workers, args.l3_approval, args.lag_approval)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
