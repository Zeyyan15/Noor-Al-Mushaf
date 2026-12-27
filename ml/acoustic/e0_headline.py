"""A-4 tool C: the E0 headline against the manual references (S6 §2.1, §3.2, §10, §12; D-045).

``python -m ml.acoustic.e0_headline score --reference … --expected-reference-sha256 …
   --config default=reports/e0/<validation run>.clips.jsonl [--config NAME=FILE …] <rules>``
``python -m ml.acoustic.e0_headline rerun --name NAME --tracker min_score=1.5 [--aligner …]``

What ``score`` reports, per configuration, and nothing more:

- **Headline: chunk-level word-position accuracy** at the ``D-045`` scoring points (every
  0.5 s from clip start; the tracker output for audio up to that time; k = 1 word). The
  reference is the finalised manual file (tool B), checked in full and pinned by SHA-256.
  Single-Surah passage mode is the headline; Juz 30 is reported beside it (S6 §9).
- Every outcome class counted separately: ``CORRECT``, ``NEAR``, ``WRONG``, ``ABSTAINED``
  (uncertain), ``REJECTED`` (off-passage), ``NO_SPEECH`` and ``FAILED``; unscored points
  (pauses, Basmala, 109:1) counted apart.
- Coverage, confirmed-only accuracy, uncertain rate, the non-ambiguous FCR (checked against
  ε), the overall FCR (adds identical-Ayah confirmations, S6 §3.2), failure rate (over all
  points), position distance, the ``D-027`` table per pair, and the T3 off-passage FCR
  (checked against ε₃).
- Percentile bootstrap intervals in both S6 §10 schemes (B = 10,000, fixed seed; cells under
  30 units get none; the reciter-cluster scheme over 3 reciters has only 10 distinct
  resamples, which the report states).
- A **limits check** per configuration (``D-027`` = 0, FCR ≤ ε, T3 FCR ≤ ε₃) with the
  ``D-045`` values unchanged. **No configuration is selected or applied here**: choosing an
  operating point under S6 §11.2 is a separate, recorded decision.
- Statement against targets: the 85% target and the ``D-026`` latency target are **not
  evaluated** (validation clips, not a frozen test run; offline timing is not end-to-end).

Clip-end figures from the validation run (``D-049``, dataset reference) are secondary
diagnostics and are **not** recomputed or mixed in here.

``rerun`` runs one named candidate configuration (for example ``min_score`` 1.5) on the
selected clips only, in both passage modes plus T3, and writes a per-clip timeline file in the
validation run's format, for ``score --config``. It runs the model (``D-048``) and reads
validation-reciter audio only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from ml.acoustic.annotation import AnnotationError, AnnotationSet
from ml.acoustic.e0_evaluation import (
    OffPassageOutcome,
    d027_table,
    position_distance_stats,
    score_off_passage,
    summarise_off_passage,
)
from ml.acoustic.e0_parameters import D045_FCR_LIMITS, D045_SCORING_PARAMETERS, FcrLimits
from ml.acoustic.metrics import DataKind
from ml.acoustic.protocol_stats import Unit, bootstrap_interval, grouped_rate
from ml.acoustic.scoring_points import (
    _CONFIRMED_WRONG,
    Category,
    Outcome,
    PointOutcome,
    ScoringPointClassifier,
    ScoringSummary,
    TimedDecision,
    summarise,
)
from ml.tracking.vocabulary import TrackingStatus

LABEL = "manual-reference headline (validation diagnostic)"
HEADLINE_MODE = "surah"
MODES = ("surah", "juz30")
BOOTSTRAP_SEED = 20261226
_IDENTICAL_CONFIRMED = frozenset(
    {Outcome.PREMATURE_CONFIRMATION, Outcome.WRONG_COPY_CONFIRMATION, Outcome.OTHER_CONFIRMATION}
)
TARGETS = {
    "position_accuracy_85": "NOT_EVALUATED: validation clips, not a frozen test run (S6 §12)",
    "latency_p95_2_5s": "NOT_EVALUATED: offline audio-time scoring, not end-to-end latency",
}


class HeadlineError(ValueError):
    """Inputs that can't give a complete, trustworthy headline."""


# -- reading timelines -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Timelines:
    t1: Mapping[tuple[str, str], Mapping[str, object]]  # (mode, clip_id) -> row
    t3: Mapping[str, Mapping[str, object]]  # clip_id -> row
    sha256: str


def read_timelines(path: Path) -> Timelines:
    raw = Path(path).read_bytes()
    t1: dict[tuple[str, str], dict] = {}
    t3: dict[str, dict] = {}
    for n, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("test") == "T1":
            key = (row["mode"], row["clip_id"])
            if row["mode"] not in MODES or key in t1:
                raise HeadlineError(f"{path} line {n}: bad mode or repeated T1 row")
            t1[key] = row
        elif row.get("test") == "T3":
            if row["clip_id"] in t3:
                raise HeadlineError(f"{path} line {n}: repeated T3 row")
            t3[row["clip_id"]] = row
        else:
            raise HeadlineError(f"{path} line {n}: unknown test {row.get('test')!r}")
    return Timelines(t1, t3, hashlib.sha256(raw).hexdigest())


def decisions(row: Mapping[str, object]) -> tuple[TimedDecision, ...]:
    """The tracker's raw outputs in time order. No ``D-049`` substitution: that is clip-end only."""
    return tuple(
        TimedDecision(int(t), TrackingStatus(s), p)
        for t, s, p, *_ in row["timeline"]  # type: ignore[union-attr]
    )


# -- scoring -------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModeResult:
    mode: str
    clips: int
    summary: ScoringSummary
    points: tuple[PointOutcome, ...]
    pairs: tuple  # PairRow
    reciter_of: Mapping[str, object]


def _units(points: Iterable[PointOutcome], reciter_of, success) -> list[Unit]:
    return [Unit(reciter_of[p.clip_id], p.clip_id, bool(success(p))) for p in points]


def _intervals(units: list[Unit], data_kind: DataKind, resamples: int) -> dict[str, object]:
    out: dict[str, object] = {"units": len(units)}
    for scheme in ("units-within-reciter", "reciter-cluster"):
        ci = bootstrap_interval(
            units, scheme=scheme, seed=BOOTSTRAP_SEED, data_kind=data_kind, resamples=resamples
        )
        out[scheme] = (
            None
            if ci is None
            else {
                "low": ci.low,
                "high": ci.high,
                "resamples": ci.resamples,
                "seed": ci.seed,
                "groups": ci.groups,
                "distinct_group_resamples": ci.distinct_group_resamples,
                "note": ci.note,
            }
        )
    return out


def score_mode(
    mode: str,
    annotations: AnnotationSet,
    timelines: Timelines,
    *,
    expected_reciters: Mapping[str, object],
    passage_for: Callable[[int, str], object],
    classifier_for: Callable[[object], ScoringPointClassifier],
    data_kind: DataKind,
) -> ModeResult:
    points: list[PointOutcome] = []
    passages = {}
    missing = []
    for uid, track in sorted(annotations.references.items()):
        row = timelines.t1.get((mode, uid))
        if row is None:
            missing.append(uid)
            continue
        if row["reciter_id"] != expected_reciters[uid]:
            raise HeadlineError(f"{uid}: the timeline's reciter differs from the clip sheet")
        passage = passage_for(int(row["surah"]), mode)
        passages[uid] = passage
        points.extend(classifier_for(passage).classify_clip(track, decisions(row)))
    if missing:
        raise HeadlineError(
            f"{len(missing)} usable reference clip(s) have no {mode} timeline: {missing[:5]}"
        )
    pairs = []
    for pid in sorted({p.passage_id for p in passages.values()}):
        passage = next(p for p in passages.values() if p.passage_id == pid)
        rows = d027_table(
            [p for p in points if passages[p.clip_id].passage_id == pid], classifier_for(passage)
        )
        pairs += [r for r in rows if r.pair not in {x.pair for x in pairs}]
    summary = summarise(points, data_kind=data_kind, parameters=D045_SCORING_PARAMETERS)
    return ModeResult(
        mode, len(passages), summary, tuple(points), tuple(pairs), dict(expected_reciters)
    )


def off_passage(annotations: AnnotationSet, timelines: Timelines, expected_reciters, data_kind):
    """T3 for the usable reference clips, with ``score_off_passage``'s own rules."""
    outcomes, units = [], []
    for uid in sorted(annotations.references):
        row = timelines.t3.get(uid)
        if row is None:
            continue  # a clip without a safe negative passage (reported as skipped)
        record = SimpleNamespace(
            clip_id=uid,
            reciter_id=row["reciter_id"],
            timeline=[SimpleNamespace(status=TrackingStatus(s)) for _, s, *_ in row["timeline"]],
        )
        item = SimpleNamespace(segment_uid=uid, reciter_id=expected_reciters[uid])
        outcome = score_off_passage(record, item)  # type: ignore[arg-type]
        outcomes.append(outcome)
        units.append(
            Unit(expected_reciters[uid], uid, outcome is OffPassageOutcome.FALSE_CONFIRMATION)
        )
    skipped = len(annotations.references) - len(outcomes)
    return (
        summarise_off_passage(outcomes, data_kind=data_kind, skipped_without_negative=skipped),
        units,
    )


def _rate(n: int, d: int) -> float | None:
    return n / d if d else None


def mode_metrics(r: ModeResult, data_kind: DataKind, resamples: int) -> dict[str, object]:
    s = r.summary
    na = [p for p in r.points if p.category is Category.NON_AMBIGUOUS]
    confirmed = [p for p in na if p.outcome is Outcome.CORRECT or p.outcome in _CONFIRMED_WRONG]
    ident = [p for p in r.points if p.category is Category.IDENTICAL_AYAH]
    ident_conf = sum(p.outcome in _IDENTICAL_CONFIRMED for p in ident)
    wrong = sum(p.outcome in _CONFIRMED_WRONG for p in na)
    failed = sum(p.outcome is Outcome.FAILED for p in r.points)
    distance = position_distance_stats(list(s.position_errors))
    reciters = r.reciter_of
    by_reciter = (
        grouped_rate(
            _units(na, reciters, lambda p: p.outcome is Outcome.CORRECT), data_kind=data_kind
        )
        if na
        else None
    )
    counts = {c.value: {o.value: n for o, n in sorted(row.items())} for c, row in s.counts.items()}
    return {
        "clips": r.clips,
        "scoring_points": len(r.points),
        "non_ambiguous_scored": s.scored,
        "confirmed": s.confirmed,
        "headline_accuracy": s.accuracy,
        "coverage": s.coverage,
        "confirmed_only_accuracy": s.confirmed_only_accuracy,
        "uncertain_rate": s.uncertain_rate,
        "off_passage_rate": _rate(s._n(Category.NON_AMBIGUOUS, Outcome.REJECTED), s.scored),
        "no_speech_rate": _rate(s._n(Category.NON_AMBIGUOUS, Outcome.NO_SPEECH), s.scored),
        "within_1_accuracy_error_analysis": s.within_k_accuracy,
        "fcr_non_ambiguous": s.false_confirmation_rate,
        "fcr_overall": _rate(wrong + ident_conf, len(confirmed) + ident_conf),
        "failure_rate_all_points": _rate(failed, len(r.points)),
        "d027_violations": s.d027_violations,
        "counts": counts,
        "d027_pairs": {
            p.pair: {
                "counts": {o.value: n for o, n in sorted(p.counts.items())},
                "correct_abstention_rate": p.correct_abstention_rate,
                "violations": p.violations,
            }
            for p in r.pairs
        },
        "position_distance": {
            "confirmed": distance.confirmed,
            "mean_signed": distance.mean_signed,
            "median_abs": distance.median_abs,
            "p95_abs": distance.p95_abs,
            "max_abs": distance.max_abs,
        },
        "by_reciter": (
            None
            if by_reciter is None
            else {
                str(g.group): {"units": g.units, "accuracy": g.rate, "small_sample": g.small_sample}
                for g in by_reciter.groups
            }
        ),
        "intervals": {
            "headline_accuracy": _intervals(
                _units(na, reciters, lambda p: p.outcome is Outcome.CORRECT), data_kind, resamples
            ),
            "coverage": _intervals(
                _units(na, reciters, lambda p: p in confirmed), data_kind, resamples
            ),
            "uncertain_rate": _intervals(
                _units(na, reciters, lambda p: p.outcome is Outcome.ABSTAINED), data_kind, resamples
            ),
            "fcr_non_ambiguous": _intervals(
                _units(confirmed, reciters, lambda p: p.outcome in _CONFIRMED_WRONG),
                data_kind,
                resamples,
            ),
        },
    }


def limits_check(headline: Mapping, d027_total: int, t3_fcr: float | None, limits: FcrLimits):
    """Whether one configuration meets every ``D-045`` limit. Reported; never used to select."""
    fcr = headline["fcr_non_ambiguous"]
    checks = {
        "d027_zero": d027_total == 0,
        "fcr_within_epsilon": fcr is not None and fcr <= limits.epsilon,
        "t3_within_epsilon3": t3_fcr is not None and t3_fcr <= limits.epsilon3,
    }
    return {
        **checks,
        "meets_all_limits": all(checks.values()),
        "epsilon": limits.epsilon,
        "epsilon3": limits.epsilon3,
        "approval_ref": limits.approval_ref,
    }


def score_configuration(
    name: str,
    annotations: AnnotationSet,
    timelines: Timelines,
    *,
    expected_reciters: Mapping[str, object],
    passage_for: Callable[[int, str], object],
    classifier_for: Callable[[object], ScoringPointClassifier],
    data_kind: DataKind,
    resamples: int = 10_000,
    limits: FcrLimits = D045_FCR_LIMITS,
) -> dict[str, object]:
    if limits != D045_FCR_LIMITS:
        raise HeadlineError("the limits are D-045's (5% and 2%) and are never changed here")
    if not annotations.references:
        raise HeadlineError("no usable reference clips")
    modes = {
        m: score_mode(
            m,
            annotations,
            timelines,
            expected_reciters=expected_reciters,
            passage_for=passage_for,
            classifier_for=classifier_for,
            data_kind=data_kind,
        )
        for m in MODES
    }
    per_mode = {m: mode_metrics(r, data_kind, resamples) for m, r in modes.items()}
    t3, t3_units = off_passage(annotations, timelines, expected_reciters, data_kind)
    d027_total = sum(per_mode[m]["d027_violations"] for m in MODES)
    return {
        "config": name,
        "timelines_sha256": timelines.sha256,
        "headline_mode": HEADLINE_MODE,
        "modes": per_mode,
        "t3": {
            "negatives": t3.negatives,
            "skipped_without_negative": t3.skipped_without_negative,
            "false_confirmation_rate": t3.false_confirmation_rate,
            "counts": {o.value: n for o, n in sorted(t3.counts.items())},
            "interval": _intervals(t3_units, data_kind, resamples),
        },
        "d027_violations_both_modes": d027_total,
        "limits_check": limits_check(
            per_mode[HEADLINE_MODE], d027_total, t3.false_confirmation_rate, limits
        ),
    }


def build_report(
    annotations: AnnotationSet,
    results: Sequence[Mapping[str, object]],
    *,
    data_kind: DataKind,
    reference_path: str,
    run_id: str,
) -> dict[str, object]:
    names = [r["config"] for r in results]
    if len(set(names)) != len(names):
        raise HeadlineError("configuration names must be unique")
    return {
        "run_id": run_id,
        "label": (
            LABEL if data_kind is DataKind.VALIDATION else f"{data_kind.value}: logic check only"
        ),
        "data_kind": data_kind.value,
        "real_audio": data_kind is not DataKind.SYNTHETIC,
        "scoring_parameters": D045_SCORING_PARAMETERS.to_dict(),
        "parameters_ref": "D-045",
        "reference_file": reference_path,
        "reference_sha256": annotations.file_sha256,
        "protocol_version": annotations.protocol_version,
        "usable_clips": len(annotations.references),
        "flagged_excluded": {u: list(f) for u, f in sorted(annotations.flagged.items())},
        "repeat_in_clip": sorted(annotations.repeat_in_clip),
        "merged_boundaries": sum(len(v) for v in annotations.merged_boundaries.values()),
        "configurations": list(results),
        "selection": "NOT PERFORMED: this tool selects and applies nothing (S6 §11.2 is a separate decision)",
        "targets": TARGETS,
        "secondary_diagnostics": (
            "Clip-end figures (D-049, dataset reference) are in the validation run record; "
            "they are not compared with the 85% target and are not part of this headline."
        ),
    }


def _pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _ci(c) -> str:
    return "none (fewer than 30 units)" if c is None else f"{_pct(c['low'])}–{_pct(c['high'])}"


def report_markdown(report: Mapping[str, object]) -> str:
    out = [
        f"# E0 headline — {report['label']}",
        "",
        f"- Data kind: **{report['data_kind']}**. Reference: `{report['reference_file']}` "
        f"(SHA-256 `{report['reference_sha256']}`, {report['usable_clips']} usable clips; "
        f"{len(report['flagged_excluded'])} flagged and excluded).",
        f"- Scoring points: {report['scoring_parameters']} ({report['parameters_ref']}).",
        f"- Selection: {report['selection']}.",
        f"- 85% target: {report['targets']['position_accuracy_85']}.",
        f"- Latency target: {report['targets']['latency_p95_2_5s']}.",
        "",
    ]
    for cfg in report["configurations"]:
        h = cfg["modes"][HEADLINE_MODE]
        lc = cfg["limits_check"]
        out += [
            f"## Configuration `{cfg['config']}`",
            "",
            "| Measure (single-Surah mode, headline) | Value | Within-reciter 95% CI | Reciter-cluster 95% CI |",
            "|---|---|---|---|",
        ]
        for key, label in (
            ("headline_accuracy", "Chunk-level word-position accuracy"),
            ("coverage", "Coverage"),
            ("uncertain_rate", "Uncertain rate"),
            ("fcr_non_ambiguous", "FCR (non-ambiguous; ε check)"),
        ):
            iv = h["intervals"][key]
            out.append(
                f"| {label} | {_pct(h[key])} | {_ci(iv['units-within-reciter'])} | "
                f"{_ci(iv['reciter-cluster'])} |"
            )
        out += [
            "",
            f"- Confirmed-only accuracy {_pct(h['confirmed_only_accuracy'])} at coverage "
            f"{_pct(h['coverage'])}; overall FCR {_pct(h['fcr_overall'])}; failure rate "
            f"{_pct(h['failure_rate_all_points'])}.",
            f"- Outcomes: {h['counts']}.",
            f"- Juz 30 mode (secondary): accuracy {_pct(cfg['modes']['juz30']['headline_accuracy'])}, "
            f"coverage {_pct(cfg['modes']['juz30']['coverage'])}.",
            f"- D-027 violations, both modes: {cfg['d027_violations_both_modes']}.",
            f"- T3: {cfg['t3']['negatives']} negatives, FCR {_pct(cfg['t3']['false_confirmation_rate'])}.",
            f"- Limits check (reported only): D-027 = 0 {lc['d027_zero']}, FCR ≤ ε {lc['fcr_within_epsilon']}, "
            f"T3 ≤ ε₃ {lc['t3_within_epsilon3']}; meets all: **{lc['meets_all_limits']}**.",
            "",
        ]
    out.append(report["secondary_diagnostics"])
    return "\n".join(out) + "\n"


# -- rerun of a named candidate on the selected clips --------------------------------------------


def _parse_settings(items: Sequence[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise HeadlineError(f"setting {item!r} must be NAME=VALUE")
        out[key] = float(value)
    return out


def rerun_rows(
    runner,
    inputs_by_mode: Mapping[str, Sequence[object]],
    negatives: Sequence[object],
    *,
    passage_for: Callable[[int, str], object],
    negative_passage: Callable[[str], object],
    clip_for: Callable[[object, object], object],
    config: Mapping[str, object],
) -> list[dict[str, object]]:
    """Timeline rows (validation-run format) for one configuration over the given clips."""
    rows: list[dict[str, object]] = []
    by_uid = {}
    for mode, inputs in inputs_by_mode.items():
        records = runner.run([clip_for(c, passage_for(c.surah_number, mode)) for c in inputs])
        for c, r in zip(inputs, records, strict=True):
            by_uid[c.segment_uid] = c
            rows.append(
                {
                    "test": "T1",
                    "mode": mode,
                    "clip_id": r.clip_id,
                    "reciter_id": r.reciter_id,
                    "surah": c.surah_number,
                    "ayah": c.ayah_number,
                    "config": dict(config),
                    "timeline": [
                        [t.audio_end_ms, t.status.value, t.position, t.last_valid_position]
                        for t in r.timeline
                    ],
                }
            )
    records = runner.run(
        [
            clip_for(by_uid[n.segment_uid], negative_passage(n.negative_passage_id))
            for n in negatives
        ]
    )
    for n, r in zip(negatives, records, strict=True):
        rows.append(
            {
                "test": "T3",
                "clip_id": r.clip_id,
                "reciter_id": r.reciter_id,
                "negative_passage_id": n.negative_passage_id,
                "config": dict(config),
                "timeline": [
                    [t.audio_end_ms, t.status.value, t.position, t.last_valid_position]
                    for t in r.timeline
                ],
            }
        )
    return rows


def _rerun(args) -> Path:  # pragma: no cover - runs the model on real validation audio
    from ml.acoustic import e0_execute as ex  # noqa: PLC0415
    from ml.acoustic.e0_runner import E0Runner  # noqa: PLC0415
    from ml.acoustic.eval_inputs import PassageMode, build_t3_inputs  # noqa: PLC0415
    from ml.acoustic.posterior_aligner import PosteriorAlignerConfig  # noqa: PLC0415
    from ml.acoustic.run_guard import RunPurpose  # noqa: PLC0415
    from ml.tracking.word_tracker import TrackerConfig  # noqa: PLC0415

    tracker, aligner = _parse_settings(args.tracker), _parse_settings(args.aligner)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    wanted = {c["segment_uid"] for c in selection["clips"]}
    setup = ex._setup(RunPurpose.VALIDATION_DIAGNOSTIC, "validation")
    runner = E0Runner(
        setup.model,
        setup.mapping,
        data_kind=DataKind.VALIDATION,
        chunk_ms=ex.CHUNK_MS,
        aligner_config=PosteriorAlignerConfig(**aligner),
        tracker_config=TrackerConfig(**tracker),
        guard=setup.guard,
    )
    inputs = {
        m: [c for c in ex._t1(PassageMode(m), setup.catalog) if c.segment_uid in wanted]
        for m in MODES
    }
    for m, clips in inputs.items():
        if {c.segment_uid for c in clips} != wanted:
            raise HeadlineError(f"{m}: not every selected clip has a T1 input")
    negatives, _ = build_t3_inputs(inputs["surah"], catalog=setup.catalog)
    rows = rerun_rows(
        runner,
        inputs,
        negatives,
        passage_for=lambda s, m: setup.catalog.passage_for(s, PassageMode(m)),
        negative_passage=lambda pid: setup.catalog.surah_passage(int(pid.split(":")[0])),
        clip_for=lambda c, p: ex._clip(c, setup.readers[c.moshaf_id], p),
        config={"name": args.name, "tracker": tracker, "aligner": aligner},
    )
    path = (
        ex.REPORTS / f"e0-headline-rerun-{args.name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.clips.jsonl"
    )
    with path.open("x", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    from ml.acoustic import e0_execute as ex  # noqa: PLC0415
    from ml.acoustic.annotation import load_reference_file  # noqa: PLC0415
    from ml.acoustic.annotation_workflow import (  # noqa: PLC0415
        _add_rules,
        _rules,
        read_clip_sheets,
    )
    from ml.acoustic.eval_inputs import PassageCatalog, PassageMode  # noqa: PLC0415
    from ml.acoustic.run_guard import (  # noqa: PLC0415
        ClipAccessGuard,
        ClipAccessRefused,
        RunPurpose,
    )

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    base = ex.ROOT / "data" / "annotations" / "muaalem" / "8e3fe50e"
    parser = argparse.ArgumentParser(prog="python -m ml.acoustic.e0_headline")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score")
    p.add_argument("--reference", type=Path, default=base / "e0-validation-v1.jsonl")
    p.add_argument("--expected-reference-sha256", required=True)
    p.add_argument("--sheets", type=Path, default=base / "clip-sheets-v1.jsonl")
    p.add_argument("--config", action="append", required=True, help="NAME=clips.jsonl")
    p.add_argument("--resamples", type=int, default=10_000)
    _add_rules(p)
    p = sub.add_parser("rerun")
    p.add_argument("--name", required=True)
    p.add_argument("--tracker", action="append", default=[])
    p.add_argument("--aligner", action="append", default=[])
    p.add_argument("--selection", type=Path, default=base / "selection-v1.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "rerun":
            print(f"wrote {_rerun(args)}")
            return 0
        if (
            hashlib.sha256(args.reference.read_bytes()).hexdigest()
            != args.expected_reference_sha256
        ):
            raise HeadlineError("the reference file's SHA-256 is not the recorded one")
        sheets = read_clip_sheets(args.sheets)
        annotations = load_reference_file(
            args.reference,
            sheets,
            rules=_rules(args),
            guard=ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC),
        )
        catalog = PassageCatalog()
        classifier_for = ex._classifiers(catalog)
        results = []
        for item in args.config:
            name, sep, file = item.partition("=")
            if not sep:
                raise HeadlineError("--config must be NAME=FILE")
            results.append(
                score_configuration(
                    name,
                    annotations,
                    read_timelines(Path(file)),
                    expected_reciters={u: c.reciter_id for u, c in sheets.items()},
                    passage_for=lambda s, m: catalog.passage_for(s, PassageMode(m)),
                    classifier_for=classifier_for,
                    data_kind=DataKind.VALIDATION,
                    resamples=args.resamples,
                )
            )
        run_id = f"e0-headline-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        report = build_report(
            annotations,
            results,
            data_kind=DataKind.VALIDATION,
            reference_path=str(args.reference),
            run_id=run_id,
        )
        with (ex.REPORTS / f"{run_id}.json").open("x", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
        with (ex.REPORTS / f"{run_id}.md").open("x", encoding="utf-8") as fh:
            fh.write(report_markdown(report))
        print(report_markdown(report))
        return 0
    except (HeadlineError, AnnotationError, ClipAccessRefused) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
