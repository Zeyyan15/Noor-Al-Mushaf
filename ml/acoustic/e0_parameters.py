"""The approved S6 values for E0 (``D-045``) and the S6 §11.2 operating-point selection rule.

``D-045`` (user, 2026-12-26) fixed the values S6 left open:

- Q1a: a fixed 0.5-s audio-time grid from each clip's start (offset 0); points inside a
  ``PAUSE`` reference interval are unscored for position (``ScoringPointClassifier`` does that);
- Q1b: latency-free, ``PredictionTiming.AUDIO_TIME``; no decision yet means ``NO_SPEECH``;
- Q2: ε = 5% on non-ambiguous T1 scoring points, ε₃ = 2% on T3 off-passage negatives; if no
  configuration meets them, that is reported and the limits are **not** relaxed;
- Q15: near tolerance k = 1 word, in passage positions.

The classes in ``scoring_points`` keep **no defaults**: every caller passes these objects
explicitly. This module is the one place the approved values are written down, so a run record
can cite them and a test can check them against ``D-045``.

``select_operating_point`` applies the approved lexicographic rule (``D-040``, D-S6-4) to
**validation** results only: D-027 safety first, then the FCR limits, then the highest
chunk-level word-position accuracy, ties broken by coverage, then by end-to-end latency p95.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ml.acoustic.metrics import DataKind
from ml.acoustic.scoring_points import PredictionTiming, ScheduleSpec, ScoringParameters

D045_REF = "D-045"

D045_SCORING_PARAMETERS = ScoringParameters(
    schedule=ScheduleSpec.fixed_grid(interval_ms=500, offset_ms=0),
    prediction_timing=PredictionTiming.AUDIO_TIME,
    near_tolerance_words=1,
)

NO_CONFIGURATION_MEETS = "no configuration meets ε"


class SelectionError(ValueError):
    """Results that the S6 §11.2 rule can't be applied to."""


@dataclass(frozen=True, slots=True)
class FcrLimits:
    """ε (non-ambiguous T1 scoring points) and ε₃ (T3 off-passage negatives). No defaults."""

    epsilon: float
    epsilon3: float
    approval_ref: str

    def __post_init__(self) -> None:
        for name in ("epsilon", "epsilon3"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise SelectionError(f"{name} must be a number")
            if not 0 < value < 1:
                raise SelectionError(f"{name} must be strictly between 0 and 1")
        if not self.approval_ref or not self.approval_ref.strip():
            raise SelectionError("approval_ref is required")


D045_FCR_LIMITS = FcrLimits(epsilon=0.05, epsilon3=0.02, approval_ref=D045_REF)


@dataclass(frozen=True, slots=True)
class ConfigurationResult:
    """One tuning configuration's validation figures (from ``ScoringSummary`` and T3)."""

    config_id: str
    data_kind: DataKind
    d027_violations: int  # premature + wrong-copy confirmations (identical-Ayah clips, T2)
    fcr: float | None  # non-ambiguous T1 scoring points
    t3_fcr: float | None  # T3 off-passage negatives
    accuracy: float | None  # chunk-level word-position accuracy
    coverage: float | None
    latency_p95_s: float | None  # end-to-end; None if not measured (ranks last on ties)

    def __post_init__(self) -> None:
        if not self.config_id:
            raise SelectionError("config_id is required")
        if not isinstance(self.d027_violations, int) or self.d027_violations < 0:
            raise SelectionError("d027_violations must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SelectionOutcome:
    limits: FcrLimits
    chosen: ConfigurationResult | None  # None when nothing meets the rule
    meets_limits: bool
    discarded_d027: tuple[str, ...]
    failing_limits: tuple[str, ...]  # FCR above a limit, or not measurable
    lowest_fcr_fallback: ConfigurationResult | None  # reported, flagged NOT meeting ε
    statement: str

    def lines(self) -> list[str]:
        out = [
            f"limits ({self.limits.approval_ref}): ε = {self.limits.epsilon:.0%}, "
            f"ε₃ = {self.limits.epsilon3:.0%}; not relaxed after seeing results",
            f"discarded for D-027 violations: {len(self.discarded_d027)}",
            f"failing ε or ε₃ (or not measurable): {len(self.failing_limits)}",
            self.statement,
        ]
        if self.lowest_fcr_fallback is not None:
            out.append(
                f"lowest-FCR configuration, NOT meeting ε: {self.lowest_fcr_fallback.config_id}"
            )
        return out


def _within(value: float | None, limit: float) -> bool:
    return value is not None and not math.isnan(value) and value <= limit


def select_operating_point(
    results: Sequence[ConfigurationResult], *, limits: FcrLimits
) -> SelectionOutcome:
    """Apply S6 §11.2 to validation results. Never relaxes ``limits``."""
    if not isinstance(limits, FcrLimits):
        raise SelectionError("limits must be an FcrLimits")
    if not results:
        raise SelectionError("no configurations to select from")
    ids = [r.config_id for r in results]
    if len(set(ids)) != len(ids):
        raise SelectionError("config_id values must be unique")
    for r in results:
        if r.data_kind is not DataKind.VALIDATION:
            raise SelectionError(
                f"{r.config_id}: tuning uses VALIDATION results only (got {r.data_kind})"
            )

    safe = [r for r in results if r.d027_violations == 0]
    discarded = tuple(r.config_id for r in results if r.d027_violations)
    passing = [
        r for r in safe if _within(r.fcr, limits.epsilon) and _within(r.t3_fcr, limits.epsilon3)
    ]
    failing = tuple(r.config_id for r in safe if r not in passing)

    if passing:

        def key(r: ConfigurationResult) -> tuple[float, float, float]:
            return (
                -(r.accuracy if r.accuracy is not None else -1.0),
                -(r.coverage if r.coverage is not None else -1.0),
                r.latency_p95_s if r.latency_p95_s is not None else math.inf,
            )

        chosen = min(passing, key=key)
        return SelectionOutcome(
            limits,
            chosen,
            True,
            discarded,
            failing,
            None,
            f"chosen operating point: {chosen.config_id}",
        )

    measurable = [r for r in safe if r.fcr is not None and not math.isnan(r.fcr)]
    fallback = min(measurable, key=lambda r: (r.fcr, r.config_id)) if measurable else None
    return SelectionOutcome(
        limits, None, False, discarded, failing, fallback, NO_CONFIGURATION_MEETS
    )
