"""D-045 values and the S6 §11.2 selection rule (``ml/acoustic/e0_parameters.py``).

SYNTHETIC references, decisions and configuration figures only: these check that the approved
values are the ones in ``D-045`` and that the selection rule is applied as approved. They say
nothing about any model's accuracy.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from pathlib import Path

import pytest

from ml.acoustic import scoring_points
from ml.acoustic.e0_parameters import (
    D045_FCR_LIMITS,
    D045_REF,
    D045_SCORING_PARAMETERS,
    NO_CONFIGURATION_MEETS,
    ConfigurationResult,
    FcrLimits,
    SelectionError,
    select_operating_point,
)
from ml.acoustic.metrics import DataKind
from ml.acoustic.scoring_points import (
    Category,
    Outcome,
    PredictionTiming,
    ReferenceInterval,
    ReferenceTrack,
    ScheduleKind,
    ScoringParameters,
    ScoringPointClassifier,
    TimedDecision,
)
from ml.tests.tracking_script import passage
from ml.tracking.vocabulary import TrackingStatus as S

FATIHA = passage(1, 1, 1, 7)
REPO = Path(__file__).resolve().parents[2]


# -- the approved values -------------------------------------------------------------------------


def test_scoring_parameters_are_the_d045_values():
    p = D045_SCORING_PARAMETERS
    assert p.schedule.kind is ScheduleKind.FIXED_GRID
    assert (p.schedule.interval_ms, p.schedule.offset_ms) == (500, 0)  # Q1a
    assert p.prediction_timing is PredictionTiming.AUDIO_TIME  # Q1b
    assert p.near_tolerance_words == 1  # Q15
    assert p.to_dict() == {
        "schedule": {"kind": "FIXED_GRID", "interval_ms": 500, "offset_ms": 0},
        "prediction_timing": "AUDIO_TIME",
        "near_tolerance_words": 1,
    }


def test_fcr_limits_are_the_d045_values():
    assert (D045_FCR_LIMITS.epsilon, D045_FCR_LIMITS.epsilon3) == (0.05, 0.02)  # Q2
    assert D045_FCR_LIMITS.approval_ref == D045_REF == "D-045"


def test_d045_is_recorded_as_approved_in_the_decision_log():
    text = (REPO / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| 2026-12-26 | D-045 |"))
    for fragment in ("0.5-s audio-time grid", "latency-free", "ε = 5%", "ε₃ = 2%", "k = 1 word"):
        assert fragment in row
    assert row.rstrip().endswith("| Approved (user, 2026-12-26) |")


@pytest.mark.parametrize("cls", [ScoringParameters, FcrLimits])
def test_no_field_has_a_hidden_default(cls):
    assert all(f.default is dataclasses.MISSING for f in dataclasses.fields(cls))
    assert all(f.default_factory is dataclasses.MISSING for f in dataclasses.fields(cls))


def test_schedule_and_classifier_constructors_take_no_defaults():
    sig = inspect.signature(scoring_points.ScheduleSpec.fixed_grid)
    assert all(p.default is inspect.Parameter.empty for p in sig.parameters.values())
    sig = inspect.signature(ScoringPointClassifier.__init__)
    assert sig.parameters["parameters"].default is inspect.Parameter.empty
    sig = inspect.signature(select_operating_point)
    assert sig.parameters["limits"].default is inspect.Parameter.empty


@pytest.mark.parametrize(
    "eps,eps3", [(0, 0.02), (0.05, 1), (-0.1, 0.02), (True, 0.02), ("5%", 0.02)]
)
def test_fcr_limits_are_checked(eps, eps3):
    with pytest.raises(SelectionError):
        FcrLimits(epsilon=eps, epsilon3=eps3, approval_ref="D-045")


def test_fcr_limits_need_an_approval_reference():
    with pytest.raises(SelectionError, match="approval_ref"):
        FcrLimits(epsilon=0.05, epsilon3=0.02, approval_ref=" ")


# -- the D-045 rules in the classifier (synthetic) ------------------------------------------------


def _track() -> ReferenceTrack:
    # 0-400 PAUSE, then words 1:1:1 .. 1:1:4 of 500 ms each, then PAUSE to 3000 ms.
    words = [w.word_id for w in FATIHA.words[:4]]
    intervals = [ReferenceInterval(0, 400, "PAUSE")]
    t = 400
    for w in words:
        intervals.append(ReferenceInterval(t, t + 500, w))
        t += 500
    intervals.append(ReferenceInterval(t, 3000, "PAUSE"))
    return ReferenceTrack("synthetic-clip", 3000, tuple(intervals))


def test_grid_starts_at_clip_start_every_half_second():
    assert D045_SCORING_PARAMETERS.schedule.times_ms(_track()) == (0, 500, 1000, 1500, 2000, 2500)


def test_pause_points_are_unscored_and_no_decision_is_no_speech():
    classifier = ScoringPointClassifier(
        FATIHA, parameters=D045_SCORING_PARAMETERS, unscored_positions=()
    )
    decisions = (
        TimedDecision(1000, S.POSITION_AVAILABLE, 1),  # applies from t = 1000 (latency-free)
        TimedDecision(1500, S.POSITION_AVAILABLE, 3),  # 1500 is word index 2: one word ahead
        TimedDecision(2000, S.POSITION_AVAILABLE, 0),  # 2000 is word index 3: three words back
    )
    points = classifier.classify_clip(_track(), decisions)
    got = [(p.time_ms, p.category, p.outcome) for p in points]
    assert got == [
        (0, Category.UNSCORED, Outcome.UNSCORED_PAUSE),
        (500, Category.NON_AMBIGUOUS, Outcome.NO_SPEECH),  # no decision yet
        (1000, Category.NON_AMBIGUOUS, Outcome.CORRECT),
        (1500, Category.NON_AMBIGUOUS, Outcome.NEAR),  # k = 1
        (2000, Category.NON_AMBIGUOUS, Outcome.WRONG),
        (2500, Category.UNSCORED, Outcome.UNSCORED_PAUSE),
    ]


# -- S6 §11.2 selection (synthetic figures) -------------------------------------------------------


def cfg(
    config_id, *, d027=0, fcr=0.03, t3=0.01, acc=0.8, cov=0.9, p95=1.0, kind=DataKind.VALIDATION
):
    return ConfigurationResult(config_id, kind, d027, fcr, t3, acc, cov, p95)


def test_highest_accuracy_among_safe_configurations_within_limits_is_chosen():
    out = select_operating_point(
        [
            cfg("a", acc=0.70),
            cfg("b", acc=0.90, d027=1),  # discarded: D-027 first
            cfg("c", acc=0.88, fcr=0.06),  # above ε
            cfg("d", acc=0.82, t3=0.03),  # above ε₃
            cfg("e", acc=0.81),
        ],
        limits=D045_FCR_LIMITS,
    )
    assert out.meets_limits and out.chosen.config_id == "e"
    assert out.discarded_d027 == ("b",)
    assert set(out.failing_limits) == {"c", "d"}


def test_limits_are_inclusive():
    out = select_operating_point([cfg("x", fcr=0.05, t3=0.02)], limits=D045_FCR_LIMITS)
    assert out.chosen.config_id == "x"


def test_ties_go_to_coverage_then_lower_latency():
    out = select_operating_point(
        [cfg("a", cov=0.90, p95=1.0), cfg("b", cov=0.95, p95=2.0), cfg("c", cov=0.95, p95=1.5)],
        limits=D045_FCR_LIMITS,
    )
    assert out.chosen.config_id == "c"


def test_nothing_meeting_the_limits_is_reported_not_relaxed():
    out = select_operating_point(
        [cfg("a", fcr=0.20), cfg("b", fcr=0.09), cfg("c", fcr=0.01, d027=2)],
        limits=D045_FCR_LIMITS,
    )
    assert out.chosen is None and not out.meets_limits
    assert out.statement == NO_CONFIGURATION_MEETS
    assert out.lowest_fcr_fallback.config_id == "b"  # the D-027 violator is never the fallback
    assert any("NOT meeting ε" in line for line in out.lines())
    assert out.limits is D045_FCR_LIMITS


@pytest.mark.parametrize("missing", [{"fcr": None}, {"t3": None}, {"fcr": math.nan}])
def test_unmeasurable_fcr_never_passes(missing):
    out = select_operating_point([cfg("a", **missing)], limits=D045_FCR_LIMITS)
    assert out.chosen is None and out.failing_limits == ("a",)


@pytest.mark.parametrize("kind", [DataKind.SYNTHETIC, DataKind.TEST, None])
def test_only_validation_results_can_be_tuned_on(kind):
    with pytest.raises(SelectionError, match="VALIDATION"):
        select_operating_point([cfg("a", kind=kind)], limits=D045_FCR_LIMITS)


def test_duplicate_or_empty_inputs_are_refused():
    with pytest.raises(SelectionError):
        select_operating_point([], limits=D045_FCR_LIMITS)
    with pytest.raises(SelectionError):
        select_operating_point([cfg("a"), cfg("a")], limits=D045_FCR_LIMITS)
