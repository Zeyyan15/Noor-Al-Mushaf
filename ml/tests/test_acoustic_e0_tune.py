"""Provisional tuning helpers (``ml/acoustic/e0_tune.py``): SYNTHETIC checks only."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ml.acoustic import e0_tune as tune
from ml.acoustic.metrics import DataKind
from ml.acoustic.posterior_aligner import PosteriorAlignerConfig
from ml.tracking.word_tracker import TrackerConfig


def test_grid_is_valid_unique_and_contains_the_defaults():
    configs = tune.grid()
    ids = [c[0] for c in configs]
    assert len(ids) == len(set(ids)) == 24
    for _, tracker, aligner in configs:
        t = TrackerConfig(**tracker)
        PosteriorAlignerConfig(**aligner)
        assert t.jump_min_score >= t.min_score
        assert t.min_repeat_margin > t.min_margin  # D-027 stays stricter
    assert sum(tune.is_default(t, a) for _, t, a in configs) == 1


def test_precomputed_model_serves_only_the_requested_clip_once():
    info = SimpleNamespace(model_id="synthetic", frame_shift_ms=20.0)
    model = tune.PrecomputedModel(info, {"a": np.ones((2, 3)), "b": np.zeros((2, 3))})
    samples = tune._stand_in_samples(model, "b", 160)
    audio = samples()
    assert audio.shape == (160,) and not audio.any()
    assert model.log_probs(audio).sum() == 0
    with pytest.raises(RuntimeError, match="no clip"):
        model.log_probs(audio)  # never reuses a previous clip's output


def test_ranking_rows_become_validation_results_without_latency_claims():
    row = dict(config_id="c1", d027_violations=0, fcr=0.1, t3_fcr=0.01, accuracy=0.5, coverage=0.6)
    result = tune._result(row)
    assert result.data_kind is DataKind.VALIDATION and result.latency_p95_s is None
    assert "PROVISIONAL" in tune.PROVISIONAL and "D-050" in tune.PROVISIONAL


# -- selection fields (labelling fix) ---------------------------------------------------------


def cfg(config_id, *, fcr, t3=0.01, d027=0, accuracy=0.5, coverage=0.6):
    return tune.ConfigurationResult(
        config_id, DataKind.VALIDATION, d027, fcr, t3, accuracy, coverage, None
    )


def test_a_configuration_meeting_every_limit_is_recorded_as_selected():
    outcome = tune.select_operating_point(
        [cfg("loose", fcr=0.30), cfg("ok", fcr=0.04, accuracy=0.4)],
        limits=tune.D045_FCR_LIMITS,
    )
    fields = tune.selection_fields(outcome)
    assert fields == {
        "meets_limits": True,
        "selected": "ok",
        "lowest_fcr_fallback_not_meeting_limits": None,
    }
    assert tune.selection_lines(outcome) == ["selected operating point (meets every limit): **ok**"]


def test_without_an_eligible_configuration_selected_is_null_and_the_fallback_is_separate():
    outcome = tune.select_operating_point(
        [cfg("a", fcr=0.32), cfg("b", fcr=0.30), cfg("unsafe", fcr=0.01, d027=1)],
        limits=tune.D045_FCR_LIMITS,
    )
    fields = tune.selection_fields(outcome)
    assert fields["meets_limits"] is False
    assert fields["selected"] is None
    assert fields["lowest_fcr_fallback_not_meeting_limits"] == "b"  # D-027 violator excluded
    lines = tune.selection_lines(outcome)
    assert lines[0].startswith("selected: **none**")
    assert "NOT selected" in lines[1] and "b" in lines[1]


def test_t3_above_epsilon3_also_prevents_selection():
    outcome = tune.select_operating_point(
        [cfg("x", fcr=0.01, t3=0.03)], limits=tune.D045_FCR_LIMITS
    )
    assert tune.selection_fields(outcome)["selected"] is None


# -- set split ---------------------------------------------------------------------------------


def clips_for(reciter, ayahs):
    from ml.tests.test_acoustic_annotation import make_clip

    return [make_clip(reciter, a) for a in ayahs]


AYAHS = [f"78:{n}" for n in range(1, 21)]


def test_sets_are_disjoint_per_reciter_and_deterministic():
    ordinary = clips_for(4, AYAHS) + clips_for(12, AYAHS)
    a = tune.split_sets(ordinary, frozenset(), per_reciter=5, seed=7)
    b = tune.split_sets(list(reversed(ordinary)), frozenset(), per_reciter=5, seed=7)
    uids = {k: [c.segment_uid for c in v] for k, v in a.items()}
    assert uids == {k: [c.segment_uid for c in v] for k, v in b.items()}  # input order irrelevant
    assert len(uids["A"]) == len(uids["B"]) == 10
    assert not set(uids["A"]) & set(uids["B"])
    for name in "AB":
        assert sorted(c.reciter_id for c in a[name]) == [4] * 5 + [12] * 5


def test_held_out_and_identical_clips_are_refused_not_dropped():
    import dataclasses

    from ml.acoustic.eval_inputs import ExpectedOutcome

    ordinary = clips_for(4, AYAHS)
    with pytest.raises(ValueError, match="held out"):
        tune.split_sets(ordinary, frozenset({ordinary[3].segment_uid}), per_reciter=2, seed=1)
    identical = dataclasses.replace(
        ordinary[0], expected_outcome=ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH
    )
    with pytest.raises(ValueError, match="identical"):
        tune.split_sets([identical, *ordinary[1:]], frozenset(), per_reciter=2, seed=1)
    with pytest.raises(SystemExit, match="only"):
        tune.split_sets(ordinary, frozenset(), per_reciter=11, seed=1)


# -- L3 disabled candidate ------------------------------------------------------------------


def test_default_grid_is_unchanged_without_l3() -> None:
    from ml.acoustic.e0_tune import grid

    configs = grid()
    assert len(configs) == 24
    assert all("pause_ms" not in aligner for _, _, aligner in configs)


@pytest.mark.parametrize("approval", ["", "approved", "L2:D-1", "L3"])
def test_l3_grid_refuses_without_a_reference(approval: str) -> None:
    from ml.acoustic.e0_tune import CandidateRefusedError, grid

    with pytest.raises(CandidateRefusedError):
        grid(l3_approval=approval)


def test_l3_grid_adds_pause_ms_and_keeps_the_default() -> None:
    from ml.acoustic.e0_tune import grid, is_default

    configs = grid(l3_approval="L3:TEST-FIXTURE-ONLY")
    assert len(configs) == 48
    assert {a["pause_ms"] for _, _, a in configs} == {400, 250}
    assert sum(is_default(t, a) for _, t, a in configs) == 1


# -- L1/L2 grid (D-054) -------------------------------------------------------------------------


def test_lag_grid_needs_its_approval() -> None:
    from ml.acoustic.e0_tune import CandidateRefusedError, check_lag

    for bad in (None, "", "D-053", "L1"):
        with pytest.raises(CandidateRefusedError):
            check_lag(bad)
    assert check_lag("D-054") == "D-054"


def test_lag_grid_is_fixed_and_includes_the_defaults() -> None:
    import math

    from ml.acoustic.e0_tune import is_default, lag_grid

    configs = lag_grid()
    assert len(configs) == 24
    assert len({c for c, _, _ in configs}) == 24
    assert sum(is_default(t, a) for _, t, a in configs) == 1
    l1_values = {a.get("provisional_complete_logprob") for _, _, a in configs}
    assert l1_values == {None, math.log(0.9), math.log(0.7)}
    for _, tracker, _ in configs:
        assert tracker.get("normalised_min_mean") in (None, 0.8)
        assert "min_repeat_margin" not in tracker  # D-027 margin stays at its default


def test_lag_and_l3_grids_cannot_be_combined() -> None:
    from ml.acoustic.e0_tune import main

    with pytest.raises(SystemExit):
        main(["--lag-approval", "D-054", "--l3-approval", "L3:D-053"])
