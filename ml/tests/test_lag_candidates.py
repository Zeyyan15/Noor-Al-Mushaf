"""L1 and L2 lag candidates (``D-054``): opt-in settings of the S3 aligner and A4 tracker.

Synthetic frame posteriors only (``ml/tests/posterior_script.py``). These tests check
that the defaults are unchanged, that each setting does what it says, and that the
``D-027`` identical-Ayah policy still holds for all six pairs with both settings on.
They say nothing about real-model accuracy.
"""

from __future__ import annotations

import math

import pytest

from ml.acoustic.posterior_aligner import PosteriorAlignerConfig
from ml.tests.posterior_script import PosteriorRun
from ml.tests.test_acoustic_posterior_d027 import (
    ALL_COPIES,
    _assert_wrong_copy_never_confirmed,
    _confirmed_in,
    _copies,
    _previous,
    _resolving,
)
from ml.tests.tracking_script import ayah_positions, passage
from ml.tracking.contracts import AlignmentCandidate, AlignmentHypotheses, ContractViolation
from ml.tracking.vocabulary import (
    AudioActivity,
    EvidenceKind,
    TrackingStatus,
    UncertaintyReason,
)
from ml.tracking.word_tracker import PassageWordTracker, TrackerConfig

L1 = PosteriorAlignerConfig(provisional_complete_logprob=math.log(0.85))
L2 = TrackerConfig(normalised_min_mean=0.8, normalised_min_score=0.8)


@pytest.fixture(scope="module")
def fatiha():
    return passage(1, 1, 1, 7)


@pytest.fixture(scope="module")
def juz30():
    return passage(78, 1, 114, 6)


# -- defaults unchanged ---------------------------------------------------------------------


def test_both_settings_are_off_by_default() -> None:
    assert PosteriorAlignerConfig().provisional_complete_logprob is None
    assert TrackerConfig().normalised_min_mean is None


@pytest.mark.parametrize("value", [0.1, math.inf, math.nan])
def test_l1_rejects_values_that_are_not_log_probabilities(value) -> None:
    with pytest.raises(ContractViolation, match="provisional_complete_logprob"):
        PosteriorAlignerConfig(provisional_complete_logprob=value)


@pytest.mark.parametrize(("mean", "score"), [(0.0, 1.0), (1.5, 1.0), (0.8, 0.0), (0.8, 2.5)])
def test_l2_rejects_out_of_range_values(mean, score) -> None:
    with pytest.raises(ContractViolation, match="normalised_min"):
        TrackerConfig(normalised_min_mean=mean, normalised_min_score=score)


# -- L1: provisional completion ---------------------------------------------------------------


def test_l1_completes_a_strong_word_without_waiting(fatiha) -> None:
    default = PosteriorRun(fatiha)
    default.say([0])
    assert default.hypotheses[-1].candidates == ()
    run = PosteriorRun(fatiha, aligner_config=L1)
    run.say([0])
    assert run.hypotheses[-1].candidates
    assert run.hypotheses[-1].candidates[0].end_position == 0


def test_l1_does_not_complete_a_weak_word(fatiha) -> None:
    run = PosteriorRun(fatiha, aligner_config=L1)
    run.say([0], peak=0.6)
    assert run.hypotheses[-1].candidates == ()
    assert run.last.status is TrackingStatus.WAITING


def test_l1_confirms_the_last_word_without_a_pause(fatiha) -> None:
    last = fatiha.total_words - 1
    default = PosteriorRun(fatiha)
    default.say(range(fatiha.total_words))
    assert last not in default.confirmed_positions()
    run = PosteriorRun(fatiha, aligner_config=L1)
    run.say(range(fatiha.total_words))
    assert run.last.status is TrackingStatus.POSITION_AVAILABLE
    assert run.last.position == last
    confirmed = run.confirmed_positions()
    assert confirmed == sorted(confirmed)


# -- L2: evidence-normalised confirmation -----------------------------------------------------


def test_l2_confirms_a_strong_first_word(fatiha) -> None:
    default = PosteriorRun(fatiha)
    default.say([0])
    default.silence()
    assert default.last.uncertainty_reason is UncertaintyReason.LOW_CONFIDENCE
    run = PosteriorRun(fatiha, tracker_config=L2)
    run.say([0])
    decision = run.silence()
    assert decision.status is TrackingStatus.POSITION_AVAILABLE
    assert decision.position == 0
    assert decision.word_id == fatiha.position_to_word_id[0]


def test_l2_does_not_confirm_a_weak_word(fatiha) -> None:
    # Credit falls only when the path's letter is not the frame's best unit: a word
    # with two of its three letters substituted (بشك for بسم) is a poor match.
    run = PosteriorRun(fatiha, tracker_config=L2)
    run.say_texts(["\u0628\u0634\u0643"])
    decision = run.silence()
    assert decision.status is not TrackingStatus.POSITION_AVAILABLE
    assert decision.last_valid_position is None


def _hypotheses(
    candidate: AlignmentCandidate,
    margin: float | None = None,
    rival: AlignmentCandidate | None = None,
) -> AlignmentHypotheses:
    return AlignmentHypotheses(
        sequence_number=1,
        candidates=(candidate,) if rival is None else (candidate, rival),
        margin_to_runner_up=margin,
        audio_activity=AudioActivity.SPEECH,
        off_passage_score=0.0,
        aligner=PassageWordTracker().component,
    )


def test_l2_never_relaxes_the_skip_threshold(fatiha) -> None:
    session = PassageWordTracker(L2).start(fatiha)
    skip = AlignmentCandidate(
        end_position=2,
        score=1.9,
        covered_positions=(0, 2),
        skipped_positions=(1,),
        evidence=frozenset({EvidenceKind.SKIP}),
    )
    decision = session.update(_hypotheses(skip))
    assert decision.status is TrackingStatus.UNCERTAIN
    assert decision.uncertainty_reason is UncertaintyReason.LOW_CONFIDENCE


def test_l2_keeps_the_margin_rule(fatiha) -> None:
    session = PassageWordTracker(L2).start(fatiha)
    one = AlignmentCandidate(
        end_position=0, score=1.0, covered_positions=(0,), evidence=frozenset()
    )
    rival = AlignmentCandidate(
        end_position=1, score=0.8, covered_positions=(1,), evidence=frozenset()
    )
    decision = session.update(_hypotheses(one, margin=0.2, rival=rival))
    assert decision.uncertainty_reason is UncertaintyReason.LOW_MARGIN


# -- D-027 with both settings on ----------------------------------------------------------------


def _both(p):
    return PosteriorRun(p, aligner_config=L1, tracker_config=L2)


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_isolated_copy_never_confirmed_with_l1_l2(juz30, copy, pair) -> None:
    run = _both(juz30)
    run.say_ayahs(copy)
    run.silence()
    for positions in _copies(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    # With L1 a word completes while heard, so the trailing silence completes nothing
    # new (WAITING); either way no position is shown and nothing is retained.
    assert all(d.status is not TrackingStatus.POSITION_AVAILABLE for d in run.decisions)
    assert run.last.position is None
    assert run.last.last_valid_position is None
    reasons = {d.uncertainty_reason for d in run.decisions if d.status is TrackingStatus.UNCERTAIN}
    assert UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED in reasons


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_pause_delimited_copy_waits_with_l1_l2(juz30, copy, pair) -> None:
    run = _both(juz30)
    run.say_ayahs(*_previous(juz30, copy))
    copy_decisions = run.say_ayahs(copy)
    run.silence()
    copy_decisions.append(run.last)
    copy_positions = set().union(*_copies(juz30, pair).values())
    for d in copy_decisions:
        assert d.position not in copy_positions
        assert d.last_valid_position not in copy_positions
    resolving = _resolving(juz30, copy)
    run.say_ayahs(*resolving)
    run.silence()
    assert run.last.last_valid_position == ayah_positions(juz30, resolving[-1])[-1]
    _assert_wrong_copy_never_confirmed(run, copy, pair)
