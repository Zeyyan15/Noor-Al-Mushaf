"""Phase 2 S4: evaluation metrics (``ml/acoustic/metrics.py``).

Hand-made predictions only. Includes one check that transcript quality and
position-tracking quality are reported separately and can disagree.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.acoustic.letter_units import BLANK, LETTERS_V1, SEPARATOR, text_units
from ml.acoustic.metrics import (
    DataKind,
    edit_counts,
    greedy_ctc_decode,
    position_tracking_quality,
    transcript_quality,
    unit_error_rate,
)
from ml.tests.posterior_script import FrameBuilder
from ml.tracking.vocabulary import TrackingStatus as PA

S = DataKind.SYNTHETIC
POS = PA.POSITION_AVAILABLE
UNC = PA.UNCERTAIN
OFF = PA.OFF_PASSAGE
WAIT = PA.WAITING


# -- edit distance ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "hyp", "subs", "dels", "ins"),
    [
        ("abc", "abc", 0, 0, 0),
        ("abc", "abd", 1, 0, 0),
        ("abc", "ab", 0, 1, 0),
        ("abc", "abcd", 0, 0, 1),
        ("", "ab", 0, 0, 2),
        ("ab", "", 0, 2, 0),
        ("kitten", "sitting", 2, 0, 1),
    ],
)
def test_edit_counts(ref, hyp, subs, dels, ins) -> None:
    counts = edit_counts(list(ref), list(hyp))
    assert (counts.substitutions, counts.deletions, counts.insertions) == (subs, dels, ins)
    assert counts.reference_length == len(ref)


def test_rate_is_none_for_an_empty_reference() -> None:
    assert edit_counts([], ["x"]).rate is None


# -- 1. unit recognition quality ----------------------------------------------------------------


def test_greedy_decode_collapses_repeats_and_drops_blanks() -> None:
    builder = FrameBuilder(frames_per_unit=3)
    rows = builder.blank(2) + builder.word("\u0628\u0633\u0645") + builder.blank(2)
    units = greedy_ctc_decode(np.vstack(rows), LETTERS_V1)
    assert units == ("\u0628", "\u0633", "\u0645", SEPARATOR)


def test_greedy_decode_keeps_a_doubled_letter_separated_by_a_blank() -> None:
    builder = FrameBuilder()
    rows = builder.units([LETTERS_V1.index("\u0644"), LETTERS_V1.index("\u0644")])
    assert greedy_ctc_decode(np.vstack(rows), LETTERS_V1) == ("\u0644", "\u0644")


def test_greedy_decode_checks_shape() -> None:
    with pytest.raises(ValueError):
        greedy_ctc_decode(np.zeros((3, 5)), LETTERS_V1)


def test_unit_error_rate_ignores_blanks_and_optionally_separators() -> None:
    ref = text_units("\u0628\u0633\u0645 \u0627\u0644\u0644\u0647")
    hyp = (BLANK,) + ref[:3] + ("\u0627", "\u0644", "\u0647")  # one deletion, no separator
    without = unit_error_rate(ref, hyp, data_kind=S)
    assert without.counts.deletions == 1
    assert without.unit_error_rate == pytest.approx(1 / 7)
    with_sep = unit_error_rate(ref, hyp, data_kind=S, include_separator=True)
    assert with_sep.counts.deletions == 2


# -- 2. transcript quality ------------------------------------------------------------------------


def test_transcript_quality_counts_words() -> None:
    ref = text_units(
        "\u0628\u0633\u0645 \u0627\u0644\u0644\u0647 \u0627\u0644\u0631\u062d\u0645\u0646"
    )
    hyp = text_units("\u0628\u0633\u0645 \u0627\u0644\u0644\u0627")
    report = transcript_quality(ref, hyp, data_kind=S)
    assert report.reference_words == 3
    assert report.word_counts.substitutions == 1
    assert report.word_counts.deletions == 1
    assert report.word_error_rate == pytest.approx(2 / 3)
    assert report.exact_word_accuracy == pytest.approx(1 / 3)


# -- 3-6. position tracking --------------------------------------------------------------------------


def test_perfect_tracking() -> None:
    decisions = [(POS, 0), (POS, 1), (POS, 2)]
    report = position_tracking_quality(decisions, [0, 1, 2], data_kind=S)
    assert report.accuracy == 1.0
    assert report.precision == 1.0
    assert report.false_confirmation_rate == 0.0
    assert report.uncertain_rate == 0.0
    assert report.coverage == 1.0
    assert report.word_coverage == 1.0
    assert report.mean_abs_error == 0.0


def test_uncertainty_is_never_counted_as_correct() -> None:
    decisions = [(POS, 0), (UNC, None), (UNC, None), (POS, 3)]
    report = position_tracking_quality(decisions, [0, 1, 2, 3], data_kind=S)
    assert report.correct == 2
    assert report.accuracy == pytest.approx(0.5)
    assert report.precision == 1.0
    assert report.uncertain_rate == pytest.approx(0.5)
    assert report.coverage == pytest.approx(0.5)


def test_an_all_uncertain_run_has_zero_accuracy_not_perfect_precision_by_default() -> None:
    report = position_tracking_quality([(UNC, None)] * 4, [0, 1, 2, 3], data_kind=S)
    assert report.accuracy == 0.0
    assert report.precision is None  # no confirmation to judge
    assert report.coverage == 0.0


def test_wrong_confirmations_give_signed_errors_and_false_confirmation_rate() -> None:
    decisions = [(POS, 2), (POS, 1), (POS, 10)]
    report = position_tracking_quality(decisions, [1, 1, 4], data_kind=S, tolerance_words=1)
    assert report.errors == (1, 0, 6)
    assert report.correct == 1
    assert report.within_tolerance == 2
    assert report.false_confirmation_rate == pytest.approx(2 / 3)
    assert report.mean_abs_error == pytest.approx(7 / 3)
    assert report.max_abs_error == 6
    assert report.mean_signed_error == pytest.approx(7 / 3)
    assert report.median_abs_error == 1.0
    assert report.p95_abs_error == pytest.approx(np.percentile([1, 0, 6], 95))


def test_unscored_references_are_counted_not_dropped() -> None:
    decisions = [(POS, 0), (POS, 1), (UNC, None)]
    report = position_tracking_quality(decisions, [None, 1, None], data_kind=S)
    assert report.unscored == 2
    assert report.scored == 1
    assert report.accuracy == 1.0


def test_failures_and_off_passage_are_reported_separately() -> None:
    decisions = [
        (POS, 0),
        (PA.PROCESSING_ERROR, None),
        (PA.INVALID_AUDIO, None),
        (OFF, None),
        (WAIT, None),
    ]
    report = position_tracking_quality(decisions, [0, 1, 1, 1, 1], data_kind=S)
    assert report.failures == 2
    assert report.failure_rate == pytest.approx(2 / 5)
    assert report.off_passage == 1
    assert report.off_passage_rate == pytest.approx(1 / 5)
    assert report.other == 1
    assert report.accuracy == pytest.approx(1 / 5)


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        position_tracking_quality([(POS, None)], [0], data_kind=S)
    with pytest.raises(ValueError):
        position_tracking_quality([(UNC, 3)], [0], data_kind=S)
    with pytest.raises(ValueError):
        position_tracking_quality([(POS, 0)], [0, 1], data_kind=S)
    with pytest.raises(ValueError):
        position_tracking_quality([(POS, 0)], [0], data_kind="SYNTHETIC")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        position_tracking_quality([("POSITION_AVAILABLE", 0)], [0], data_kind=S)  # type: ignore[list-item]


def test_empty_inputs_give_none_rates() -> None:
    report = position_tracking_quality([], [], data_kind=S)
    assert report.accuracy is None
    assert report.failure_rate is None
    assert report.mean_abs_error is None


def test_synthetic_summary_says_it_is_not_a_model_accuracy_result() -> None:
    report = position_tracking_quality([(POS, 0)], [0], data_kind=S)
    first = report.summary().splitlines()[0]
    assert "SYNTHETIC" in first and "not a measure of real model accuracy" in first


def test_transcript_quality_and_tracking_quality_can_disagree() -> None:
    """A perfect transcript says nothing about positions (design §5.4.3)."""
    ref = text_units("\u0628\u0633\u0645 \u0627\u0644\u0644\u0647")
    transcript = transcript_quality(ref, ref, data_kind=S)
    assert transcript.word_error_rate == 0.0
    # ...while the tracker confirmed the identical text at the wrong copy.
    tracking = position_tracking_quality([(POS, 40), (POS, 41)], [0, 1], data_kind=S)
    assert tracking.accuracy == 0.0
    assert tracking.false_confirmation_rate == 1.0
    assert not math.isclose(transcript.exact_word_accuracy or 0, tracking.accuracy or 0)
