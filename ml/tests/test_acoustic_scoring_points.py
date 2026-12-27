"""E0-1: scoring-point outcome classification (``ml/acoustic/scoring_points.py``).

SYNTHETIC references and decisions only. These check the S6 §2.1 / §4.1 class rules and the
D-040 rates; they say nothing about any model's accuracy. Parameter values used here (grid
sizes, k) are test inputs, not proposals or decisions (S6 Q1a, Q1b, Q15 stay open).
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from ml.acoustic.e0_runner import E0Clip, E0Runner
from ml.acoustic.letter_units import word_units
from ml.acoustic.metrics import DataKind
from ml.acoustic.scoring_points import (
    Category,
    Outcome,
    PointOutcome,
    PredictionTiming,
    ReferenceInterval,
    ReferenceTrack,
    ScheduleSpec,
    ScoringError,
    ScoringParameters,
    ScoringPointClassifier,
    TimedDecision,
    decisions_from_timeline,
    summarise,
)
from ml.tests.test_acoustic_e0_runner import MAPPING, ScriptedModel, fatiha_frames
from ml.tests.tracking_script import passage
from ml.tracking.vocabulary import TrackingStatus as S

FATIHA = passage(1, 1, 1, 7)
JUZ30 = passage(78, 1, 114, 6)
D027_PAIRS = [
    ("83:9", "83:20"),
    ("83:23", "83:35"),
    ("84:2", "84:5"),
    ("109:3", "109:5"),
    ("79:33", "80:32"),
    ("82:13", "83:22"),
]


def params(k: int | None = None, timing: PredictionTiming = PredictionTiming.AUDIO_TIME):
    return ScoringParameters(
        schedule=ScheduleSpec.fixed_grid(interval_ms=100, offset_ms=50),
        prediction_timing=timing,
        near_tolerance_words=k,
    )


def track(clip_id: str, labels: list[str], step: int = 100) -> ReferenceTrack:
    intervals = tuple(
        ReferenceInterval(i * step, (i + 1) * step, label) for i, label in enumerate(labels)
    )
    return ReferenceTrack(clip_id, step * len(labels), intervals)


def pos(p, word_id: str) -> int:
    return next(w.passage_word_index for w in p.words if w.word_id == word_id)


def ayah_positions(p, ayah_id: str) -> list[int]:
    return [w.passage_word_index for w in p.words if w.ayah_id == ayah_id]


def one(classifier, labels, decision: TimedDecision | None, t: int = 50) -> PointOutcome:
    decisions = [decision] if decision else []
    return classifier.classify_point(track("c", labels), decisions, t)


def confirm(position: int, at: int = 0, **kw) -> TimedDecision:
    return TimedDecision(at, S.POSITION_AVAILABLE, position, **kw)


def status(s: S, at: int = 0, **kw) -> TimedDecision:
    return TimedDecision(at, s, None, **kw)


# -- inputs ------------------------------------------------------------------------------------


def test_no_open_value_has_a_default():
    for fn in (ScheduleSpec.fixed_grid, ScoringParameters):
        sig = inspect.signature(fn)
        assert all(
            p.default is inspect.Parameter.empty for p in sig.parameters.values() if p.name != "cls"
        ), fn
    with pytest.raises(TypeError):
        ScoringParameters(  # type: ignore[call-arg]
            schedule=ScheduleSpec.word_midpoints(), prediction_timing=PredictionTiming.AUDIO_TIME
        )
    with pytest.raises(TypeError):
        ScoringPointClassifier(FATIHA, parameters=params())  # type: ignore[call-arg]


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_near_tolerance_must_be_none_or_a_positive_integer(k):
    with pytest.raises(ScoringError):
        params(k)  # type: ignore[arg-type]


def test_reference_track_must_cover_the_clip_without_gaps():
    ok = track("c", ["1:1:1", "PAUSE"])
    assert ok.label_at(0) == "1:1:1" and ok.label_at(199) == "PAUSE"
    with pytest.raises(ScoringError):
        ok.label_at(200)
    for intervals, duration in (
        ((ReferenceInterval(10, 100, "x"),), 100),  # does not start at 0
        ((ReferenceInterval(0, 50, "x"), ReferenceInterval(60, 100, "y")), 100),  # gap
        ((ReferenceInterval(0, 60, "x"), ReferenceInterval(50, 100, "y")), 100),  # overlap
        ((ReferenceInterval(0, 90, "x"),), 100),  # ends early
        ((ReferenceInterval(0, 0, "x"), ReferenceInterval(0, 100, "y")), 100),  # zero length
    ):
        with pytest.raises(ScoringError):
            ReferenceTrack("c", duration, intervals)


def test_schedules():
    t = track("c", ["PAUSE", "1:1:1", "1:1:2", "PAUSE"], step=250)
    assert ScheduleSpec.fixed_grid(interval_ms=500, offset_ms=0).times_ms(t) == (0, 500)
    assert ScheduleSpec.fixed_grid(interval_ms=300, offset_ms=100).times_ms(t) == (100, 400, 700)
    assert ScheduleSpec.word_midpoints().times_ms(t) == (374, 624)
    for bad in ({"interval_ms": 0, "offset_ms": 0}, {"interval_ms": 10, "offset_ms": -1}):
        with pytest.raises(ScoringError):
            ScheduleSpec.fixed_grid(**bad)


def test_decisions_must_be_consistent_and_ordered():
    with pytest.raises(ScoringError):
        TimedDecision(0, S.POSITION_AVAILABLE, None)
    with pytest.raises(ScoringError):
        TimedDecision(0, S.UNCERTAIN, 3)
    c = ScoringPointClassifier(FATIHA, parameters=params(), unscored_positions=())
    with pytest.raises(ScoringError, match="time order"):
        c.classify_point(track("c", ["1:1:1"] * 3), [confirm(0, 100), confirm(0, 50)], 250)


# -- which decision applies (Q1b alternatives, both implemented) -------------------------------


def test_audio_time_uses_the_latest_decision_whose_audio_ends_by_the_point():
    c = ScoringPointClassifier(FATIHA, parameters=params(), unscored_positions=())
    ref = track("c", ["1:1:1"] * 6)
    decisions = [status(S.UNCERTAIN, 100), confirm(0, 300)]
    assert c.classify_point(ref, decisions, 50).outcome is Outcome.NO_SPEECH  # none yet: WAITING
    assert c.classify_point(ref, decisions, 100).outcome is Outcome.ABSTAINED
    assert c.classify_point(ref, decisions, 299).outcome is Outcome.ABSTAINED
    assert c.classify_point(ref, decisions, 300).outcome is Outcome.CORRECT


def test_display_time_uses_display_times_and_needs_them():
    c = ScoringPointClassifier(
        FATIHA, parameters=params(timing=PredictionTiming.DISPLAY_TIME), unscored_positions=()
    )
    ref = track("c", ["1:1:1"] * 6)
    decisions = [confirm(0, 100, display_ms=450)]
    assert c.classify_point(ref, decisions, 300).outcome is Outcome.NO_SPEECH
    assert c.classify_point(ref, decisions, 450).outcome is Outcome.CORRECT
    with pytest.raises(ScoringError, match="display_ms"):
        c.classify_point(ref, [confirm(0, 100)], 300)


# -- non-ambiguous classes (S6 §2.1) -----------------------------------------------------------


def test_ordinary_status_classes():
    c = ScoringPointClassifier(FATIHA, parameters=params(1), unscored_positions=())
    ref = ["1:2:2"]
    r = pos(FATIHA, "1:2:2")
    expected = {
        S.UNCERTAIN: Outcome.ABSTAINED,
        S.OFF_PASSAGE: Outcome.REJECTED,
        S.WAITING: Outcome.NO_SPEECH,
        S.PAUSED: Outcome.NO_SPEECH,
        S.INVALID_AUDIO: Outcome.FAILED,
        S.PROCESSING_ERROR: Outcome.FAILED,
    }
    for s, outcome in expected.items():
        point = one(c, ref, status(s))
        assert point.outcome is outcome and point.category is Category.NON_AMBIGUOUS
        assert point.position_error is None
    assert one(c, ref, confirm(r)).outcome is Outcome.CORRECT
    assert one(c, ref, confirm(r + 1)).outcome is Outcome.NEAR
    assert one(c, ref, confirm(r - 1)).outcome is Outcome.NEAR
    wrong = one(c, ref, confirm(r + 3))
    assert wrong.outcome is Outcome.WRONG and wrong.position_error == 3


def test_without_k_near_and_wrong_are_not_split():
    c = ScoringPointClassifier(FATIHA, parameters=params(None), unscored_positions=())
    r = pos(FATIHA, "1:2:2")
    for delta in (1, -1, 3, 10):
        assert one(c, ["1:2:2"], confirm(r + delta)).outcome is Outcome.CONFIRMED_NOT_EXACT
    assert one(c, ["1:2:2"], confirm(r)).outcome is Outcome.CORRECT


def test_pause_and_unscored_words_are_unscored_and_unknown_words_refused():
    c = ScoringPointClassifier(FATIHA, parameters=params(), unscored_positions={0})
    assert one(c, ["PAUSE"], confirm(3)).outcome is Outcome.UNSCORED_PAUSE
    unvoiced = one(c, ["1:1:1"], confirm(0))
    assert unvoiced.outcome is Outcome.UNSCORED_WORD and unvoiced.category is Category.UNSCORED
    with pytest.raises(ScoringError, match="not in the passage"):
        one(c, ["2:1:1"], confirm(0))


# -- identical Ayahs (S6 §4.1, D-027) ----------------------------------------------------------


def test_identical_ayah_classes_in_surah_109():
    p = passage(109, 1, 109, 6)
    c = ScoringPointClassifier(p, parameters=params(1), unscored_positions=())
    a, b = ayah_positions(p, "109:3"), ayah_positions(p, "109:5")
    ref = ["109:3:2"]

    def outcome(decision):
        point = one(c, ref, decision)
        assert point.category is Category.IDENTICAL_AYAH
        return point.outcome

    assert outcome(status(S.UNCERTAIN)) is Outcome.CORRECT_ABSTENTION
    both = (a[1], b[1])
    assert outcome(status(S.UNCERTAIN, candidate_positions=both)) is Outcome.CORRECT_ABSTENTION
    assert (
        outcome(status(S.UNCERTAIN, candidate_positions=(a[1],)))
        is Outcome.CORRECT_ABSTENTION_INCOMPLETE
    )
    assert outcome(confirm(a[1])) is Outcome.PREMATURE_CONFIRMATION  # right copy, no evidence
    assert outcome(confirm(a[4])) is Outcome.PREMATURE_CONFIRMATION
    assert outcome(confirm(b[1])) is Outcome.WRONG_COPY_CONFIRMATION
    assert outcome(confirm(pos(p, "109:1:1"))) is Outcome.OTHER_CONFIRMATION
    assert outcome(status(S.OFF_PASSAGE)) is Outcome.REJECTED
    assert outcome(status(S.WAITING)) is Outcome.NO_SPEECH
    assert outcome(status(S.PROCESSING_ERROR)) is Outcome.FAILED


@pytest.mark.parametrize("first,second", D027_PAIRS)
def test_all_six_d027_pairs_in_juz30(first, second):
    c = ScoringPointClassifier(JUZ30, parameters=params(1), unscored_positions=())
    a, b = ayah_positions(JUZ30, first), ayah_positions(JUZ30, second)
    for ref_copy, other in ((a, b), (b, a)):
        ref = [JUZ30.words[ref_copy[0]].word_id]
        assert one(c, ref, status(S.UNCERTAIN)).outcome is Outcome.CORRECT_ABSTENTION
        assert one(c, ref, confirm(ref_copy[0])).outcome is Outcome.PREMATURE_CONFIRMATION
        assert one(c, ref, confirm(other[0])).outcome is Outcome.WRONG_COPY_CONFIRMATION
        assert one(c, ref, confirm(other[0])).category is Category.IDENTICAL_AYAH


def test_cross_surah_pairs_are_ordinary_in_a_single_surah_passage():
    p = passage(79, 1, 79, 46)
    c = ScoringPointClassifier(p, parameters=params(1), unscored_positions=())
    point = one(c, ["79:33:1"], confirm(pos(p, "79:33:1")))
    assert point.category is Category.NON_AMBIGUOUS and point.outcome is Outcome.CORRECT


# -- summary (S6 §3.2; worked example A) ------------------------------------------------------


def _example_a_points(k_defined: bool) -> list[PointOutcome]:
    def p(cat, out, ref=10, pred=None, s=S.POSITION_AVAILABLE):
        return PointOutcome("c", 0, "x", ref, s, pred, cat, out)

    near, wrong = (Outcome.NEAR, Outcome.WRONG) if k_defined else (Outcome.CONFIRMED_NOT_EXACT,) * 2
    na, ia = Category.NON_AMBIGUOUS, Category.IDENTICAL_AYAH
    return [
        *[p(na, Outcome.CORRECT, pred=10) for _ in range(5)],
        p(na, near, pred=11),
        p(na, Outcome.ABSTAINED, s=S.UNCERTAIN),
        p(na, wrong, pred=13),
        p(ia, Outcome.CORRECT_ABSTENTION, s=S.UNCERTAIN),
        p(ia, Outcome.PREMATURE_CONFIRMATION, pred=10),
        p(Category.UNSCORED, Outcome.UNSCORED_PAUSE, ref=None, s=S.WAITING),
    ]


def test_summary_reproduces_s6_worked_example_a():
    s = summarise(_example_a_points(True), data_kind=DataKind.SYNTHETIC, parameters=params(1))
    assert (s.scored, s.confirmed) == (8, 7)
    assert s.accuracy == pytest.approx(5 / 8)
    assert s.coverage == pytest.approx(7 / 8)
    assert s.confirmed_only_accuracy == pytest.approx(5 / 7)
    assert s.within_k_accuracy == pytest.approx(6 / 8)
    assert s.false_confirmation_rate == pytest.approx(2 / 7)
    assert s.uncertain_rate == pytest.approx(1 / 8)
    assert s.d027_violations == 1 and not s.d027_safe
    assert sorted(s.position_errors) == [0, 0, 0, 0, 0, 1, 3]
    assert s.lines()[0].startswith("SYNTHETIC")


def test_summary_without_k_reports_one_confirmed_not_exact_count():
    s = summarise(_example_a_points(False), data_kind=DataKind.SYNTHETIC, parameters=params(None))
    assert s.counts[Category.NON_AMBIGUOUS][Outcome.CONFIRMED_NOT_EXACT] == 2
    assert Outcome.NEAR not in s.counts[Category.NON_AMBIGUOUS]
    assert s.within_k_accuracy is None
    assert s.accuracy == pytest.approx(5 / 8) and s.false_confirmation_rate == pytest.approx(2 / 7)


def test_empty_summary_has_no_rates():
    s = summarise([], data_kind=DataKind.SYNTHETIC, parameters=params(None))
    assert s.accuracy is None and s.coverage is None and s.d027_safe
    with pytest.raises(ScoringError):
        summarise([], data_kind="SYNTHETIC", parameters=params(None))  # type: ignore[arg-type]


# -- integration with the offline E0 runner -----------------------------------------------------


def _fatiha_reference(frame_ms: int = 20) -> ReferenceTrack:
    """Reference intervals that match ``fatiha_frames``: 25 pause frames, then each word."""
    intervals: list[ReferenceInterval] = []
    t = 0
    for ayah in range(1, 8):
        intervals.append(ReferenceInterval(t, t + 25 * frame_ms, "PAUSE"))
        t += 25 * frame_ms
        for w in (w for w in FATIHA.words if w.ayah_number == ayah):
            length = (2 * len(word_units(w.display_text)) + 1) * frame_ms
            intervals.append(ReferenceInterval(t, t + length, w.word_id))
            t += length
    intervals.append(ReferenceInterval(t, t + 40 * frame_ms, "PAUSE"))
    return ReferenceTrack("synthetic-fatiha", t + 40 * frame_ms, tuple(intervals))


def test_runner_timeline_scores_end_to_end_on_synthetic_frames():
    record = E0Runner(
        ScriptedModel(fatiha_frames()), MAPPING, data_kind=DataKind.SYNTHETIC
    ).run_clip(
        E0Clip("synthetic-fatiha", "synthetic-r1", FATIHA, lambda: np.zeros(16_000, np.float32))
    )
    reference = _fatiha_reference()
    assert reference.duration_ms == record.timeline[-1].audio_end_ms
    scoring = ScoringParameters(
        schedule=ScheduleSpec.word_midpoints(),
        prediction_timing=PredictionTiming.AUDIO_TIME,
        near_tolerance_words=None,
    )
    classifier = ScoringPointClassifier(FATIHA, parameters=scoring, unscored_positions=())
    points = classifier.classify_clip(reference, decisions_from_timeline(record.timeline))
    assert len(points) == FATIHA.total_words
    summary = summarise(points, data_kind=record.data_kind, parameters=scoring)
    assert summary.scored == FATIHA.total_words
    assert summary.d027_safe  # Al-Fatiha has no identical Ayahs
    assert summary.lines()[0].startswith("SYNTHETIC")
    # Offline chunks lag the word midpoints, so not every point is correct; positions that are
    # confirmed never run ahead of the reference in this script.
    assert all(e <= 0 for e in summary.position_errors)
