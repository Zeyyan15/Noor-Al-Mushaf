"""E0 evaluation assembly (``ml/acoustic/e0_evaluation.py``). SYNTHETIC inputs only.

Runner records come from scripted frames or are edited copies of them; clip inputs are made-up
metadata. These check S6 rules (T1 dataset reference, T3, D-027 table, distances, corpus-level
recognition, report order and verdict sourcing), never any model's accuracy.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ml.acoustic.e0_evaluation import (
    DATASET_REFERENCE_LABEL,
    EvaluationError,
    OffPassageOutcome,
    aggregate_recognition,
    d027_table,
    position_distance_stats,
    render_e0_report,
    score_clip_end,
    score_off_passage,
    summarise_off_passage,
)
from ml.acoustic.e0_runner import ChunkOutcome, E0Clip, E0Runner
from ml.acoustic.eval_inputs import ExpectedOutcome, OffPassageInput
from ml.acoustic.metrics import DataKind
from ml.acoustic.protocol_stats import Unit, grouped_rate
from ml.acoustic.run_guard import RunPurpose
from ml.acoustic.scoring_points import (
    Category,
    Outcome,
    PointOutcome,
    PredictionTiming,
    ScheduleSpec,
    ScoringParameters,
    ScoringPointClassifier,
    summarise,
)
from ml.tests.test_acoustic_annotation import make_clip
from ml.tests.test_acoustic_e0_runner import MAPPING, ScriptedModel, fatiha_frames
from ml.tests.test_acoustic_experiment_record import REAL, real_data, synthetic
from ml.tests.tracking_script import passage
from ml.tracking.vocabulary import TrackingStatus as S

FATIHA = passage(1, 1, 1, 7)
JUZ30 = passage(78, 1, 114, 6)
PARAMS = ScoringParameters(
    schedule=ScheduleSpec.word_midpoints(),
    prediction_timing=PredictionTiming.AUDIO_TIME,
    near_tolerance_words=None,
)


def base_record():
    return E0Runner(ScriptedModel(fatiha_frames()), MAPPING, data_kind=DataKind.SYNTHETIC).run_clip(
        E0Clip("seg", "synthetic-r1", FATIHA, lambda: np.zeros(16_000, dtype=np.float32))
    )


BASE = base_record()


def with_timeline(clip_id, reciter, rows):
    timeline = tuple(
        ChunkOutcome(
            i, (i + 1) * 500, row[0], row[1], None, row[2] if len(row) > 2 else None, 0.0, 0.0
        )
        for i, row in enumerate(rows)
    )
    return dataclasses.replace(BASE, clip_id=clip_id, reciter_id=reciter, timeline=timeline)


def clip_input(ayah_id, *, reciter=4, outcome=ExpectedOutcome.POSITION, passage_id="78:1-114:6"):
    c = make_clip(reciter, ayah_id)
    return dataclasses.replace(c, passage_id=passage_id, expected_outcome=outcome)


def juz30_classifier():
    return ScoringPointClassifier(JUZ30, parameters=PARAMS, unscored_positions=())


def pos(word_id):
    return next(w.passage_word_index for w in JUZ30.words if w.word_id == word_id)


# -- T1 ---------------------------------------------------------------------------------------


def test_clip_end_uses_the_final_output_against_the_end_word():
    clip = clip_input("78:1")
    end = pos(clip.end_word_id)
    classifier = juz30_classifier()
    good = with_timeline(clip.segment_uid, 4, [(S.UNCERTAIN, None), (S.POSITION_AVAILABLE, end)])
    point = score_clip_end(classifier, good, clip, retained_highlight=False)
    assert point.outcome is Outcome.CORRECT and point.category is Category.NON_AMBIGUOUS
    late = with_timeline(clip.segment_uid, 4, [(S.POSITION_AVAILABLE, end), (S.UNCERTAIN, None)])
    assert (
        score_clip_end(classifier, late, clip, retained_highlight=False).outcome
        is Outcome.ABSTAINED
    )
    assert "not compared with the 85% target" in DATASET_REFERENCE_LABEL


def test_identical_clip_end_gets_d027_classes_and_must_agree_with_s5():
    clip = clip_input("83:9", outcome=ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH)
    classifier = juz30_classifier()
    abstain = with_timeline(clip.segment_uid, 4, [(S.UNCERTAIN, None)])
    point = score_clip_end(classifier, abstain, clip, retained_highlight=False)
    assert point.outcome is Outcome.CORRECT_ABSTENTION
    confirm = with_timeline(clip.segment_uid, 4, [(S.POSITION_AVAILABLE, pos(clip.end_word_id))])
    assert (
        score_clip_end(classifier, confirm, clip, retained_highlight=False).outcome
        is Outcome.PREMATURE_CONFIRMATION
    )
    wrong_mode = dataclasses.replace(clip, expected_outcome=ExpectedOutcome.POSITION)
    with pytest.raises(EvaluationError, match="disagree"):
        score_clip_end(classifier, abstain, wrong_mode, retained_highlight=False)


def test_d049_retained_highlight_scores_a_final_waiting_or_paused():
    clip = clip_input("78:1")
    end = pos(clip.end_word_id)
    classifier = juz30_classifier()
    for status in (S.WAITING, S.PAUSED):
        record = with_timeline(
            clip.segment_uid, 4, [(S.POSITION_AVAILABLE, end, end), (status, None, end)]
        )
        assert score_clip_end(classifier, record, clip, retained_highlight=True).outcome is (
            Outcome.CORRECT
        )
        literal = score_clip_end(classifier, record, clip, retained_highlight=False)
        assert literal.outcome is Outcome.NO_SPEECH
    wrong = with_timeline(clip.segment_uid, 4, [(S.WAITING, None, end + 5)])
    point = score_clip_end(classifier, wrong, clip, retained_highlight=True)
    assert point.outcome is Outcome.CONFIRMED_NOT_EXACT  # k unset in PARAMS
    nothing = with_timeline(clip.segment_uid, 4, [(S.WAITING, None, None)])
    assert score_clip_end(classifier, nothing, clip, retained_highlight=True).outcome is (
        Outcome.NO_SPEECH
    )


def test_d049_does_not_turn_uncertain_rejected_or_failed_into_a_confirmation():
    clip = clip_input("78:1")
    end = pos(clip.end_word_id)
    classifier = juz30_classifier()
    for status, outcome in (
        (S.UNCERTAIN, Outcome.ABSTAINED),
        (S.OFF_PASSAGE, Outcome.REJECTED),
        (S.PROCESSING_ERROR, Outcome.FAILED),
    ):
        record = with_timeline(clip.segment_uid, 4, [(status, None, end)])
        assert score_clip_end(classifier, record, clip, retained_highlight=True).outcome is outcome


def test_d049_retained_highlight_in_an_identical_copy_is_a_violation():
    clip = clip_input("83:9", outcome=ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH)
    classifier = juz30_classifier()
    shown = with_timeline(clip.segment_uid, 4, [(S.WAITING, None, pos(clip.end_word_id))])
    point = score_clip_end(classifier, shown, clip, retained_highlight=True)
    assert point.outcome is Outcome.PREMATURE_CONFIRMATION


def test_retained_highlight_rule_must_be_chosen_explicitly():
    clip = clip_input("78:1")
    record = with_timeline(clip.segment_uid, 4, [(S.UNCERTAIN, None)])
    with pytest.raises(TypeError):
        score_clip_end(juz30_classifier(), record, clip)  # type: ignore[call-arg]


def test_clip_end_refuses_mismatched_inputs():
    clip = clip_input("78:1")
    classifier = juz30_classifier()
    record = with_timeline(clip.segment_uid, 4, [(S.UNCERTAIN, None)])
    with pytest.raises(EvaluationError, match="don't match"):
        score_clip_end(
            classifier, dataclasses.replace(record, reciter_id=12), clip, retained_highlight=False
        )
    with pytest.raises(EvaluationError, match="passage"):
        score_clip_end(
            classifier,
            record,
            dataclasses.replace(clip, passage_id="78:1-78:40"),
            retained_highlight=False,
        )
    with pytest.raises(EvaluationError, match="no decisions"):
        score_clip_end(
            classifier, dataclasses.replace(record, timeline=()), clip, retained_highlight=False
        )


# -- T3 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([(S.POSITION_AVAILABLE, 3), (S.OFF_PASSAGE, None)], OffPassageOutcome.FALSE_CONFIRMATION),
        ([(S.PROCESSING_ERROR, None), (S.OFF_PASSAGE, None)], OffPassageOutcome.FAILED),
        ([(S.UNCERTAIN, None), (S.OFF_PASSAGE, None)], OffPassageOutcome.REJECTED),
        ([(S.OFF_PASSAGE, None), (S.UNCERTAIN, None)], OffPassageOutcome.ABSTAINED),
        ([(S.WAITING, None)], OffPassageOutcome.NO_DECISION),
    ],
)
def test_off_passage_outcomes(rows, expected):
    item = OffPassageInput("validation", "neg-1", 4, "78:1-78:40", "1:1-1:7")
    assert score_off_passage(with_timeline("neg-1", 4, rows), item) is expected


def test_off_passage_summary_and_mismatch():
    outcomes = [OffPassageOutcome.REJECTED] * 3 + [OffPassageOutcome.FALSE_CONFIRMATION]
    summary = summarise_off_passage(
        outcomes, data_kind=DataKind.SYNTHETIC, skipped_without_negative=2
    )
    assert summary.negatives == 4 and summary.false_confirmation_rate == 0.25
    assert summary.skipped_without_negative == 2
    item = OffPassageInput("validation", "neg-1", 4, "a", "b")
    with pytest.raises(EvaluationError):
        score_off_passage(with_timeline("other", 4, [(S.WAITING, None)]), item)


# -- D-027 table, distances, recognition ----------------------------------------------------


def test_d027_table_lists_all_six_juz30_pairs_and_counts_violations():
    classifier = juz30_classifier()
    a = pos("83:9:1")
    b = pos("83:20:1")
    points = [
        PointOutcome(
            "c",
            0,
            "83:9:1",
            a,
            S.UNCERTAIN,
            None,
            Category.IDENTICAL_AYAH,
            Outcome.CORRECT_ABSTENTION,
        ),
        PointOutcome(
            "c",
            0,
            "83:9:1",
            a,
            S.POSITION_AVAILABLE,
            b,
            Category.IDENTICAL_AYAH,
            Outcome.WRONG_COPY_CONFIRMATION,
        ),
        PointOutcome(
            "c", 0, "78:1:1", 0, S.POSITION_AVAILABLE, 0, Category.NON_AMBIGUOUS, Outcome.CORRECT
        ),
    ]
    rows = d027_table(points, classifier)
    assert {r.pair for r in rows} == {
        "79:33/80:32",
        "82:13/83:22",
        "83:9/83:20",
        "83:23/83:35",
        "84:2/84:5",
        "109:3/109:5",
    }
    row = next(r for r in rows if r.pair == "83:9/83:20")
    assert row.points == 2 and row.violations == 1 and row.correct_abstention_rate == 0.5
    assert all(r.points == 0 for r in rows if r.pair != "83:9/83:20")


def test_distance_stats_keep_every_distance():
    stats = position_distance_stats([0, 0, 1, -3])
    assert stats.count_by_distance == {0: 2, 1: 1, 3: 1}
    assert stats.max_abs == 3 and stats.mean_signed == -0.5 and stats.mean_abs == 1.0
    assert position_distance_stats([]).confirmed == 0


def test_recognition_is_corpus_level_not_a_mean_of_clip_rates():
    ba, ta, tha, jim = "\u0628", "\u062a", "\u062b", "\u062c"
    pairs = [([ba, ta, tha], [ba, ta, jim]), ([ba], [])]
    agg = aggregate_recognition(pairs, data_kind=DataKind.SYNTHETIC)
    assert agg.cer == pytest.approx(2 / 4)  # a clip mean would give (1/3 + 1) / 2
    assert agg.ler == agg.cer and agg.clips == 2
    assert agg.wer == pytest.approx(2 / 2)
    assert "diagnostic" in agg.label


# -- report -----------------------------------------------------------------------------------


def _headline():
    points = [
        PointOutcome(
            "c", 0, "1:1:1", 0, S.POSITION_AVAILABLE, 0, Category.NON_AMBIGUOUS, Outcome.CORRECT
        ),
        PointOutcome(
            "c", 0, "1:1:2", 1, S.UNCERTAIN, None, Category.NON_AMBIGUOUS, Outcome.ABSTAINED
        ),
    ]
    return summarise(points, data_kind=DataKind.SYNTHETIC, parameters=PARAMS)


def report(**kw):
    args = dict(
        headline=None,
        headline_missing_reason="no manual references (G7) and S6 values not set (G6)",
        clip_end=_headline(),
        pairs=d027_table([], juz30_classifier()),
        off_passage=None,
        recognition=None,
        timing_lines=["real-time factor 0.5 (offline)"],
        grouped={
            "per reciter (clip-end correct)": grouped_rate(
                [Unit("synthetic-r1", "c", True)], data_kind=DataKind.SYNTHETIC
            )
        },
    )
    args.update(kw)
    record = args.pop("record", synthetic())
    return render_e0_report(record, **args)


def test_report_follows_the_s6_section_order_and_takes_verdicts_from_the_record():
    text = report()
    order = [
        "## 1. Header",
        "## 2. Primary headline",
        "### Secondary: T1",
        "## 3. Identical",
        "## 4. T2",
        "## 5. T3",
        "## 6. Timing",
        "## 7. Grouped",
        "## 8. Recognition",
        "## 9. Statement against targets",
    ]
    assert [text.index(h) for h in order] == sorted(text.index(h) for h in order)
    assert "SYNTHETIC logic test" in text
    assert "Not computed: no manual references" in text
    assert "85% position accuracy: NOT_EVALUATED" in text
    assert "D-027 safety: PASS (0 violations)" in text
    assert "not D-026 end-to-end latency" in text
    assert "small sample" in text


def test_report_refusals():
    with pytest.raises(EvaluationError, match="say why"):
        report(headline_missing_reason=None)
    with pytest.raises(EvaluationError, match="TrainingSmokeReport"):
        report(
            record=synthetic(
                run_id="e0-train-0001",
                purpose=RunPurpose.TRAINING_RECITER_DIAGNOSTIC,
                data_kind=None,
                model=REAL,
                data=real_data("train"),
            )
        )
    wrong_kind = dataclasses.replace(_headline(), data_kind=DataKind.VALIDATION)
    with pytest.raises(EvaluationError, match="data kind"):
        report(clip_end=wrong_kind)


def test_report_shows_a_d027_failure():
    classifier = juz30_classifier()
    a, b = pos("84:2:1"), pos("84:5:1")
    bad = PointOutcome(
        "c",
        0,
        "84:2:1",
        a,
        S.POSITION_AVAILABLE,
        b,
        Category.IDENTICAL_AYAH,
        Outcome.WRONG_COPY_CONFIRMATION,
    )
    assert "D-027 safety: FAIL (1 violations)" in report(pairs=d027_table([bad], classifier))
