"""A-4 tool C (headline scoring): synthetic references and timelines only, hand-calculated.

Surah 109 is the passage: 109:3 and 109:5 are an identical-Ayah pair (positions 11-15 and
21-25), 109:4 (16-20) and 109:6 (26-29) are ordinary. Nothing here is a model result.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ml.acoustic.annotation import AnnotationSet
from ml.acoustic.e0_headline import (
    LABEL,
    HeadlineError,
    build_report,
    read_timelines,
    report_markdown,
    rerun_rows,
    score_configuration,
)
from ml.acoustic.e0_parameters import D045_SCORING_PARAMETERS, FcrLimits
from ml.acoustic.e0_runner import E0Clip, E0Runner
from ml.acoustic.metrics import DataKind
from ml.acoustic.scoring_points import ReferenceInterval, ReferenceTrack, ScoringPointClassifier
from ml.tests.test_acoustic_e0_runner import MAPPING, ScriptedModel, fatiha_frames
from ml.tests.tracking_script import passage

P109 = passage(109, 1, 109, 6)
WID = [w.word_id for w in P109.words]
_CLF: dict[str, ScoringPointClassifier] = {}


def classifier_for(p):
    if p.passage_id not in _CLF:
        _CLF[p.passage_id] = ScoringPointClassifier(
            p, parameters=D045_SCORING_PARAMETERS, unscored_positions=()
        )
    return _CLF[p.passage_id]


def track(uid, positions):
    """Half a second per word, no pauses."""
    ivs = tuple(ReferenceInterval(500 * i, 500 * (i + 1), WID[p]) for i, p in enumerate(positions))
    return ReferenceTrack(uid, 500 * len(positions), ivs)


def annotations(tracks) -> AnnotationSet:
    return AnnotationSet(
        "f" * 64,
        "e0-annotation-v1",
        {t.clip_id: t for t in tracks},
        {"flagged-clip": ("UNCLEAR_AUDIO",)},
        frozenset(),
        {},
    )


def t1(uid, reciter, timeline, mode):
    return {
        "test": "T1",
        "mode": mode,
        "clip_id": uid,
        "reciter_id": reciter,
        "surah": 109,
        "timeline": timeline,
    }


def write(tmp_path, rows, name="clips.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return read_timelines(path)


CLIP1 = [  # 109:4, five words
    [500, "POSITION_AVAILABLE", 17, 17],  # t=500 ref 17: CORRECT
    [1000, "POSITION_AVAILABLE", 19, 19],  # t=1000 ref 18: NEAR (+1)
    [1500, "UNCERTAIN", None, 19],  # t=1500 ref 19: ABSTAINED
    [2000, "POSITION_AVAILABLE", 25, 25],  # t=2000 ref 20: WRONG (+5)
]  # t=0: nothing yet, so NO_SPEECH
CLIP2 = [[500, "POSITION_AVAILABLE", 11, 11]]  # 109:3 copy: t=0 NO_SPEECH, t=500 PREMATURE
CLIP3 = [[0, "PROCESSING_ERROR", None, None], [500, "OFF_PASSAGE", None, None]]  # FAILED, REJECTED
TRACKS = [track("c1", range(16, 21)), track("c2", (11, 12)), track("c3", (26, 27))]
RECITERS = {"c1": 4, "c2": 12, "c3": 27}


def _score(tl, tracks=TRACKS, kind=DataKind.SYNTHETIC, **kw):
    return score_configuration(
        "default",
        annotations(tracks),
        tl,
        expected_reciters=RECITERS,
        passage_for=lambda s, m: P109,
        classifier_for=classifier_for,
        data_kind=kind,
        **kw,
    )


def _rows(mode_rows=None):
    clips = mode_rows or {"c1": CLIP1, "c2": CLIP2, "c3": CLIP3}
    rows = [t1(u, RECITERS[u], tl, m) for m in ("surah", "juz30") for u, tl in clips.items()]
    rows.append(
        {
            "test": "T3",
            "clip_id": "c1",
            "reciter_id": 4,
            "negative_passage_id": "1:1-1:7",
            "timeline": [[500, "UNCERTAIN", None, None], [1000, "POSITION_AVAILABLE", 3, 3]],
        }
    )
    rows.append(
        {
            "test": "T3",
            "clip_id": "c3",
            "reciter_id": 27,
            "negative_passage_id": "1:1-1:7",
            "timeline": [[500, "OFF_PASSAGE", None, None]],
        }
    )
    return rows


def test_hand_calculated_outcomes_and_rates(tmp_path):
    result = _score(write(tmp_path, _rows()))
    h = result["modes"]["surah"]
    assert h["counts"]["NON_AMBIGUOUS"] == {
        "ABSTAINED": 1,
        "CORRECT": 1,
        "FAILED": 1,
        "NEAR": 1,
        "NO_SPEECH": 1,
        "REJECTED": 1,
        "WRONG": 1,
    }
    assert h["counts"]["IDENTICAL_AYAH"] == {"NO_SPEECH": 1, "PREMATURE_CONFIRMATION": 1}
    assert h["non_ambiguous_scored"] == 7 and h["confirmed"] == 3
    assert h["headline_accuracy"] == pytest.approx(1 / 7)
    assert h["coverage"] == pytest.approx(3 / 7)
    assert h["confirmed_only_accuracy"] == pytest.approx(1 / 3)
    assert h["uncertain_rate"] == pytest.approx(1 / 7)
    assert h["off_passage_rate"] == h["no_speech_rate"] == pytest.approx(1 / 7)
    assert h["fcr_non_ambiguous"] == pytest.approx(2 / 3)
    assert h["fcr_overall"] == pytest.approx(3 / 4)  # + the premature identical confirmation
    assert h["failure_rate_all_points"] == pytest.approx(1 / 9)
    assert h["within_1_accuracy_error_analysis"] == pytest.approx(2 / 7)
    assert h["d027_violations"] == 1
    assert h["d027_pairs"]["109:3/109:5"]["violations"] == 1
    assert result["t3"]["negatives"] == 2 and result["t3"]["false_confirmation_rate"] == 0.5
    assert result["t3"]["skipped_without_negative"] == 1  # c2 has no T3 row
    lc = result["limits_check"]
    assert lc["meets_all_limits"] is False and lc["d027_zero"] is False
    assert (lc["epsilon"], lc["epsilon3"]) == (0.05, 0.02)
    assert h["intervals"]["headline_accuracy"]["units-within-reciter"] is None  # synthetic


def test_raw_statuses_are_scored_not_the_retained_highlight(tmp_path):
    waiting = [[500, "POSITION_AVAILABLE", 17, 17], [1000, "WAITING", None, 17]]
    rows = [t1("c1", 4, waiting, m) for m in ("surah", "juz30")]
    result = _score(write(tmp_path, rows), tracks=[track("c1", (16, 17, 18))])
    counts = result["modes"]["surah"]["counts"]["NON_AMBIGUOUS"]
    assert counts == {"NO_SPEECH": 2, "CORRECT": 1}  # t=1000 WAITING is NO_SPEECH (no D-049)


def test_clean_configuration_meets_limits_but_nothing_is_selected(tmp_path):
    good = [[0, "POSITION_AVAILABLE", 16, 16], [500, "POSITION_AVAILABLE", 17, 17]]
    rows = [t1("c1", 4, good, m) for m in ("surah", "juz30")]
    rows.append(
        {
            "test": "T3",
            "clip_id": "c1",
            "reciter_id": 4,
            "negative_passage_id": "x",
            "timeline": [[500, "OFF_PASSAGE", None, None]],
        }
    )
    tracks = [track("c1", (16, 17))]
    result = _score(write(tmp_path, rows), tracks=tracks)
    assert result["limits_check"]["meets_all_limits"] is True
    report = build_report(
        annotations(tracks),
        [result],
        data_kind=DataKind.SYNTHETIC,
        reference_path="ref.jsonl",
        run_id="r",
    )
    assert report["selection"].startswith("NOT PERFORMED")
    assert "chosen" not in json.dumps(report) and "selected" not in report
    assert report["targets"]["position_accuracy_85"].startswith("NOT_EVALUATED")
    assert report["real_audio"] is False and "logic check only" in report["label"]
    assert report["flagged_excluded"] == {"flagged-clip": ["UNCLEAR_AUDIO"]}
    md = report_markdown(report)
    assert "NOT PERFORMED" in md and "NOT_EVALUATED" in md


def test_validation_label_and_bootstrap_intervals(tmp_path):
    tracks, rows, reciters = [], [], {}
    for n in range(12):  # 4 clips x 3 reciters x 5 points = 60 units
        uid, reciter = f"v{n}", (4, 12, 27)[n % 3]
        reciters[uid] = reciter
        tracks.append(track(uid, range(16, 21)))
        tl = [
            [500 * i, "POSITION_AVAILABLE", 16 + i if (n + i) % 4 else 16, None] for i in range(5)
        ]
        rows += [t1(uid, reciter, tl, m) for m in ("surah", "juz30")]
    result = score_configuration(
        "default",
        annotations(tracks),
        write(tmp_path, rows),
        expected_reciters=reciters,
        passage_for=lambda s, m: P109,
        classifier_for=classifier_for,
        data_kind=DataKind.VALIDATION,
        resamples=200,
    )
    iv = result["modes"]["surah"]["intervals"]["headline_accuracy"]
    assert iv["units"] == 60
    within, cluster = iv["units-within-reciter"], iv["reciter-cluster"]
    assert within["low"] <= result["modes"]["surah"]["headline_accuracy"] <= within["high"]
    assert cluster["distinct_group_resamples"] == 10 and "coarse" in cluster["note"]
    assert set(result["modes"]["surah"]["by_reciter"]) == {"4", "12", "27"}
    report = build_report(
        annotations(tracks),
        [result],
        data_kind=DataKind.VALIDATION,
        reference_path="ref",
        run_id="r",
    )
    assert report["label"] == LABEL and report["real_audio"] is True


def test_incomplete_or_inconsistent_inputs_are_refused(tmp_path):
    rows = [r for r in _rows() if not (r["test"] == "T1" and r["clip_id"] == "c3")]
    with pytest.raises(HeadlineError, match="no surah timeline"):
        _score(write(tmp_path, rows))
    rows = _rows()
    rows[0]["reciter_id"] = 99
    with pytest.raises(HeadlineError, match="reciter differs"):
        _score(write(tmp_path, rows, "b.jsonl"))
    with pytest.raises(HeadlineError, match="never changed"):
        _score(write(tmp_path, _rows(), "c.jsonl"), limits=FcrLimits(0.1, 0.02, "x"))


def test_timeline_file_rejects_repeats_and_unknown_rows(tmp_path):
    row = t1("c1", 4, CLIP1, "surah")
    with pytest.raises(HeadlineError, match="repeated"):
        write(tmp_path, [row, row])
    with pytest.raises(HeadlineError, match="unknown test"):
        write(tmp_path, [{"test": "T9"}], "u.jsonl")


def test_report_refuses_duplicate_configuration_names(tmp_path):
    result = _score(write(tmp_path, _rows()))
    with pytest.raises(HeadlineError, match="unique"):
        build_report(
            annotations(TRACKS),
            [result, result],
            data_kind=DataKind.SYNTHETIC,
            reference_path="r",
            run_id="r",
        )


def test_rerun_rows_have_the_validation_run_format(tmp_path):
    fatiha = passage(1, 1, 1, 7)
    runner = E0Runner(ScriptedModel(fatiha_frames()), MAPPING, data_kind=DataKind.SYNTHETIC)
    clip = SimpleNamespace(
        segment_uid="c1", reciter_id="synthetic-r1", surah_number=1, ayah_number=1
    )
    negative = SimpleNamespace(segment_uid="c1", negative_passage_id="109:1-109:6")
    rows = rerun_rows(
        runner,
        {"surah": [clip], "juz30": [clip]},
        [negative],
        passage_for=lambda s, m: fatiha,
        negative_passage=lambda pid: P109,
        clip_for=lambda c, p: E0Clip(
            c.segment_uid, c.reciter_id, p, lambda: np.zeros(16_000, dtype=np.float32)
        ),
        config={"name": "min_score_1.5", "tracker": {"min_score": 1.5}},
    )
    assert [r["test"] for r in rows] == ["T1", "T1", "T3"]
    assert all(r["config"]["name"] == "min_score_1.5" for r in rows)
    tl = write(tmp_path, rows)
    assert set(tl.t1) == {("surah", "c1"), ("juz30", "c1")} and set(tl.t3) == {"c1"}
    first = tl.t1[("surah", "c1")]["timeline"][0]
    assert len(first) == 4 and isinstance(first[1], str)
