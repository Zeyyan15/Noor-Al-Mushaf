"""E0-3: annotation tooling (``ml/acoustic/annotation.py``). Synthetic label files only.

No audio. The rules values used here (10 ms, 150 ms, quotas, seeds) are test inputs that mirror
the protocol's proposals; they are not approvals (A-1, A-5 and A-7 stay open). Selection runs
on made-up ``ClipInput`` metadata, never on the real manifest.
"""

from __future__ import annotations

import json

import pytest

from ml.acoustic.annotation import (
    SMALL_LETTERS,
    AnnotationError,
    AnnotationRules,
    ExpectedClip,
    SelectionQuotas,
    Stratum,
    agreement_meets,
    compare_annotators,
    load_reference_file,
    select_annotation_clips,
    validate_label_record,
    write_selection_manifest,
)
from ml.acoustic.eval_inputs import ClipInput, ExpectedOutcome
from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose
from ml.acoustic.scoring_points import (
    Outcome,
    PredictionTiming,
    ScheduleSpec,
    ScoringParameters,
    ScoringPointClassifier,
    TimedDecision,
)
from ml.tests.tracking_script import passage
from ml.tracking.vocabulary import TrackingStatus

RULES = AnnotationRules(
    "e0-annotation-v1", resolution_ms=10, min_inner_pause_ms=150, duration_tolerance_ms=50
)
FATIHA = passage(1, 1, 1, 7)
JUZ30 = passage(78, 1, 114, 6)
WORDS = ("1:1:1", "1:1:2", "1:1:3", "1:1:4")
CLIP = ExpectedClip("seg-1", "synthetic-r1", WORDS, 2.0)
SHA = "0" * 64


def record(**overrides) -> dict:
    base = {
        "segment_uid": "seg-1",
        "reciter_id": "synthetic-r1",
        "duration_s": 2.0,
        "intervals": [
            {"start": 0.0, "end": 0.2, "label": "PAUSE"},
            {"start": 0.2, "end": 0.6, "label": "1:1:1"},
            {"start": 0.6, "end": 1.0, "label": "1:1:2"},
            {"start": 1.0, "end": 1.2, "label": "PAUSE"},
            {"start": 1.2, "end": 1.5, "label": "1:1:3"},
            {"start": 1.5, "end": 1.9, "label": "1:1:4"},
            {"start": 1.9, "end": 2.0, "label": "PAUSE"},
        ],
        "flags": [],
        "annotator": "ANN-1",
        "reviewed_by": None,
        "protocol_version": "e0-annotation-v1",
    }
    base.update(overrides)
    return base


def labels(*items):
    """Intervals from (start, end, label) triples."""
    return [{"start": s, "end": e, "label": lab} for s, e, lab in items]


# -- 1. validation -----------------------------------------------------------------------------


def test_a_good_record_passes():
    assert validate_label_record(record(), CLIP, RULES) == []


def test_rules_have_no_defaults():
    with pytest.raises(TypeError):
        AnnotationRules("v1")  # type: ignore[call-arg]
    with pytest.raises(AnnotationError):
        AnnotationRules("v1", resolution_ms=0, min_inner_pause_ms=150, duration_tolerance_ms=0)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"segment_uid": "other"}, "segment_uid"),
        ({"reciter_id": 4}, "reciter_id"),
        ({"protocol_version": "v0"}, "protocol_version"),
        ({"annotator": "Ahmad"}, "pseudonym"),
        ({"reviewed_by": "someone"}, "reviewed_by"),
        ({"flags": ["BAD"]}, "flags"),
        ({"flags": ["CUT_WORD", "CUT_WORD"]}, "repeat"),
        ({"duration_s": 2.3, "intervals": labels((0, 2.3, "PAUSE"))}, "metadata duration"),
        ({"text": "بسم"}, "unexpected fields"),
        ({"audio": [0, 1]}, "unexpected fields"),
        ({"intervals": []}, "non-empty"),
    ],
)
def test_record_level_problems(overrides, message):
    issues = validate_label_record(record(**overrides), CLIP, RULES)
    assert any(message in i for i in issues), issues


@pytest.mark.parametrize(
    "intervals,message",
    [
        (
            labels(
                (0, 0.5, "1:1:1"), (0.5, 1.0, "1:1:2"), (1.0, 1.5, "1:1:3"), (1.5, 2.0, "2:1:1")
            ),
            "word ID of this clip",
        ),
        (labels((0, 0.5, "1:1:1"), (0.5, 1.0, "1:1:2"), (1.0, 2.0, "1:1:3")), "exactly once"),
        (
            labels(
                (0, 0.5, "1:1:2"), (0.5, 1.0, "1:1:1"), (1.0, 1.5, "1:1:3"), (1.5, 2.0, "1:1:4")
            ),
            "exactly once",
        ),
        (
            labels(
                (0, 0.5, "1:1:1"), (0.6, 1.0, "1:1:2"), (1.0, 1.5, "1:1:3"), (1.5, 2.0, "1:1:4")
            ),
            "gap or overlap",
        ),
        (
            labels(
                (0, 0.5, "1:1:1"), (0.4, 1.0, "1:1:2"), (1.0, 1.5, "1:1:3"), (1.5, 2.0, "1:1:4")
            ),
            "gap or overlap",
        ),
        (
            labels(
                (0, 0.5, "1:1:1"), (0.5, 1.0, "1:1:2"), (1.0, 1.5, "1:1:3"), (1.5, 2.1, "1:1:4")
            ),
            "beyond the clip",
        ),
        (
            labels(
                (0, 0.5, "1:1:1"), (0.5, 1.0, "1:1:2"), (1.0, 1.5, "1:1:3"), (1.5, 1.9, "1:1:4")
            ),
            "without gaps",
        ),
        (
            labels(
                (0, 0.5, "1:1:1"),
                (0.5, 0.6, "PAUSE"),
                (0.6, 1.0, "1:1:2"),
                (1.0, 1.5, "1:1:3"),
                (1.5, 2.0, "1:1:4"),
            ),
            ">= 150 ms",
        ),
        (
            labels(
                (0, 0.505, "1:1:1"), (0.505, 1.0, "1:1:2"), (1.0, 1.5, "1:1:3"), (1.5, 2.0, "1:1:4")
            ),
            "10 ms grid",
        ),
        (
            labels(
                (0, 0.5, "1:1:1"), (0.5, 0.5, "1:1:2"), (0.5, 1.5, "1:1:3"), (1.5, 2.0, "1:1:4")
            ),
            "positive length",
        ),
        (
            labels(
                (0, 0.2, "PAUSE"),
                (0.2, 0.4, "PAUSE"),
                (0.4, 1.0, "1:1:1"),
                (1.0, 1.3, "1:1:2"),
                (1.3, 1.6, "1:1:3"),
                (1.6, 2.0, "1:1:4"),
            ),
            "two PAUSE",
        ),
    ],
)
def test_interval_problems(intervals, message):
    issues = validate_label_record(record(intervals=intervals), CLIP, RULES)
    assert any(message in i for i in issues), issues


def test_short_leading_and_trailing_pauses_are_allowed():
    intervals = labels(
        (0, 0.05, "PAUSE"),
        (0.05, 0.5, "1:1:1"),
        (0.5, 1.0, "1:1:2"),
        (1.0, 1.5, "1:1:3"),
        (1.5, 1.95, "1:1:4"),
        (1.95, 2.0, "PAUSE"),
    )
    assert validate_label_record(record(intervals=intervals), CLIP, RULES) == []


def test_repeat_in_clip_allows_a_repeated_word_only_when_flagged():
    intervals = labels(
        (0, 0.4, "1:1:1"),
        (0.4, 0.8, "1:1:2"),
        (0.8, 1.2, "1:1:2"),
        (1.2, 1.6, "1:1:3"),
        (1.6, 2.0, "1:1:4"),
    )
    assert validate_label_record(record(intervals=intervals), CLIP, RULES)
    assert (
        validate_label_record(record(intervals=intervals, flags=["REPEAT_IN_CLIP"]), CLIP, RULES)
        == []
    )


def test_merged_marks_only_word_to_word_boundaries():
    good = record()
    good["intervals"][1]["merged_with_next"] = True
    assert validate_label_record(good, CLIP, RULES) == []
    bad = record()
    bad["intervals"][0]["merged_with_next"] = True  # a PAUSE
    assert any("MERGED" in i for i in validate_label_record(bad, CLIP, RULES))


def test_text_mismatch_skips_the_word_completeness_check_only():
    intervals = labels((0, 1.0, "1:1:1"), (1.0, 2.0, "1:1:2"))
    assert (
        validate_label_record(record(intervals=intervals, flags=["TEXT_MISMATCH"]), CLIP, RULES)
        == []
    )
    gap = labels((0, 1.0, "1:1:1"), (1.1, 2.0, "1:1:2"))
    assert validate_label_record(record(intervals=gap, flags=["TEXT_MISMATCH"]), CLIP, RULES)


# -- 2. loading --------------------------------------------------------------------------------


def write_jsonl(path, records):
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    return path


EXPECTED = {
    "seg-1": CLIP,
    "seg-2": ExpectedClip("seg-2", "synthetic-r1", WORDS, 2.0),
}


def test_loader_returns_tracks_flags_and_the_file_hash(tmp_path):
    import hashlib

    path = write_jsonl(
        tmp_path / "ref.jsonl",
        [record(), record(segment_uid="seg-2", flags=["UNCLEAR_AUDIO"])],
    )
    result = load_reference_file(path, EXPECTED, rules=RULES, guard=ClipAccessGuard.synthetic())
    assert set(result.references) == {"seg-1"}
    assert result.flagged == {"seg-2": ("UNCLEAR_AUDIO",)}
    assert result.file_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    track = result.references["seg-1"]
    assert track.duration_ms == 2000 and track.label_at(250) == "1:1:1"


@pytest.mark.parametrize(
    "lines,message",
    [
        (["{not json"], "not JSON"),
        ([json.dumps(record()), json.dumps(record())], "appears twice"),
        ([json.dumps(record(segment_uid="seg-9"))], "not a selected clip"),
        ([json.dumps(record())], "have no record"),
        (
            [json.dumps(record()), json.dumps(record(segment_uid="seg-2", annotator="X"))],
            "pseudonym",
        ),
    ],
)
def test_loader_refuses_the_whole_file_on_any_problem(tmp_path, lines, message):
    path = tmp_path / "ref.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(AnnotationError, match=message):
        load_reference_file(path, EXPECTED, rules=RULES, guard=ClipAccessGuard.synthetic())


def test_loader_refuses_test_reciter_references(tmp_path):
    expected = {"seg-1": ExpectedClip("seg-1", 1, WORDS, 2.0)}
    path = write_jsonl(tmp_path / "ref.jsonl", [record(reciter_id=1)])
    with pytest.raises(ClipAccessRefused, match="test reciter"):
        load_reference_file(
            path, expected, rules=RULES, guard=ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC)
        )


def test_loaded_tracks_feed_the_scoring_point_classifier(tmp_path):
    path = write_jsonl(tmp_path / "ref.jsonl", [record(), record(segment_uid="seg-2")])
    refs = load_reference_file(path, EXPECTED, rules=RULES, guard=ClipAccessGuard.synthetic())
    scoring = ScoringParameters(
        schedule=ScheduleSpec.word_midpoints(),
        prediction_timing=PredictionTiming.AUDIO_TIME,
        near_tolerance_words=None,
    )
    classifier = ScoringPointClassifier(FATIHA, parameters=scoring, unscored_positions=())
    decisions = [TimedDecision(0, TrackingStatus.POSITION_AVAILABLE, 0)]
    points = classifier.classify_clip(refs.references["seg-1"], decisions)
    assert [p.outcome for p in points] == [Outcome.CORRECT] + [Outcome.CONFIRMED_NOT_EXACT] * 3


# -- 3. agreement ------------------------------------------------------------------------------


def _track(uid="seg-1", shift=0.0):
    rec = record()
    for item in rec["intervals"][1:3]:
        item["end"] = round(item["end"] + shift, 2) if item["label"] == "1:1:1" else item["end"]
        item["start"] = (
            round(item["start"] + shift, 2) if item["label"] == "1:1:2" else item["start"]
        )
    expected = {"seg-1": CLIP}
    return expected, rec


def test_identical_annotations_agree_fully(tmp_path):
    path = write_jsonl(tmp_path / "a.jsonl", [record()])
    a = load_reference_file(path, {"seg-1": CLIP}, rules=RULES, guard=ClipAccessGuard.synthetic())
    t = a.references["seg-1"]
    grid = ScheduleSpec.fixed_grid(interval_ms=100, offset_ms=0)
    result = compare_annotators(t, t, schedule=grid, flags_a=[], flags_b=[])
    assert result.point_agreement == 1.0 and set(result.boundary_diffs_ms) == {0}
    assert result.pauses_a == result.pauses_both == 1 and result.flags_equal


def test_shifted_boundary_lowers_agreement_and_shows_in_diffs(tmp_path):
    _, shifted = _track(shift=0.1)
    pa = write_jsonl(tmp_path / "a.jsonl", [record()])
    pb = write_jsonl(tmp_path / "b.jsonl", [shifted])
    guard = ClipAccessGuard.synthetic()
    a = load_reference_file(pa, {"seg-1": CLIP}, rules=RULES, guard=guard).references["seg-1"]
    b = load_reference_file(pb, {"seg-1": CLIP}, rules=RULES, guard=guard).references["seg-1"]
    grid = ScheduleSpec.fixed_grid(interval_ms=100, offset_ms=0)
    result = compare_annotators(
        a, b, schedule=grid, flags_a=[], flags_b=["UNCLEAR_AUDIO"], merged_a=(600,)
    )
    assert result.point_agreement == pytest.approx(19 / 20)
    assert max(result.boundary_diffs_ms) == 100
    assert max(result.boundary_diffs_unmerged_ms) == 0  # the shifted boundary was MERGED in A
    assert not result.flags_equal
    summary = result.boundary_summary(result.boundary_diffs_ms)
    assert summary["max"] == 100.0
    verdict = agreement_meets([result], min_point_agreement=0.99, max_median_boundary_ms=50)
    assert verdict["meets_point_level"] is False and verdict["meets_boundary_level"] is True
    with pytest.raises(TypeError):
        agreement_meets([result])  # type: ignore[call-arg]


# -- 4. selection ------------------------------------------------------------------------------


def make_clip(reciter: int, ayah_id: str, *, discrepancy: float = 0.0, split="validation"):
    ws = [w for w in JUZ30.words if w.ayah_id == ayah_id]
    surah, ayah = (int(x) for x in ayah_id.split(":"))
    return ClipInput(
        split=split,
        segment_uid=f"r{reciter}-{ayah_id}",
        source_line=0,
        reciter_id=reciter,
        moshaf_id=f"{reciter}.0",
        segment_index=ayah_id,
        surah_number=surah,
        ayah_number=ayah,
        is_mvp=True,
        passage_id=f"{surah}:1-{surah}:99",  # a Surah-mode ID: copies must not depend on it
        word_ids=tuple(w.word_id for w in ws),
        positions=tuple(w.passage_word_index for w in ws),
        start_position=ws[0].passage_word_index,
        end_position=ws[-1].passage_word_index,
        start_word_id=ws[0].word_id,
        end_word_id=ws[-1].word_id,
        source_time_s=(0.0, 1.0),
        duration_s=0.4 * len(ws) + (sum(map(ord, ayah_id)) % 7) / 10,
        inventory_id="ar-letters-v1",
        unit_ids=(),
        unit_positions=(),
        min_frames=0,
        timing_discrepancy_s=discrepancy,
        follows_unvoiced_basmala=ayah == 1,
        identical_copy_ayahs=(),
        expected_outcome=ExpectedOutcome.POSITION,
        license_status="NOT_APPROVED",
    )


AYAHS = sorted({w.ayah_id for w in JUZ30.words}, key=lambda a: tuple(map(int, a.split(":"))))
CLIPS = [make_clip(r, a) for r in (4, 12) for a in AYAHS]
QUOTAS = SelectionQuotas(
    per_stratum={
        Stratum.IDENTICAL_AYAH: 12,
        Stratum.FOLLOWS_UNVOICED_BASMALA: 4,
        Stratum.REPEATED_END_WORD: 4,
        Stratum.SMALL_LETTER: 4,
        Stratum.DURATION_SHORT: 6,
        Stratum.DURATION_MEDIUM: 5,
        Stratum.DURATION_LONG: 5,
    },
    overlap_identical=4,
    overlap_other=8,
)
IDENTICAL_AYAHS = {
    "83:9",
    "83:20",
    "83:23",
    "83:35",
    "84:2",
    "84:5",
    "109:3",
    "109:5",
    "79:33",
    "80:32",
    "82:13",
    "83:22",
}


def select(**kw):
    args = {
        "quotas": QUOTAS,
        "seed": 7,
        "manifest_sha256": SHA,
        "max_timing_discrepancy_s": 0.05,
        "approval_ref": "synthetic-test",
    }
    args.update(kw)
    clips = args.pop("clips", CLIPS)
    return select_annotation_clips(clips, JUZ30, **args)


def test_selection_is_stratified_disjoint_and_takes_all_twelve_identical_ayahs():
    sel = select()
    uids = [c.segment_uid for c in sel.clips]
    assert len(uids) == len(set(uids)) == 2 * 40
    for reciter in (4, 12):
        mine = [c for c in sel.clips if c.reciter_id == reciter]
        identical = {
            c.segment_uid.split("-", 1)[1] for c in mine if c.stratum is Stratum.IDENTICAL_AYAH
        }
        assert identical == IDENTICAL_AYAHS  # includes the cross-Surah pairs
        assert sum(c.overlap for c in mine) == 12
        assert sum(c.overlap for c in mine if c.stratum is Stratum.IDENTICAL_AYAH) == 4
        small = [c for c in mine if c.stratum is Stratum.SMALL_LETTER]
        for c in small:
            words = [w for w in JUZ30.words if w.ayah_id == c.segment_uid.split("-", 1)[1]]
            assert any(set(w.display_text) & SMALL_LETTERS for w in words)
    assert sel.shortfalls == {}


def test_selection_is_deterministic_and_seed_dependent():
    assert select().digest == select().digest
    assert select().digest != select(seed=8).digest


def test_selection_records_shortfalls_and_skips_unreliable_clips():
    quotas = SelectionQuotas(
        per_stratum={**QUOTAS.per_stratum, Stratum.IDENTICAL_AYAH: 20},
        overlap_identical=0,
        overlap_other=0,
    )
    clips = CLIPS + [make_clip(27, "78:1", discrepancy=0.5)]
    sel = select(quotas=quotas, clips=clips)
    assert sel.shortfalls["4/IDENTICAL_AYAH"] == 8
    assert sel.skipped == {"unreliable_timestamps": 1}
    assert not any(c.reciter_id == 27 for c in sel.clips)


@pytest.mark.parametrize("reciter,split", [(1, "test"), (0, "train")])
def test_selection_refuses_non_validation_reciters(reciter, split):
    with pytest.raises(AnnotationError, match="validation"):
        select(clips=[make_clip(reciter, "78:1", split=split)])


def test_selection_inputs_are_required_and_checked(tmp_path):
    with pytest.raises(AnnotationError):
        select(manifest_sha256="abc")
    with pytest.raises(AnnotationError):
        select(approval_ref=" ")
    with pytest.raises(AnnotationError):
        SelectionQuotas(
            per_stratum={Stratum.IDENTICAL_AYAH: 1}, overlap_identical=0, overlap_other=0
        )
    path = tmp_path / "selection.json"
    digest = write_selection_manifest(select(), path)
    assert json.loads(path.read_text(encoding="utf-8"))["digest"] == digest
    with pytest.raises(AnnotationError, match="never rewritten"):
        write_selection_manifest(select(), path)
