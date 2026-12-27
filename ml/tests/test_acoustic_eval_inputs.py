"""Tests for the S5 evaluation input builders (``ml/acoustic/eval_inputs.py``).

Every manifest row here is synthetic: invented segment UIDs, times and Mushaf IDs
built on real Phase 1 word IDs from the frozen Tanzil corpus. No manifest file
from ``data/`` and no audio is read.
"""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path
from typing import Any

import pytest

from ml.acoustic import eval_inputs as ei
from ml.acoustic.ctc_targets import build_ctc_target
from ml.acoustic.eval_inputs import (
    BoundaryRelation,
    ClipInput,
    ExclusionReason,
    ExpectedOutcome,
    PassageCatalog,
    PassageMode,
    Scope,
    SplitIntegrityError,
    StreamVariant,
    build_t1_inputs,
    build_t2_streams,
    build_t2_variants,
    build_t3_inputs,
    iter_manifest_rows,
    load_and_check_allocation,
    verify_split_integrity,
)
from ml.acoustic.letter_units import LETTERS_DIACRITICS_V1, LETTERS_V1, UnsupportedCharacterError
from ml.data.mualem_adapter import DATASET_ID, DATASET_REVISION, LICENSE_STATUS
from ml.data.mualem_split import SPLIT_RECITERS
from ml.tests.tracking_script import _segmentations

TRAIN, VALIDATION, TEST = "train", "validation", "test"
RECITER = {TRAIN: 0, VALIDATION: 4, TEST: 1}
MOSHAF = {0: "0.0", 4: "4.0", 1: "1.0", 2: "2.0", 5: "5.0"}


@pytest.fixture(scope="module")
def catalog() -> PassageCatalog:
    return PassageCatalog(_segmentations())


def ayah_word_count(catalog: PassageCatalog, surah: int, ayah: int) -> int:
    passage = catalog.surah_passage(surah)
    return sum(1 for w in passage.words if w.ayah_number == ayah)


_COUNTER = iter(range(1, 10**6))


def row(
    surah: int,
    ayah: int,
    words: list[int] | None = None,
    *,
    split: str = TRAIN,
    reciter: int | None = None,
    catalog: PassageCatalog | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """A synthetic manifest row with the frozen schema."""
    reciter = RECITER[split] if reciter is None else reciter
    moshaf = overrides.pop("moshaf_id", MOSHAF.get(reciter, f"{reciter}.0"))
    if words is None:
        assert catalog is not None
        first = 5 if ayah == 1 and surah not in (1, 9) else 1
        words = list(range(first, ayah_word_count(catalog, surah, ayah) + 1))
    n = next(_COUNTER)
    segment_index = overrides.pop("segment_index", f"{surah:03d}.{n:04d}")
    word_ids = [f"{surah}:{ayah}:{w}" for w in words]
    start = float(n)
    base: dict[str, Any] = {
        "split": split,
        "segment_uid": f"{DATASET_ID}@{DATASET_REVISION}:{moshaf}:{segment_index}",
        "source_line": n,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "moshaf_id": moshaf,
        "segment_index": segment_index,
        "reciter_id": reciter,
        "surah_number": surah,
        "ayah_number": ayah,
        "start_word_id": word_ids[0] if word_ids else "",
        "end_word_id": word_ids[-1] if word_ids else "",
        "word_ids": word_ids,
        "source_time_s": [start, start + 2.5],
        "duration_s": 2.5,
        "text_verification": "exact_match",
        "license_status": LICENSE_STATUS,
    }
    base.update(overrides)
    return base


def build(rows: list[dict[str, Any]], catalog: PassageCatalog, **kwargs: Any) -> ei.EvalInputBuild:
    return build_t1_inputs(rows, catalog=catalog, **kwargs)


def only(build_result: ei.EvalInputBuild) -> ClipInput:
    assert len(build_result.records) == 1, build_result.exclusions
    return build_result.records[0]


def reasons(build_result: ei.EvalInputBuild) -> list[ExclusionReason]:
    return [e.reason for e in build_result.exclusions]


# --------------------------------------------------------------------------- normal clips


def test_normal_single_ayah_clip(catalog: PassageCatalog) -> None:
    record = only(build([row(112, 2, catalog=catalog)], catalog))
    passage = catalog.surah_passage(112)
    assert record.passage_id == "112:1-112:4" == passage.passage_id
    assert record.word_ids == ("112:2:1", "112:2:2")
    assert record.positions == tuple(passage.word_id_to_position[w] for w in record.word_ids)
    assert (record.start_position, record.end_position) == (
        record.positions[0],
        record.positions[-1],
    )
    assert record.start_word_id == "112:2:1" and record.end_word_id == "112:2:2"
    target = build_ctc_target(passage, LETTERS_V1, positions=record.positions)
    assert record.unit_ids == target.unit_ids
    assert record.unit_positions == target.unit_positions
    assert record.min_frames == target.min_frames
    assert record.inventory_id == LETTERS_V1.inventory_id
    assert record.expected_outcome is ExpectedOutcome.POSITION
    assert record.is_mvp and not record.follows_unvoiced_basmala
    assert record.license_status == LICENSE_STATUS == "NOT_APPROVED"
    assert record.timing_discrepancy_s == 0.0


def test_positions_are_zero_based_and_word_ids_stable(catalog: PassageCatalog) -> None:
    record = only(build([row(1, 1, [1, 2, 3, 4])], catalog))
    assert record.positions == (0, 1, 2, 3)
    assert record.word_ids == ("1:1:1", "1:1:2", "1:1:3", "1:1:4")
    passage = catalog.surah_passage(1)
    for position, word_id in zip(record.positions, record.word_ids, strict=True):
        assert passage.position_to_word_id[position] == word_id


def test_diacritics_inventory_changes_target_not_positions(catalog: PassageCatalog) -> None:
    rows = [row(113, 2, catalog=catalog)]
    plain = only(build(rows, catalog))
    rich = only(build(rows, catalog, inventory=LETTERS_DIACRITICS_V1))
    assert plain.positions == rich.positions and plain.word_ids == rich.word_ids
    assert len(rich.unit_ids) > len(plain.unit_ids)
    assert rich.inventory_id == LETTERS_DIACRITICS_V1.inventory_id


def test_non_mvp_clip_kept_and_flagged_in_all_scope(catalog: PassageCatalog) -> None:
    record = only(build([row(2, 255, [1, 2, 3])], catalog))
    assert not record.is_mvp
    assert record.passage_id == catalog.surah_passage_id(2)


# --------------------------------------------------------------------------- Basmala and 109:1


def test_first_words_after_unvoiced_basmala_are_flagged(catalog: PassageCatalog) -> None:
    record = only(build([row(112, 1, catalog=catalog)], catalog))
    assert record.word_ids[0] == "112:1:5"
    assert record.start_position == 4
    assert record.follows_unvoiced_basmala


def test_fatiha_first_ayah_is_ordinary(catalog: PassageCatalog) -> None:
    record = only(build([row(1, 1, [1, 2, 3, 4])], catalog))
    assert not record.follows_unvoiced_basmala
    info = catalog.info("1:1-1:7")
    assert info.unscored_positions == () and info.optional_prefix_positions == ()


def test_passage_info_marks_basmala_words_unscored(catalog: PassageCatalog) -> None:
    build([row(112, 2, catalog=catalog)], catalog)
    info = catalog.info("112:1-112:4")
    assert info.unscored_positions == (0, 1, 2, 3)
    assert info.optional_prefix_positions == (0, 1, 2, 3)
    assert set(info.unscored_reasons.values()) == {"basmala_no_audio (D-022)"}


def test_surah_9_has_no_basmala_prefix(catalog: PassageCatalog) -> None:
    record = only(build([row(9, 1, [1, 2])], catalog))
    assert record.start_position == 0 and not record.follows_unvoiced_basmala
    assert catalog.info(record.passage_id).unscored_positions == ()


def test_row_mapped_onto_basmala_words_is_excluded(catalog: PassageCatalog) -> None:
    result = build([row(112, 1, [1, 2, 3, 4])], catalog)
    assert reasons(result) == [ExclusionReason.UNSCORED_WORDS]
    assert "D-022" in result.exclusions[0].detail


def test_unavailable_ayah_109_1_is_excluded_and_unscored(catalog: PassageCatalog) -> None:
    result = build([row(109, 1, [5, 6, 7])], catalog)
    assert reasons(result) == [ExclusionReason.UNSCORED_WORDS]
    assert "D-023" in result.exclusions[0].detail
    build([row(109, 2, catalog=catalog)], catalog)
    info = catalog.info(catalog.surah_passage_id(109))
    passage = catalog.surah_passage(109)
    unavailable = [p for p, why in info.unscored_reasons.items() if why.startswith("unavailable")]
    assert unavailable == [
        w.passage_word_index for w in passage.words if w.ayah_id == "109:1" and w.word_index > 4
    ]
    assert info.optional_prefix_positions == (0, 1, 2, 3)


# --------------------------------------------------------------------------- exclusions


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (
            lambda c: {k: v for k, v in row(112, 2, catalog=c).items() if k != "word_ids"},
            ExclusionReason.MALFORMED_RECORD,
        ),
        (lambda c: row(112, 2, catalog=c, reciter_id="0"), ExclusionReason.MALFORMED_RECORD),
        (
            lambda c: row(112, 2, catalog=c, dataset_revision="0" * 40),
            ExclusionReason.PROVENANCE_MISMATCH,
        ),
        (
            lambda c: row(112, 2, catalog=c, license_status="APPROVED"),
            ExclusionReason.PROVENANCE_MISMATCH,
        ),
        (
            lambda c: row(112, 2, catalog=c, segment_uid="other"),
            ExclusionReason.PROVENANCE_MISMATCH,
        ),
        (lambda c: row(112, 2, catalog=c, split="dev", reciter=0), ExclusionReason.UNKNOWN_SPLIT),
        (lambda c: row(112, 2, catalog=c, reciter=99), ExclusionReason.UNKNOWN_RECITER),
        (lambda c: row(112, 2, catalog=c, split=TRAIN, reciter=1), ExclusionReason.SPLIT_MISMATCH),
        (
            lambda c: row(112, 2, catalog=c, text_verification="mismatch"),
            ExclusionReason.TEXT_NOT_VERIFIED,
        ),
        (
            lambda c: row(112, 2, catalog=c, source_time_s=[5.0, 4.0]),
            ExclusionReason.INVALID_TIMING,
        ),
        (lambda c: row(112, 2, catalog=c, source_time_s=[5.0]), ExclusionReason.INVALID_TIMING),
        (lambda c: row(112, 2, catalog=c, duration_s=0), ExclusionReason.INVALID_TIMING),
        (lambda c: row(112, 2, []), ExclusionReason.NO_WORD_IDS),
        (lambda c: row(112, 2, [1, 9]), ExclusionReason.UNKNOWN_WORD_ID),
        (
            lambda c: row(112, 2, catalog=c, end_word_id="112:2:1"),
            ExclusionReason.START_END_MISMATCH,
        ),
        (lambda c: row(112, 2, catalog=c, ayah_number=3), ExclusionReason.WORDS_OUTSIDE_AYAH),
        (lambda c: row(2, 255, [1, 3]), ExclusionReason.NON_CONTIGUOUS_WORDS),
        (lambda c: row(2, 255, [3, 2]), ExclusionReason.NON_CONTIGUOUS_WORDS),
    ],
)
def test_each_exclusion_reason(catalog: PassageCatalog, make: Any, reason: ExclusionReason) -> None:
    result = build([make(catalog)], catalog)
    assert result.records == ()
    assert reasons(result) == [reason]
    assert result.exclusions[0].detail
    assert result.report.rows_read == 1 == result.report.total_excluded


def test_quarantined_uid_is_excluded(catalog: PassageCatalog) -> None:
    bad = row(112, 2, catalog=catalog)
    result = build(
        [bad, row(112, 3, catalog=catalog)], catalog, quarantined_uids=[bad["segment_uid"]]
    )
    assert reasons(result) == [ExclusionReason.QUARANTINED]
    assert len(result.records) == 1


def test_duplicate_uid_keeps_first_and_excludes_second(catalog: PassageCatalog) -> None:
    first = row(112, 2, catalog=catalog)
    result = build([first, dict(first)], catalog)
    assert len(result.records) == 1
    assert reasons(result) == [ExclusionReason.DUPLICATE_SEGMENT_UID]


def test_outside_scope_in_mvp_mode(catalog: PassageCatalog) -> None:
    result = build([row(2, 255, [1, 2]), row(112, 2, catalog=catalog)], catalog, scope=Scope.MVP)
    assert reasons(result) == [ExclusionReason.OUTSIDE_SCOPE]
    assert [r.surah_number for r in result.records] == [112]


def test_unsupported_passage_in_juz30_mode(catalog: PassageCatalog) -> None:
    result = build(
        [row(1, 2, catalog=catalog), row(78, 2, catalog=catalog)],
        catalog,
        scope=Scope.MVP,
        passage_mode=PassageMode.JUZ30,
    )
    assert reasons(result) == [ExclusionReason.UNSUPPORTED_PASSAGE]
    record = only(result)
    assert record.passage_id == "78:1-114:6"


def test_target_build_failure_is_recorded(
    catalog: PassageCatalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise UnsupportedCharacterError("\u2603", "synthetic")

    monkeypatch.setattr(ei, "build_ctc_target", fail)
    result = build([row(112, 2, catalog=catalog)], catalog)
    assert reasons(result) == [ExclusionReason.TARGET_BUILD_FAILED]
    assert result.exclusions[0].detail == "UnsupportedCharacterError"


def test_small_timing_discrepancy_is_kept_and_reported(catalog: PassageCatalog) -> None:
    result = build(
        [row(112, 2, catalog=catalog, source_time_s=[10.0, 12.533], duration_s=2.5)], catalog
    )
    record = only(result)
    assert record.timing_discrepancy_s == pytest.approx(0.033)
    assert result.report.timing_discrepancy_over_tolerance[TRAIN] == 1
    assert result.report.max_timing_discrepancy_s == pytest.approx(0.033)


def test_malformed_json_line_is_reported_not_dropped(
    tmp_path: Path, catalog: PassageCatalog
) -> None:
    path = tmp_path / "manifest.jsonl"
    good = row(112, 2, catalog=catalog)
    path.write_text(json.dumps(good) + "\n{not json\n[1, 2]\n\n", encoding="utf-8")
    result = build(list(iter_manifest_rows(path)), catalog)
    assert len(result.records) == 1
    assert reasons(result) == [ExclusionReason.MALFORMED_RECORD] * 2
    assert result.report.rows_read == 3


def test_every_row_is_accounted_for(catalog: PassageCatalog) -> None:
    rows = [
        row(112, 2, catalog=catalog),
        row(112, 3, catalog=catalog, split=VALIDATION),
        row(112, 4, catalog=catalog, split=TEST),
        row(112, 2, catalog=catalog, reciter=99),
        row(112, 2, []),
        row(109, 1, [5]),
    ]
    result = build(rows, catalog)
    report = result.report
    assert report.rows_read == len(rows) == report.total_included + report.total_excluded
    assert dict(report.included) == {TRAIN: 1, VALIDATION: 1, TEST: 1}
    assert report.excluded_by_reason() == {
        "no_word_ids": 1,
        "unknown_reciter": 1,
        "unscored_words": 1,
    }
    summary = report.to_json_dict()
    assert summary["license_status"] == "NOT_APPROVED"
    assert "not an accuracy result" in summary["note"]
    assert set(summary["excluded"]) == {
        "train/no_word_ids",
        "train/unknown_reciter",
        "train/unscored_words",
    }


# --------------------------------------------------------------------------- split integrity


def test_split_assignments_preserved(catalog: PassageCatalog) -> None:
    rows = [
        row(113, 1, catalog=catalog, split=split, reciter=reciter)
        for split, reciters in SPLIT_RECITERS.items()
        for reciter in reciters
    ]
    result = build(rows, catalog)
    assert result.exclusions == ()
    for record in result.records:
        assert record.reciter_id in SPLIT_RECITERS[record.split]
    for split in SPLIT_RECITERS:
        assert sorted(result.report.reciters[split]) == sorted(SPLIT_RECITERS[split])


def test_reciter_in_wrong_split_never_becomes_a_record(catalog: PassageCatalog) -> None:
    rows = [
        row(113, 2, catalog=catalog, split=split, reciter=1) for split in (TRAIN, VALIDATION, TEST)
    ]
    result = build(rows, catalog)
    assert [r.split for r in result.records] == [TEST]
    assert reasons(result) == [ExclusionReason.SPLIT_MISMATCH] * 2


def test_verify_split_integrity_detects_leakage(catalog: PassageCatalog) -> None:
    record = only(build([row(113, 2, catalog=catalog)], catalog))
    leaked = ClipInput(
        **{**record.to_json_dict(), "expected_outcome": record.expected_outcome, "split": TEST}
    )
    with pytest.raises(SplitIntegrityError, match="reciter 0 not in test"):
        verify_split_integrity([leaked])
    with pytest.raises(SplitIntegrityError, match="more than once"):
        verify_split_integrity([record, record])
    other_moshaf = ClipInput(
        **{
            **record.to_json_dict(),
            "expected_outcome": record.expected_outcome,
            "split": TEST,
            "reciter_id": 1,
        }
    )
    with pytest.raises(SplitIntegrityError):
        verify_split_integrity([record, other_moshaf])


def test_allocation_with_shared_reciter_is_refused(catalog: PassageCatalog) -> None:
    bad = {TRAIN: (0, 1), VALIDATION: (4,), TEST: (1,)}
    with pytest.raises(SplitIntegrityError, match="more than one split"):
        build([row(113, 2, catalog=catalog)], catalog, allocation=bad)


def test_summary_allocation_must_match_frozen_allocation(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"allocation": {k: list(v) for k, v in SPLIT_RECITERS.items()}}))
    assert load_and_check_allocation(good) == {k: tuple(v) for k, v in SPLIT_RECITERS.items()}
    moved = {k: list(v) for k, v in SPLIT_RECITERS.items()}
    moved[TEST] = [*moved[TEST], moved[VALIDATION].pop()]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"allocation": moved}))
    with pytest.raises(SplitIntegrityError, match="differs from the frozen allocation"):
        load_and_check_allocation(bad)


# --------------------------------------------------------------------------- determinism


def _mixed_rows(catalog: PassageCatalog) -> list[dict[str, Any]]:
    rows = []
    for split in (TRAIN, VALIDATION, TEST):
        for ayah in range(1, 6):
            rows.append(row(113, ayah, catalog=catalog, split=split))
        rows.append(row(114, 1, catalog=catalog, split=split))
    rows.append(row(112, 2, []))
    rows.append(row(113, 2, catalog=catalog, reciter=99))
    return rows


def test_build_is_deterministic_and_order_independent(catalog: PassageCatalog) -> None:
    rows = _mixed_rows(catalog)
    first = build(rows, catalog)
    shuffled = list(rows)
    random.Random(3).shuffle(shuffled)
    second = build(shuffled, catalog)
    assert first.records == second.records
    assert first.exclusions == second.exclusions
    assert first.report.digest == second.report.digest
    assert [r.sort_key for r in first.records] == sorted(r.sort_key for r in first.records)


def test_digest_changes_with_inventory_and_inputs(catalog: PassageCatalog) -> None:
    rows = _mixed_rows(catalog)
    base = build(rows, catalog).report.digest
    assert build(rows, catalog, inventory=LETTERS_DIACRITICS_V1).report.digest != base
    assert build(rows[:-3], catalog).report.digest != base


def test_keep_records_false_gives_same_report(catalog: PassageCatalog) -> None:
    rows = _mixed_rows(catalog)
    seen: list[ClipInput] = []
    lean = build(rows, catalog, keep_records=False, on_record=seen.append)
    full = build(rows, catalog)
    assert lean.records == ()
    assert lean.report.digest == full.report.digest
    assert sorted(seen, key=lambda r: r.sort_key) == list(full.records)


# --------------------------------------------------------------------------- D-027 identical Ayahs

WITHIN_SURAH_PAIRS = [("83:9", "83:20"), ("83:23", "83:35"), ("84:2", "84:5"), ("109:3", "109:5")]
CROSS_SURAH_PAIRS = [("79:33", "80:32"), ("82:13", "83:22")]


def _ayah_row(catalog: PassageCatalog, ayah_id: str, **kwargs: Any) -> dict[str, Any]:
    surah, ayah = (int(x) for x in ayah_id.split(":"))
    return row(surah, ayah, catalog=catalog, **kwargs)


@pytest.mark.parametrize("pair", WITHIN_SURAH_PAIRS)
def test_within_surah_identical_copies_expect_uncertain(
    catalog: PassageCatalog, pair: tuple[str, str]
) -> None:
    result = build([_ayah_row(catalog, ayah_id) for ayah_id in pair], catalog)
    assert len(result.records) == 2
    for record in result.records:
        assert record.expected_outcome is ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH
        assert record.identical_copy_ayahs == pair
    assert result.report.expected_uncertain[TRAIN] == 2
    assert pair in catalog.info(result.records[0].passage_id).identical_ayah_groups


@pytest.mark.parametrize("pair", WITHIN_SURAH_PAIRS + CROSS_SURAH_PAIRS)
def test_all_six_pairs_expect_uncertain_in_juz30_passage(
    catalog: PassageCatalog, pair: tuple[str, str]
) -> None:
    result = build(
        [_ayah_row(catalog, ayah_id) for ayah_id in pair], catalog, passage_mode=PassageMode.JUZ30
    )
    assert len(result.records) == 2
    for record in result.records:
        assert record.passage_id == "78:1-114:6"
        assert record.expected_outcome is ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH
        assert record.identical_copy_ayahs == pair
    assert result.records[0].positions != result.records[1].positions
    assert result.records[0].word_ids != result.records[1].word_ids


@pytest.mark.parametrize("pair", CROSS_SURAH_PAIRS)
def test_cross_surah_pairs_not_ambiguous_in_single_surah_passages(
    catalog: PassageCatalog, pair: tuple[str, str]
) -> None:
    result = build([_ayah_row(catalog, ayah_id) for ayah_id in pair], catalog)
    assert len(result.records) == 2
    for record in result.records:
        assert record.expected_outcome is ExpectedOutcome.POSITION
        assert record.identical_copy_ayahs == ()


def test_partial_clip_inside_a_copy_is_uncertain(catalog: PassageCatalog) -> None:
    record = only(build([row(84, 2, [1, 2])], catalog))
    assert record.expected_outcome is ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH
    assert record.identical_copy_ayahs == ("84:2", "84:5")


def test_clip_outside_copies_expects_position(catalog: PassageCatalog) -> None:
    record = only(build([row(84, 3, catalog=catalog)], catalog))
    assert record.expected_outcome is ExpectedOutcome.POSITION


# --------------------------------------------------------------------------- T2 streams


def _surah_rows(
    catalog: PassageCatalog, surah: int, ayahs: list[int], **kwargs: Any
) -> list[dict[str, Any]]:
    return [row(surah, a, catalog=catalog, **kwargs) for a in ayahs]


def test_t2_streams_group_and_order_clips(catalog: PassageCatalog) -> None:
    rows = _surah_rows(catalog, 113, [3, 1, 2, 5]) + _surah_rows(catalog, 113, [1, 2], split=TEST)
    rows += _surah_rows(catalog, 114, [1])
    records = build(rows, catalog).records
    streams = build_t2_streams(records)
    assert [(s.split, s.reciter_id, s.surah_number) for s in streams] == [
        (TRAIN, 0, 113),
        (TEST, 1, 113),
    ]
    train = streams[0]
    assert train.variant is StreamVariant.BASE
    assert [c.relation for c in train.clips] == [
        BoundaryRelation.FIRST,
        BoundaryRelation.CONTIGUOUS,
        BoundaryRelation.CONTIGUOUS,
        BoundaryRelation.GAP,
    ]
    ayah4 = ayah_word_count(catalog, 113, 4)
    assert train.clips[3].gap_words == ayah4
    assert train.boundary_reference_positions == tuple(c.end_position for c in train.clips)
    passage = catalog.surah_passage(113)
    assert passage.position_to_word_id[train.boundary_reference_positions[-1]].startswith("113:5:")


def test_t2_overlap_marks_a_restart(catalog: PassageCatalog) -> None:
    rows = [row(2, 255, [1, 2, 3, 4]), row(2, 255, [3, 4, 5, 6])]
    stream = build_t2_streams(build(rows, catalog).records)[0]
    assert [c.relation for c in stream.clips] == [BoundaryRelation.FIRST, BoundaryRelation.OVERLAP]


def test_t2_streams_never_mix_mushafs_or_splits(catalog: PassageCatalog) -> None:
    rows = _surah_rows(catalog, 113, [1, 2]) + _surah_rows(catalog, 113, [3, 4], moshaf_id="0.1")
    rows += _surah_rows(catalog, 113, [1, 2], split=VALIDATION)
    records = build(rows, catalog).records
    streams = build_t2_streams(records)
    assert len(streams) == 3
    by_uid = {r.segment_uid: r for r in records}
    for stream in streams:
        assert {(by_uid[u].split, by_uid[u].moshaf_id) for u in stream.segment_uids} == {
            (stream.split, stream.moshaf_id)
        }
    verify_split_integrity(records, streams=streams)


def test_t2_variants_are_deterministic_and_valid(catalog: PassageCatalog) -> None:
    rows = _surah_rows(catalog, 80, list(range(1, 15)))
    records = build(rows, catalog).records
    first, skips = build_t2_variants(records, seed=11)
    again, _ = build_t2_variants(records, seed=11)
    assert first == again and skips == []
    kinds = {s.variant: s for s in first}
    assert set(kinds) == {StreamVariant.SKIP, StreamVariant.SUBSTITUTE, StreamVariant.RESTART}
    base_uids = [r.segment_uid for r in records]
    skipped = kinds[StreamVariant.SKIP]
    assert len(skipped.clips) == len(records) - 1
    assert skipped.segment_uids[0] == base_uids[0] and skipped.segment_uids[-1] == base_uids[-1]
    assert any(c.relation is BoundaryRelation.GAP for c in skipped.clips)
    sub = kinds[StreamVariant.SUBSTITUTE]
    assert len(sub.clips) == len(records) and sub.edited_index is not None
    replaced_uid = sub.segment_uids[sub.edited_index]
    replacement = next(r for r in records if r.segment_uid == replaced_uid)
    original = records[sub.edited_index]
    assert replacement.ayah_number != original.ayah_number
    assert (replacement.reciter_id, replacement.moshaf_id) == (
        original.reciter_id,
        original.moshaf_id,
    )
    assert sub.boundary_reference_positions[sub.edited_index] == replacement.end_position
    restart = kinds[StreamVariant.RESTART]
    assert len(restart.clips) == len(records) + 1
    assert restart.clips[restart.edited_index].relation is BoundaryRelation.BACKWARD
    verify_split_integrity(records, streams=first)


def test_t2_variants_depend_on_seed(catalog: PassageCatalog) -> None:
    records = build(_surah_rows(catalog, 80, list(range(1, 20))), catalog).records
    outcomes = {
        tuple(s.edit_detail for s in build_t2_variants(records, seed=seed)[0]) for seed in range(6)
    }
    assert len(outcomes) > 1


def test_t2_small_groups_are_reported_not_dropped(catalog: PassageCatalog) -> None:
    records = build(_surah_rows(catalog, 113, [1, 2]), catalog).records
    variants, skips = build_t2_variants(records, seed=1)
    assert variants == []
    assert {s.variant for s in skips} == {
        StreamVariant.SKIP,
        StreamVariant.SUBSTITUTE,
        StreamVariant.RESTART,
    }
    assert all("fewer than 3" in s.reason for s in skips)


def test_t2_substitute_skipped_without_distant_ayah(catalog: PassageCatalog) -> None:
    records = build(_surah_rows(catalog, 113, [1, 2, 3]), catalog).records
    variants, skips = build_t2_variants(records, seed=2)
    assert StreamVariant.SUBSTITUTE not in {v.variant for v in variants}
    assert [s.variant for s in skips] == [StreamVariant.SUBSTITUTE]


# --------------------------------------------------------------------------- T3 off-passage


def test_t3_negative_is_another_passage_without_the_clip_text(catalog: PassageCatalog) -> None:
    records = build(_surah_rows(catalog, 113, [1, 2, 3], split=VALIDATION), catalog).records
    pairs, skips = build_t3_inputs(records, catalog=catalog)
    assert skips == [] and len(pairs) == 3
    for pair in pairs:
        assert pair.true_passage_id == "113:1-113:5"
        assert pair.negative_passage_id != pair.true_passage_id
        assert pair.split == VALIDATION and pair.reciter_id == RECITER[VALIDATION]
        assert pair.expected == "NOT_POSITION_AVAILABLE"
    assert pairs == build_t3_inputs(records, catalog=catalog)[0]
    verify_split_integrity(records, off_passage=pairs)


def test_t3_rejects_a_passage_containing_the_clip_text(catalog: PassageCatalog) -> None:
    record = only(build([row(79, 33, catalog=catalog)], catalog))
    pairs, skips = build_t3_inputs([record], catalog=catalog, candidate_surahs=[79, 80, 81])
    assert skips == []
    assert pairs[0].negative_passage_id == catalog.surah_passage_id(81)
    pairs, skips = build_t3_inputs([record], catalog=catalog, candidate_surahs=[79, 80])
    assert pairs == []
    assert skips[0].reason == "clip text occurs in every candidate"


def test_t3_skips_non_mvp_clips_explicitly(catalog: PassageCatalog) -> None:
    record = only(build([row(2, 255, [1, 2])], catalog))
    pairs, skips = build_t3_inputs([record], catalog=catalog)
    assert pairs == [] and skips[0].reason == "not an MVP clip"


# --------------------------------------------------------------------------- metadata only


def test_module_reads_no_audio() -> None:
    source = Path(ei.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    audio_modules = {
        "soundfile",
        "librosa",
        "torchaudio",
        "wave",
        "audioread",
        "pydub",
        "datasets",
        "torch",
    }
    assert not imported & audio_modules
    for marker in (".wav", ".mp3", ".flac", ".ogg", "audio_path", "array"):
        assert marker not in source


def test_records_carry_no_audio_fields(catalog: PassageCatalog) -> None:
    record = only(build([row(112, 2, catalog=catalog)], catalog))
    fields = set(record.to_json_dict())
    assert not fields & {"audio", "array", "path", "samples", "sampling_rate", "waveform"}
    json.dumps(record.to_json_dict(), ensure_ascii=False)


def test_cli_runs_on_synthetic_files_and_refuses_data_output(
    tmp_path: Path, catalog: PassageCatalog
) -> None:
    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        "\n".join(json.dumps(r) for r in _surah_rows(catalog, 113, [1, 2])) + "\n", encoding="utf-8"
    )
    summary = tmp_path / "s.json"
    summary.write_text(json.dumps({"allocation": {k: list(v) for k, v in SPLIT_RECITERS.items()}}))
    output = tmp_path / "out" / "report.json"
    args = [
        "--manifest",
        str(manifest),
        "--summary",
        str(summary),
        "--quarantine",
        str(tmp_path / "none"),
    ]
    assert ei.main([*args, "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["included"][TRAIN] == 2 and report["rows_read"] == 2
    with pytest.raises(SystemExit, match="under data/"):
        ei.main([*args, "--output", str(tmp_path / "data" / "report.json")])
