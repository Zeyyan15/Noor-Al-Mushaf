"""Tests for the text-only Muaalem Annotated v3 adapter.

Row data comes verbatim (audio column removed) from Dataset Viewer API responses for revision
8e3fe50; see ``ml/tests/fixtures/mualem_rows_8e3fe50.json`` for the source of each row.
"""

from __future__ import annotations

import gzip
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from ml.data.mualem_adapter import (
    BASMALA_WORD_COUNT,
    DATASET_ID,
    DATASET_REVISION,
    LICENSE_STATUS,
    NoorSegmentRecord,
    QuarantineRecord,
    adapt_segment_row,
    adapt_segment_rows,
    basmala_word_offset,
    get_ayah_word_index,
    iter_saved_api_rows,
    main,
    make_segment_uid,
    record_to_dict,
    segment_passage_positions,
    verify_two_ayah_span,
    write_jsonl,
)
from ml.data.quran_passages import assemble_passage

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mualem_rows_8e3fe50.json"
# The fixture holds verbatim dataset rows, so it is kept out of Git (D-043 does not
# cover redistribution). Without the local research copy these tests cannot run.
if not FIXTURE_PATH.exists():  # pragma: no cover
    pytest.skip(
        "Muaalem row fixture not present (kept out of Git; dataset rows)",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def fixture_rows() -> dict[tuple[str, str], dict[str, Any]]:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert payload["dataset_revision"] == DATASET_REVISION
    return {(item["config"], item["row"]["segment_index"]): item["row"] for item in payload["rows"]}


def row(rows: dict[tuple[str, str], dict[str, Any]], config: str, segment: str) -> dict[str, Any]:
    return deepcopy(rows[(config, segment)])


def accepted(outcome: NoorSegmentRecord | QuarantineRecord) -> NoorSegmentRecord:
    assert isinstance(outcome, NoorSegmentRecord), outcome
    return outcome


def quarantined(outcome: NoorSegmentRecord | QuarantineRecord) -> QuarantineRecord:
    assert isinstance(outcome, QuarantineRecord), outcome
    return outcome


# --- Basmala rule (D-017) -------------------------------------------------------------------


def test_basmala_offset_rule() -> None:
    assert basmala_word_offset(1, 1) == 0
    assert basmala_word_offset(9, 1) == 0
    assert basmala_word_offset(2, 1) == BASMALA_WORD_COUNT
    assert basmala_word_offset(114, 1) == BASMALA_WORD_COUNT
    assert basmala_word_offset(2, 2) == 0


def test_tanzil_ayah_one_starts_with_basmala_where_offset_applies() -> None:
    index = get_ayah_word_index()
    basmala_tail = [w.display_text for w in index[(1, 1)][1:4]]
    checked = 0
    for (surah, ayah), words in index.items():
        if basmala_word_offset(surah, ayah):
            assert len(words) > BASMALA_WORD_COUNT
            assert [w.display_text for w in words[1:4]] == basmala_tail, f"{surah}:{ayah}"
            checked += 1
    assert checked == 112


def test_basmala_offset_maps_2_1_to_word_five(fixture_rows) -> None:
    record = accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", "002.0001")))
    assert record.word_ids == ("2:1:5",)
    assert record.basmala_offset == 4


def test_surah_one_has_no_offset(fixture_rows) -> None:
    record = accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", "001.0001")))
    assert record.word_ids == ("1:1:1", "1:1:2", "1:1:3", "1:1:4")
    assert record.basmala_offset == 0


# --- Accepted single-Ayah clips ------------------------------------------------------------


def test_partial_ayah_clips_are_end_exclusive_and_contiguous(fixture_rows) -> None:
    first = accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", "002.0002")))
    second = accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", "002.0003")))
    assert first.word_ids == tuple(f"2:2:{i}" for i in range(1, 6))
    assert second.word_ids == ("2:2:6", "2:2:7")
    assert (first.start_word_id, first.end_word_id) == ("2:2:1", "2:2:5")


def test_record_fields_and_provenance(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0001")
    record = accepted(adapt_segment_row(source))
    assert record.segment_kind == "quran"
    assert record.text_verification == "exact_match"
    assert record.segment_uid == f"{DATASET_ID}@{DATASET_REVISION}:0.0:112.0001"
    assert record.audio_ref.dataset_revision == DATASET_REVISION
    assert record.audio_ref.segment_index == "112.0001"
    assert record.license_status == LICENSE_STATUS == "NOT_APPROVED"
    assert record.word_timing is None
    assert record.source_time_s == tuple(float(t) for t in source["timestamp_seconds"])
    assert record.annotations.dataset_uthmani == source["uthmani"]
    assert record.annotations.phonemes == source["phonemes"]
    assert record.word_ids == ("112:1:5", "112:1:6", "112:1:7", "112:1:8")


def test_canonical_text_comes_from_tanzil_not_dataset(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0002")
    record = accepted(adapt_segment_row(source))
    index = get_ayah_word_index()
    assert [w.word_id for w in index[(112, 2)]] == list(record.word_ids)
    words = {w.word_id: w.display_text for w in index[(112, 2)]}
    assert " ".join(words[w] for w in record.word_ids) == source["uthmani"]
    # A dataset text that differs from Tanzil is rejected, never adopted.
    source["uthmani"] = source["uthmani"].replace("ٱ", "ا")
    assert quarantined(adapt_segment_row(source)).reason == "text_mismatch"


def test_trailing_whitespace_is_ignored_in_comparison(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "020.0011")
    assert source["uthmani"].endswith(" ")
    record = accepted(adapt_segment_row(source))
    assert record.word_ids == ("20:11:1", "20:11:2", "20:11:3", "20:11:4")
    assert record.annotations.dataset_uthmani == source["uthmani"]


def test_leading_whitespace_is_also_ignored(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0003")
    source["uthmani"] = "  " + source["uthmani"]
    accepted(adapt_segment_row(source))


def test_internal_whitespace_difference_is_a_mismatch(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0003")
    source["uthmani"] = source["uthmani"].replace(" ", "  ", 1)
    assert quarantined(adapt_segment_row(source)).reason == "text_mismatch"


# --- Non-Quran clips -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("segment", "flag"), [("001.0000", "istiaatha"), ("112.0000", "bismillah")]
)
def test_non_quran_clips_have_no_word_ids(fixture_rows, segment: str, flag: str) -> None:
    record = accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", segment)))
    assert record.segment_kind == "non_quran"
    assert record.word_ids == ()
    assert record.start_word_id is None and record.end_word_id is None
    assert record.text_verification == "not_applicable"
    assert record.non_quran_flags[flag] is True


def test_span_on_non_quran_row_is_quarantined(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "001.0000")
    source["start_span"] = {"sura_idx": 1, "aya_idx": 1, "imlaey": 0, "uthmani": 0}
    source["end_span"] = {"sura_idx": 1, "aya_idx": 1, "imlaey": 1, "uthmani": 1}
    assert quarantined(adapt_segment_row(source)).reason == "span_unexpected"


def test_missing_span_on_quran_row_is_quarantined(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0001")
    source["start_span"] = None
    assert quarantined(adapt_segment_row(source)).reason == "span_missing"


# --- Quarantine (D-019): real defective rows -----------------------------------------------


def test_out_of_range_offset_is_quarantined_not_corrected(fixture_rows) -> None:
    outcome = quarantined(adapt_segment_row(row(fixture_rows, "moshaf_0.0", "073.0001")))
    assert outcome.reason == "word_offset_out_of_range"
    assert outcome.segment_uid == make_segment_uid("0.0", "073.0001")
    assert "73:1" in outcome.detail


@pytest.mark.parametrize(
    ("config", "segment"),
    [
        ("moshaf_0.1", "022.0001"),  # end offset one too high
        ("moshaf_0.0", "004.0002"),  # start offset one too high
        ("moshaf_7.0", "028.0000"),  # Basmala words in text, not in span
    ],
)
def test_real_text_mismatches_are_quarantined(fixture_rows, config: str, segment: str) -> None:
    outcome = quarantined(adapt_segment_row(row(fixture_rows, config, segment)))
    assert outcome.reason == "text_mismatch"
    assert outcome.segment_index == segment


def test_unknown_ayah_is_quarantined(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0002")
    source["start_span"]["aya_idx"] = source["end_span"]["aya_idx"] = 9
    assert quarantined(adapt_segment_row(source)).reason == "unknown_ayah"


@pytest.mark.parametrize("missing", ["segment_index", "uthmani", "has_quran", "start_span"])
def test_missing_required_field_is_malformed(fixture_rows, missing: str) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0001")
    del source[missing]
    outcome = quarantined(adapt_segment_row(source))
    assert outcome.reason == "malformed_row"
    assert missing in outcome.detail


def test_wrong_type_is_malformed(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0001")
    source["start_span"]["uthmani"] = "0"
    assert quarantined(adapt_segment_row(source)).reason == "malformed_row"


# --- Multi-Ayah spans (D-020) --------------------------------------------------------------


def test_two_ayah_span_is_quarantined_pending_validation(fixture_rows) -> None:
    outcome = quarantined(adapt_segment_row(row(fixture_rows, "moshaf_0.3", "107.0004")))
    assert outcome.reason == "two_ayah_pending_validation"


def test_verify_two_ayah_span_reports_match_without_accepting(fixture_rows) -> None:
    matches, word_ids, detail = verify_two_ayah_span(row(fixture_rows, "moshaf_0.3", "107.0004"))
    assert matches is True and detail == "exact_match"
    assert word_ids == ("107:4:1", "107:4:2", "107:5:1", "107:5:2", "107:5:3", "107:5:4", "107:5:5")


def test_three_or_more_ayah_span_is_excluded(fixture_rows) -> None:
    outcome = quarantined(adapt_segment_row(row(fixture_rows, "moshaf_19.0", "070.0037")))
    assert outcome.reason == "multi_ayah_unsupported"


def test_cross_surah_span_is_quarantined(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "112.0001")
    source["end_span"]["sura_idx"] = 113
    assert quarantined(adapt_segment_row(source)).reason == "cross_surah_span"


# --- Passage positions ---------------------------------------------------------------------


def test_segment_positions_in_juz30_passage(fixture_rows) -> None:
    passage = assemble_passage(78, 1, 114, 6)
    records = [
        accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", f"112.000{i}")))
        for i in range(1, 5)
    ]
    positions = [p for record in records for p in segment_passage_positions(record, passage)]
    # Surah 112 (Basmala + 15 Ayah words) occupies a contiguous block in the passage.
    assert positions == list(range(positions[0], positions[0] + 15))
    assert passage.position_to_word_id[positions[0] - 4] == "112:1:1"


def test_segment_positions_reject_non_quran_and_outside_words(fixture_rows) -> None:
    passage = assemble_passage(1, 1, 1, 7)
    basmala = accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", "112.0000")))
    with pytest.raises(ValueError):
        segment_passage_positions(basmala, passage)
    outside = accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", "112.0001")))
    with pytest.raises(KeyError):
        segment_passage_positions(outside, passage)


# --- Batch, serialisation, CLI -------------------------------------------------------------


def test_adapt_segment_rows_counts(fixture_rows) -> None:
    result = adapt_segment_rows(deepcopy(list(fixture_rows.values())))
    assert result.counts["rows"] == 17
    assert result.counts["accepted:quran"] == 9
    assert result.counts["accepted:non_quran"] == 2
    assert result.counts["quarantined:text_mismatch"] == 3
    assert result.counts["quarantined:word_offset_out_of_range"] == 1
    assert result.counts["quarantined:two_ayah_pending_validation"] == 1
    assert result.counts["quarantined:multi_ayah_unsupported"] == 1


def test_records_serialise_to_json(tmp_path: Path, fixture_rows) -> None:
    result = adapt_segment_rows(deepcopy(list(fixture_rows.values())))
    path = write_jsonl([*result.records, *result.quarantined], tmp_path / "out.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 17
    first = json.loads(lines[0])
    assert first["license_status"] == "NOT_APPROVED"
    assert first["word_timing"] is None
    assert isinstance(record_to_dict(result.quarantined[0])["reason"], str)


def test_adapter_does_not_mutate_input(fixture_rows) -> None:
    source = row(fixture_rows, "moshaf_0.0", "020.0011")
    before = deepcopy(source)
    adapt_segment_row(source)
    assert source == before


def test_cli_reads_saved_pages_and_drops_audio(tmp_path: Path, fixture_rows) -> None:
    pages = tmp_path / "rows" / "moshaf_0.0"
    pages.mkdir(parents=True)
    items = [
        {"row_idx": i, "row": {**row(fixture_rows, "moshaf_0.0", seg), "audio": [{"src": "x"}]}}
        for i, seg in enumerate(["112.0000", "112.0001", "073.0001"])
    ]
    with gzip.open(pages / "000000.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"rows": items}, handle, ensure_ascii=False)
    assert all("audio" not in r for r in iter_saved_api_rows(tmp_path / "rows"))

    out = tmp_path / "out"
    assert main(["--responses-dir", str(tmp_path / "rows"), "--output-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["counts"] == {
        "accepted:non_quran": 1,
        "accepted:quran": 1,
        "quarantined:word_offset_out_of_range": 1,
        "rows": 3,
    }
    assert summary["license_status"] == "NOT_APPROVED"
    assert len((out / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_phonetics_can_be_left_out_of_serialised_records(fixture_rows) -> None:
    record = accepted(adapt_segment_row(row(fixture_rows, "moshaf_0.0", "112.0001")))
    full = record_to_dict(record)
    slim = record_to_dict(record, include_phonetics=False)
    assert {"phonemes", "sifat"} <= set(full["annotations"])
    assert not {"phonemes", "sifat"} & set(slim["annotations"])
    assert slim["word_ids"] == full["word_ids"]
    assert slim["annotations"]["dataset_uthmani"] == full["annotations"]["dataset_uthmani"]
