"""Tests for the fixed reciter-disjoint Muaalem split manifest.

Unit tests use small synthetic adapter records with real Phase 1 word IDs. The last group checks
the generated manifest summary for the real adapter output, and is skipped when it is absent.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from ml.data.mualem_adapter import DATASET_ID, DATASET_REVISION, DEFAULT_OUTPUT_DIR
from ml.data.mualem_split import (
    MANIFEST_FIELDS,
    MANIFEST_FILENAME,
    RECITER_SPLIT,
    SPLIT_RECITERS,
    SUMMARY_FILENAME,
    UNAVAILABLE_MVP_AYAHS,
    ManifestError,
    build_manifest,
    generate,
    sha256_file,
    validate_manifest,
)

EXPECTED_COUNTS = {"train": 208_573, "validation": 31_730, "test": 42_145}

RECITER_MUSHAFS = {
    0: ("0.0", "0.1", "0.2", "0.3"),
    1: ("1.0",),
    2: ("2.0", "2.1"),
    3: ("3.0",),
    4: ("4.0",),
    5: ("5.0",),
    6: ("6.0",),
    7: ("7.0",),
    8: ("8.0",),
    9: ("9.0",),
    11: ("11.0",),
    12: ("12.0",),
    13: ("13.0",),
    19: ("19.0",),
    22: ("22.0",),
    24: ("24.0",),
    25: ("25.0",),
    26: ("26.0", "26.1"),
    27: ("27.0",),
    28: ("28.0",),
    29: ("29.0",),
    30: ("30.0",),
}


def quran_record(
    reciter: int, moshaf: str, segment: str, surah: int, ayah: int, words: range
) -> dict[str, Any]:
    word_ids = [f"{surah}:{ayah}:{i}" for i in words]
    return {
        "segment_uid": f"{DATASET_ID}@{DATASET_REVISION}:{moshaf}:{segment}",
        "audio_ref": {
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "moshaf_id": moshaf,
            "segment_index": segment,
        },
        "reciter_id": reciter,
        "moshaf_id": moshaf,
        "segment_kind": "quran",
        "non_quran_flags": {"istiaatha": False, "bismillah": False, "sadaka": False},
        "surah_number": surah,
        "ayah_number": ayah,
        "start_word_id": word_ids[0],
        "end_word_id": word_ids[-1],
        "word_ids": word_ids,
        "basmala_offset": 4 if ayah == 1 and surah not in (1, 9) else 0,
        "source_time_s": [1.0, 4.5],
        "duration_s": 3.5,
        "text_verification": "exact_match",
        "annotations": {"dataset_uthmani": "x", "asr_transcript": "x", "match_ratio": 1.0},
        "license_status": "NOT_APPROVED",
        "word_timing": None,
    }


def non_quran_record(reciter: int, moshaf: str, segment: str, flag: str) -> dict[str, Any]:
    record = quran_record(reciter, moshaf, segment, 112, 2, range(1, 3))
    record.update(
        segment_kind="non_quran",
        surah_number=None,
        ayah_number=None,
        start_word_id=None,
        end_word_id=None,
        word_ids=[],
        basmala_offset=0,
        text_verification="not_applicable",
    )
    record["non_quran_flags"] = {
        "istiaatha": False,
        "bismillah": False,
        "sadaka": False,
        flag: True,
    }
    return record


@pytest.fixture()
def records() -> list[dict[str, Any]]:
    """One Basmala clip, one Isti'adha clip and two Quran clips for every Mushaf of every reciter."""
    out: list[dict[str, Any]] = []
    for reciter, mushafs in RECITER_MUSHAFS.items():
        for moshaf in mushafs:
            out.append(non_quran_record(reciter, moshaf, "001.0000", "istiaatha"))
            out.append(quran_record(reciter, moshaf, "001.0001", 1, 1, range(1, 5)))
            out.append(non_quran_record(reciter, moshaf, "112.0000", "bismillah"))
            out.append(quran_record(reciter, moshaf, "112.0001", 112, 1, range(5, 9)))
    return out


def numbered(records: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return list(enumerate(records, start=1))


def accepted_uids(records: list[dict[str, Any]]) -> dict[str, int]:
    return {r["segment_uid"]: n for n, r in numbered(records) if r["segment_kind"] == "quran"}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return path


# 1, 4, 5: assignment, reciter and Mushaf disjointness ----------------------------------------


def test_allocation_is_the_approved_allocation_a() -> None:
    assert SPLIT_RECITERS["train"] == (0, 2, 3, 6, 7, 9, 11, 13, 19, 22, 25, 26, 28, 29, 30)
    assert SPLIT_RECITERS["validation"] == (4, 12, 27)
    assert SPLIT_RECITERS["test"] == (1, 5, 8, 24)
    assert sorted(RECITER_SPLIT) == sorted(RECITER_MUSHAFS)  # all 22 reciters, once each


def test_every_accepted_quran_record_assigned_exactly_once(records) -> None:
    build = build_manifest(numbered(records))
    uids = [e["segment_uid"] for e in build.entries]
    assert sorted(uids) == sorted(accepted_uids(records))
    assert len(uids) == len(set(uids))
    validate_manifest(build.entries, accepted_quran_uids=accepted_uids(records))


def test_all_mushafs_of_a_reciter_share_its_split(records) -> None:
    build = build_manifest(numbered(records))
    for entry in build.entries:
        assert entry["split"] == RECITER_SPLIT[entry["reciter_id"]]
    splits_by_moshaf: dict[str, set[str]] = {}
    for entry in build.entries:
        splits_by_moshaf.setdefault(entry["moshaf_id"], set()).add(entry["split"])
    assert {m: len(s) for m, s in splits_by_moshaf.items()} == {
        m: 1 for ms in RECITER_MUSHAFS.values() for m in ms
    }
    assert {e["moshaf_id"] for e in build.entries if e["reciter_id"] == 0} == set(
        RECITER_MUSHAFS[0]
    )


def test_reciter_in_two_splits_is_rejected(records) -> None:
    entries = [dict(e) for e in build_manifest(numbered(records)).entries]
    victim = next(e for e in entries if e["reciter_id"] == 1)
    victim["split"] = "train"
    with pytest.raises(ManifestError, match="reciter 1"):
        validate_manifest(entries)


def test_unknown_reciter_is_rejected(records) -> None:
    records[1]["reciter_id"] = 99
    with pytest.raises(ManifestError, match="reciter 99"):
        build_manifest(numbered(records))


# 2, 3, 10: exclusions and Basmala ---------------------------------------------------------------


def test_non_quran_records_are_excluded(records) -> None:
    build = build_manifest(numbered(records))
    assert build.excluded["non_quran"] == 2 * sum(len(m) for m in RECITER_MUSHAFS.values())
    assert all(e["segment_index"] not in ("001.0000", "112.0000") for e in build.entries)


def test_quarantined_record_in_manifest_is_rejected(records) -> None:
    build = build_manifest(numbered(records))
    with pytest.raises(ManifestError, match="quarantined"):
        validate_manifest(build.entries, quarantined_uids=[build.entries[0]["segment_uid"]])


def test_separate_basmala_clips_are_never_mapped(records) -> None:
    build = build_manifest(numbered(records))
    basmala_uids = {r["segment_uid"] for r in records if r["non_quran_flags"]["bismillah"]}
    assert basmala_uids
    assert basmala_uids.isdisjoint(e["segment_uid"] for e in build.entries)


def test_entry_mapped_to_basmala_word_ids_is_rejected(records) -> None:
    records.append(quran_record(1, "1.0", "112.0099", 112, 1, range(1, 5)))  # 112:1:1-4 = Basmala
    with pytest.raises(ManifestError, match="Basmala"):
        validate_manifest(build_manifest(numbered(records)).entries)


def test_al_fatiha_basmala_ayah_is_allowed(records) -> None:
    # 1:1 *is* the Basmala Ayah of Al-Fatiha; its words are ordinary Quran words.
    entries = build_manifest(numbered(records)).entries
    assert any(e["word_ids"] == ["1:1:1", "1:1:2", "1:1:3", "1:1:4"] for e in entries)
    validate_manifest(entries)


# 7: determinism ---------------------------------------------------------------------------------


def test_generation_is_deterministic(tmp_path: Path, records) -> None:
    segments = write_jsonl(tmp_path / "segments.jsonl", records)
    quarantine = write_jsonl(tmp_path / "quarantine.jsonl", [])
    first = generate(segments, quarantine, tmp_path / "a")
    shuffled = write_jsonl(tmp_path / "segments2.jsonl", list(reversed(records)))
    second = generate(segments, quarantine, tmp_path / "b")
    assert (tmp_path / "a" / MANIFEST_FILENAME).read_bytes() == (
        tmp_path / "b" / MANIFEST_FILENAME
    ).read_bytes()
    assert (tmp_path / "a" / SUMMARY_FILENAME).read_bytes() == (
        tmp_path / "b" / SUMMARY_FILENAME
    ).read_bytes()
    assert first == second
    # Input order does not change the order of entries (only their source_line references).
    reordered = generate(shuffled, quarantine, tmp_path / "c")
    lines_a = (tmp_path / "a" / MANIFEST_FILENAME).read_text(encoding="utf-8").splitlines()
    lines_c = (tmp_path / "c" / MANIFEST_FILENAME).read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["segment_uid"] for x in lines_a] == [
        json.loads(x)["segment_uid"] for x in lines_c
    ]
    assert reordered["splits"] == first["splits"]


# 8, 9, 12: provenance, word IDs, revision -------------------------------------------------------


def test_entries_reference_accepted_source_lines(records) -> None:
    build = build_manifest(numbered(records))
    for entry in build.entries:
        source = records[entry["source_line"] - 1]
        assert source["segment_uid"] == entry["segment_uid"]
        assert source["segment_kind"] == "quran"
        assert entry["word_ids"] == source["word_ids"]
    wrong = [dict(e) for e in build.entries]
    wrong[0]["source_line"] += 1
    with pytest.raises(ManifestError, match="not an accepted Quran record"):
        validate_manifest(wrong, accepted_quran_uids=accepted_uids(records))


def test_missing_accepted_record_is_detected(records) -> None:
    entries = build_manifest(numbered(records)).entries[1:]
    with pytest.raises(ManifestError, match="missing from the manifest"):
        validate_manifest(entries, accepted_quran_uids=accepted_uids(records))


def test_word_ids_must_resolve_in_phase1_corpus(records) -> None:
    records.append(quran_record(1, "1.0", "001.0099", 1, 8, range(1, 3)))  # 1:8 does not exist
    with pytest.raises(ManifestError, match="not in the Phase 1 corpus"):
        validate_manifest(build_manifest(numbered(records)).entries)


def test_manifest_records_dataset_revision_and_no_payloads(records) -> None:
    build = build_manifest(numbered(records))
    for entry in build.entries:
        assert entry["dataset_id"] == DATASET_ID
        assert entry["dataset_revision"] == DATASET_REVISION
        assert set(entry) == set(MANIFEST_FIELDS)
        assert not {"audio", "annotations", "phonemes", "sifat"} & set(entry)
    wrong = [dict(e) for e in build.entries]
    wrong[0]["dataset_revision"] = "0" * 40
    with pytest.raises(ManifestError, match="revision"):
        validate_manifest(wrong)


# 6: expected counts -----------------------------------------------------------------------------


def test_expected_count_mismatch_is_reported(records) -> None:
    entries = build_manifest(numbered(records)).entries
    with pytest.raises(ManifestError, match="split train"):
        validate_manifest(entries, expected_counts={"train": 1, "validation": 6, "test": 10})


def test_input_records_are_not_modified(records) -> None:
    before = deepcopy(records)
    build_manifest(numbered(records))
    assert records == before


# 11 and the real manifest -----------------------------------------------------------------------


def test_109_1_is_documented_as_unavailable() -> None:
    assert UNAVAILABLE_MVP_AYAHS == ("109:1",)


REAL_SUMMARY = DEFAULT_OUTPUT_DIR / SUMMARY_FILENAME


@pytest.mark.skipif(not REAL_SUMMARY.exists(), reason="real split manifest not generated")
def test_real_manifest_summary_matches_approved_split() -> None:
    summary = json.loads(REAL_SUMMARY.read_text(encoding="utf-8"))
    assert summary["dataset_id"] == DATASET_ID
    assert summary["dataset_revision"] == DATASET_REVISION
    assert summary["license_status"] == "NOT_APPROVED"
    assert {s: v["entries"] for s, v in summary["splits"].items()} == EXPECTED_COUNTS
    assert summary["total_entries"] == 282_448
    assert summary["excluded"] == {"non_quran": 3_454, "quarantined": 635}
    for split, reciters in SPLIT_RECITERS.items():
        assert summary["splits"][split]["reciters"] == sorted(reciters)
    assert [a["ayah"] for a in summary["unavailable_mvp_ayahs"]] == ["109:1"]
    manifest = DEFAULT_OUTPUT_DIR / MANIFEST_FILENAME
    assert sha256_file(manifest) == summary["manifest"]["sha256"]
    assert (
        sha256_file(DEFAULT_OUTPUT_DIR / "segments.jsonl")
        == summary["sources"]["segments"]["sha256"]
    )
