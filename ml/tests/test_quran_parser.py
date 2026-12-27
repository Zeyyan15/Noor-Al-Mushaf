"""Unit tests for the Tanzil Uthmani Quran source parser and verifier."""

from __future__ import annotations

import pytest

from ml.data.quran_parser import (
    CANDIDATE_FILENAMES,
    EXPECTED_AYAH_COUNT,
    EXPECTED_BAQARAH_AYAH_COUNT,
    EXPECTED_FATIHA_AYAH_COUNT,
    EXPECTED_FIRST_AYAH_ID,
    EXPECTED_LAST_AYAH_ID,
    EXPECTED_SHA256,
    EXPECTED_SURAH_COUNT,
    discover_source_file,
    parse_quran_file,
    verify_source_checksum,
)

EXPECTED_FIRST_AYAH_TEXT = (
    "\u0628\u0650\u0633\u0652\u0645\u0650 "
    "\u0671\u0644\u0644\u0651\u064e\u0647\u0650 "
    "\u0671\u0644\u0631\u0651\u064e\u062d\u0652\u0645\u064e\u0640\u0670\u0646\u0650 "
    "\u0671\u0644\u0631\u0651\u064e\u062d\u0650\u064a\u0645\u0650"
)


def test_source_file_discovery() -> None:
    source_path = discover_source_file()
    assert source_path.is_file()
    assert source_path.name in CANDIDATE_FILENAMES


def test_source_sha256_verification() -> None:
    source_path = discover_source_file()
    digest = verify_source_checksum(source_path)
    assert digest == EXPECTED_SHA256

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_source_checksum(source_path, expected_sha256="0" * 64)


def test_total_surah_and_ayah_counts() -> None:
    records, summary = parse_quran_file()
    assert summary.surah_count == EXPECTED_SURAH_COUNT
    assert summary.ayah_count == EXPECTED_AYAH_COUNT
    assert len(records) == EXPECTED_AYAH_COUNT
    assert len({record.surah for record in records}) == EXPECTED_SURAH_COUNT


def test_first_and_last_ayah_ids() -> None:
    records, summary = parse_quran_file()
    assert summary.first_ayah_id == EXPECTED_FIRST_AYAH_ID
    assert summary.last_ayah_id == EXPECTED_LAST_AYAH_ID
    assert records[0].ayah_id == EXPECTED_FIRST_AYAH_ID
    assert records[-1].ayah_id == EXPECTED_LAST_AYAH_ID


def test_al_fatiha_and_al_baqarah_ayah_counts() -> None:
    records, summary = parse_quran_file()
    fatiha_ayahs = [record for record in records if record.surah == 1]
    baqarah_ayahs = [record for record in records if record.surah == 2]

    assert summary.fatiha_ayah_count == EXPECTED_FATIHA_AYAH_COUNT
    assert len(fatiha_ayahs) == EXPECTED_FATIHA_AYAH_COUNT
    assert summary.baqarah_ayah_count == EXPECTED_BAQARAH_AYAH_COUNT
    assert len(baqarah_ayahs) == EXPECTED_BAQARAH_AYAH_COUNT


def test_first_ayah_arabic_display_text_preserved_exactly() -> None:
    records, summary = parse_quran_file()
    first_record = records[0]

    assert first_record.ayah_id == "1:1"
    assert first_record.text == EXPECTED_FIRST_AYAH_TEXT

    first_raw_line = next(
        line
        for line in summary.source_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )

    raw_surah, raw_ayah, raw_text = first_raw_line.split("|", maxsplit=2)

    assert f"{raw_surah}:{raw_ayah}" == first_record.ayah_id
    assert first_record.text == raw_text
