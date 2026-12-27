"""Data loading and verification utilities for Noor-Al-Mushaf ML pipelines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ml.data.quran_parser import (
        CANDIDATE_FILENAMES,
        DEFAULT_RAW_QURAN_DIR,
        EXPECTED_AYAH_COUNT,
        EXPECTED_BAQARAH_AYAH_COUNT,
        EXPECTED_FATIHA_AYAH_COUNT,
        EXPECTED_FIRST_AYAH_ID,
        EXPECTED_LAST_AYAH_ID,
        EXPECTED_SHA256,
        EXPECTED_SURAH_COUNT,
        AyahRecord,
        QuranVerificationSummary,
        compute_sha256,
        discover_source_file,
        parse_quran_file,
        parse_quran_lines,
        validate_ayah_records,
        verify_source_checksum,
    )

__all__ = [
    "AyahRecord",
    "CANDIDATE_FILENAMES",
    "DEFAULT_RAW_QURAN_DIR",
    "EXPECTED_AYAH_COUNT",
    "EXPECTED_BAQARAH_AYAH_COUNT",
    "EXPECTED_FATIHA_AYAH_COUNT",
    "EXPECTED_FIRST_AYAH_ID",
    "EXPECTED_LAST_AYAH_ID",
    "EXPECTED_SHA256",
    "EXPECTED_SURAH_COUNT",
    "QuranVerificationSummary",
    "compute_sha256",
    "discover_source_file",
    "parse_quran_file",
    "parse_quran_lines",
    "validate_ayah_records",
    "verify_source_checksum",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ml.data import quran_parser

        return getattr(quran_parser, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
