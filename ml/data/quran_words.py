"""Word-level Quran representation and exact Ayah reconstruction utilities."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from ml.data.quran_parser import AyahRecord, parse_quran_file
from ml.preprocessing.arabic_text import (
    QURANIC_ANNOTATION_MARKS_TO_REMOVE,
    normalize_arabic_text,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MVP_WORDS_PATH = PROJECT_ROOT / "data" / "processed" / "quran" / "mvp_words.jsonl"

MVP_SURAH_NUMBERS: frozenset[int] = frozenset({1, *range(78, 115)})

_NON_WHITESPACE_PATTERN = re.compile(r"\S+")

NonWordKind = Literal["whitespace", "annotation", "unclassified"]


@dataclass(frozen=True, slots=True)
class WordRecord:
    """Single word extracted from a canonical Ayah with exact source offsets."""

    word_id: str
    surah_number: int
    ayah_number: int
    word_index: int
    display_text: str
    text_norm: str
    start_offset: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class NonWordSpan:
    """Preserved non-word slice (whitespace, standalone symbol, or unclassified token)."""

    kind: NonWordKind
    text: str
    start_offset: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class AyahWordSegmentation:
    """Complete word and non-word partition of one canonical Ayah string."""

    surah_number: int
    ayah_number: int
    ayah_id: str
    original_text: str
    words: tuple[WordRecord, ...]
    non_word_spans: tuple[NonWordSpan, ...]
    unclassified_tokens: tuple[NonWordSpan, ...]


def is_mvp_surah(surah_number: int) -> bool:
    """Return True if ``surah_number`` belongs to Al-Fatiha (1) or Juz 30 (78-114)."""
    return surah_number in MVP_SURAH_NUMBERS


def _classify_token(token: str) -> Literal["word", "annotation", "unclassified"]:
    """Classify a contiguous non-whitespace token without mutating it."""
    if all(char in QURANIC_ANNOTATION_MARKS_TO_REMOVE for char in token):
        return "annotation"

    has_letter = any(unicodedata.category(char).startswith("L") for char in token)
    only_letters_and_marks = all(
        unicodedata.category(char)[0] in ("L", "M") for char in token
    )
    if has_letter and only_letters_and_marks and normalize_arabic_text(token):
        return "word"

    return "unclassified"


def extract_ayah_words(
    surah_number: int,
    ayah_number: int,
    ayah_text: str,
) -> AyahWordSegmentation:
    """Extract word records and non-word spans from one Ayah string.

    Uses the source's whitespace-delimited orthographic units and Python
    Unicode character offsets so the original ``ayah_text`` can be
    reconstructed character-for-character without relying on ``text_norm``.
    """
    if surah_number < 1 or ayah_number < 1:
        raise ValueError(
            f"Surah and ayah numbers must be positive: {surah_number}:{ayah_number}"
        )

    words: list[WordRecord] = []
    non_word_spans: list[NonWordSpan] = []
    unclassified_tokens: list[NonWordSpan] = []

    cursor = 0
    word_index = 0

    for match in _NON_WHITESPACE_PATTERN.finditer(ayah_text):
        start, end = match.span()
        if start > cursor:
            non_word_spans.append(
                NonWordSpan(
                    kind="whitespace",
                    text=ayah_text[cursor:start],
                    start_offset=cursor,
                    end_offset=start,
                )
            )

        token = match.group(0)
        token_kind = _classify_token(token)
        if token_kind == "word":
            word_index += 1
            words.append(
                WordRecord(
                    word_id=f"{surah_number}:{ayah_number}:{word_index}",
                    surah_number=surah_number,
                    ayah_number=ayah_number,
                    word_index=word_index,
                    display_text=token,
                    text_norm=normalize_arabic_text(token),
                    start_offset=start,
                    end_offset=end,
                )
            )
        elif token_kind == "annotation":
            non_word_spans.append(
                NonWordSpan(
                    kind="annotation",
                    text=token,
                    start_offset=start,
                    end_offset=end,
                )
            )
        else:
            unclassified = NonWordSpan(
                kind="unclassified",
                text=token,
                start_offset=start,
                end_offset=end,
            )
            non_word_spans.append(unclassified)
            unclassified_tokens.append(unclassified)

        cursor = end

    if cursor < len(ayah_text):
        non_word_spans.append(
            NonWordSpan(
                kind="whitespace",
                text=ayah_text[cursor:],
                start_offset=cursor,
                end_offset=len(ayah_text),
            )
        )

    segmentation = AyahWordSegmentation(
        surah_number=surah_number,
        ayah_number=ayah_number,
        ayah_id=f"{surah_number}:{ayah_number}",
        original_text=ayah_text,
        words=tuple(words),
        non_word_spans=tuple(non_word_spans),
        unclassified_tokens=tuple(unclassified_tokens),
    )
    validate_ayah_segmentation(segmentation)
    return segmentation


def reconstruct_ayah_text(segmentation: AyahWordSegmentation) -> str:
    """Reconstruct the original Ayah text from preserved word and non-word spans."""
    all_slices: list[tuple[int, int, str]] = [
        (word.start_offset, word.end_offset, word.display_text)
        for word in segmentation.words
    ]
    all_slices.extend(
        (span.start_offset, span.end_offset, span.text)
        for span in segmentation.non_word_spans
    )
    all_slices.sort(key=lambda item: (item[0], item[1]))
    return "".join(slice_text for _, _, slice_text in all_slices)


def validate_ayah_segmentation(segmentation: AyahWordSegmentation) -> None:
    """Verify word IDs, ordering, offsets, normalization separation, and reconstruction."""
    original = segmentation.original_text
    text_length = len(original)

    if segmentation.ayah_id != f"{segmentation.surah_number}:{segmentation.ayah_number}":
        raise ValueError(
            f"Inconsistent ayah_id {segmentation.ayah_id!r} for "
            f"{segmentation.surah_number}:{segmentation.ayah_number}"
        )

    prev_word_end = 0
    for expected_index, word in enumerate(segmentation.words, start=1):
        if word.surah_number != segmentation.surah_number or word.ayah_number != segmentation.ayah_number:
            raise ValueError(
                f"Word {word.word_id} does not match Ayah {segmentation.ayah_id}"
            )
        if word.word_index != expected_index:
            raise ValueError(
                f"Non-sequential word_index in {segmentation.ayah_id}: "
                f"expected {expected_index}, got {word.word_index}"
            )
        expected_id = f"{segmentation.surah_number}:{segmentation.ayah_number}:{expected_index}"
        if word.word_id != expected_id:
            raise ValueError(f"Expected word_id {expected_id!r}, got {word.word_id!r}")

        if not (0 <= word.start_offset < word.end_offset <= text_length):
            raise ValueError(
                f"Word {word.word_id} span [{word.start_offset}, {word.end_offset}) "
                f"out of bounds for Ayah length {text_length}"
            )
        if word.start_offset < prev_word_end:
            raise ValueError(
                f"Overlapping or out-of-order word span at {word.word_id}: "
                f"start {word.start_offset} < previous end {prev_word_end}"
            )
        prev_word_end = word.end_offset

        actual_slice = original[word.start_offset : word.end_offset]
        if actual_slice != word.display_text:
            raise ValueError(
                f"Word {word.word_id} display_text mismatch: "
                f"slice {actual_slice!r} != {word.display_text!r}"
            )

        expected_norm = normalize_arabic_text(word.display_text)
        if word.text_norm != expected_norm:
            raise ValueError(
                f"Word {word.word_id} text_norm mismatch: "
                f"{word.text_norm!r} != {expected_norm!r}"
            )

    combined_spans: list[tuple[int, int, str]] = [
        (word.start_offset, word.end_offset, word.display_text)
        for word in segmentation.words
    ]
    for span in segmentation.non_word_spans:
        if not (0 <= span.start_offset < span.end_offset <= text_length):
            raise ValueError(
                f"Non-word span [{span.start_offset}, {span.end_offset}) "
                f"out of bounds for Ayah {segmentation.ayah_id} length {text_length}"
            )
        actual_slice = original[span.start_offset : span.end_offset]
        if actual_slice != span.text:
            raise ValueError(
                f"Non-word span text mismatch in {segmentation.ayah_id}: "
                f"{actual_slice!r} != {span.text!r}"
            )
        combined_spans.append((span.start_offset, span.end_offset, span.text))

    expected_unclassified = tuple(
        span for span in segmentation.non_word_spans if span.kind == "unclassified"
    )
    if segmentation.unclassified_tokens != expected_unclassified:
        raise ValueError(
            f"Unclassified token mismatch in {segmentation.ayah_id}: "
            f"expected {expected_unclassified!r}, got {segmentation.unclassified_tokens!r}"
        )

    combined_spans.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, _ in combined_spans:
        if start != cursor:
            raise ValueError(
                f"Partition gap or overlap in {segmentation.ayah_id}: "
                f"expected offset {cursor}, got {start}"
            )
        cursor = end

    if cursor != text_length:
        raise ValueError(
            f"Incomplete character coverage in {segmentation.ayah_id}: "
            f"covered {cursor} of {text_length} characters"
        )

    reconstructed = reconstruct_ayah_text(segmentation)
    if reconstructed != original:
        raise ValueError(f"Exact reconstruction failed for {segmentation.ayah_id}")


def build_quran_word_corpus(
    ayah_records: Sequence[AyahRecord] | None = None,
) -> tuple[list[AyahWordSegmentation], list[WordRecord]]:
    """Extract and validate word records across all Ayahs in ``ayah_records``."""
    if ayah_records is None:
        ayah_records, _ = parse_quran_file()

    segmentations: list[AyahWordSegmentation] = []
    all_words: list[WordRecord] = []

    for ayah in ayah_records:
        segmentation = extract_ayah_words(ayah.surah, ayah.ayah, ayah.text)
        segmentations.append(segmentation)
        all_words.extend(segmentation.words)

    validate_word_corpus(segmentations, all_words)
    return segmentations, all_words


def validate_word_corpus(
    segmentations: Sequence[AyahWordSegmentation],
    words: Sequence[WordRecord],
) -> None:
    """Validate global word ID uniqueness, ordering, and per-Ayah reconstruction."""
    seen_ids: set[str] = set()
    flattened_from_segmentations: list[WordRecord] = []

    for segmentation in segmentations:
        validate_ayah_segmentation(segmentation)
        flattened_from_segmentations.extend(segmentation.words)

    if len(words) != len(flattened_from_segmentations):
        raise ValueError(
            f"Word count mismatch between segmentations ({len(flattened_from_segmentations)}) "
            f"and flat word list ({len(words)})"
        )

    for word, expected_word in zip(words, flattened_from_segmentations, strict=True):
        if word != expected_word:
            raise ValueError(
                f"Word ordering mismatch: expected {expected_word.word_id}, got {word.word_id}"
            )
        if word.word_id in seen_ids:
            raise ValueError(f"Duplicate word_id detected: {word.word_id}")
        seen_ids.add(word.word_id)


def filter_mvp_words(words: Sequence[WordRecord]) -> list[WordRecord]:
    """Filter word records to the approved MVP scope (Al-Fatiha and Juz 30)."""
    return [word for word in words if is_mvp_surah(word.surah_number)]


def filter_mvp_segmentations(
    segmentations: Sequence[AyahWordSegmentation],
) -> list[AyahWordSegmentation]:
    """Filter Ayah segmentations to the approved MVP scope (Al-Fatiha and Juz 30)."""
    return [seg for seg in segmentations if is_mvp_surah(seg.surah_number)]


def export_word_records_jsonl(
    words: Sequence[WordRecord],
    output_path: Path = DEFAULT_MVP_WORDS_PATH,
) -> Path:
    """Write word records deterministically as UTF-8 JSON Lines."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_path.open("w", encoding="utf-8", newline="\n") as handle:
        for word in words:
            handle.write(json.dumps(asdict(word), ensure_ascii=False) + "\n")
    return resolved_path


def main(argv: Sequence[str] | None = None) -> int:
    """Build and verify full and MVP word-level Quran representations."""
    parser = argparse.ArgumentParser(
        description="Extract and verify word-level Quran representations."
    )
    parser.add_argument(
        "--export-mvp",
        action="store_true",
        help="Export MVP word records (Al-Fatiha and Juz 30) to data/processed/quran/mvp_words.jsonl.",
    )
    args = parser.parse_args(argv)

    segmentations, all_words = build_quran_word_corpus()
    mvp_segmentations = filter_mvp_segmentations(segmentations)
    mvp_words = filter_mvp_words(all_words)
    unclassified_count = sum(len(seg.unclassified_tokens) for seg in segmentations)

    print(f"Total Ayahs segmented: {len(segmentations)}")
    print(f"Total word records: {len(all_words)}")
    print(f"MVP Ayahs (Surah 1 & Surahs 78-114): {len(mvp_segmentations)}")
    print(f"MVP word records: {len(mvp_words)}")
    print(f"Unclassified tokens: {unclassified_count}")
    if all_words:
        print(f"First word: {all_words[0].word_id} -> {all_words[0].display_text}")
        print(f"Last word: {all_words[-1].word_id} -> {all_words[-1].display_text}")
    if args.export_mvp:
        exported_path = export_word_records_jsonl(mvp_words)
        print(f"Exported MVP words to: {exported_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
