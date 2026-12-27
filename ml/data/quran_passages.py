"""Passage assembly and zero-based position indexing for known Quran passages."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from ml.data.quran_parser import parse_quran_file, validate_ayah_records
from ml.data.quran_words import (
    PROJECT_ROOT,
    AyahWordSegmentation,
    build_quran_word_corpus,
    validate_ayah_segmentation,
)

DEFAULT_MVP_PASSAGES_PATH = PROJECT_ROOT / "data" / "processed" / "quran" / "mvp_passages.jsonl"


@dataclass(frozen=True, slots=True)
class PassageWord:
    """Single word occurrence positioned within an assembled Quran passage."""

    passage_word_index: int
    word_id: str
    surah_number: int
    ayah_number: int
    word_index: int
    display_text: str
    text_norm: str
    start_offset: int
    end_offset: int

    @property
    def ayah_id(self) -> str:
        """Return the ``surah:ayah`` identifier for this word's Ayah."""
        return f"{self.surah_number}:{self.ayah_number}"


@dataclass(frozen=True, slots=True)
class AssembledPassage:
    """Ordered sequence of Quran words for a contiguous Ayah range."""

    passage_id: str
    start_surah: int
    start_ayah: int
    end_surah: int
    end_ayah: int
    total_ayahs: int
    total_words: int
    words: tuple[PassageWord, ...]
    position_to_word_id: dict[int, str]
    word_id_to_position: dict[str, int]


def _validate_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")


def _index_segmentations(
    segmentations: Sequence[AyahWordSegmentation],
) -> tuple[dict[tuple[int, int], int], dict[int, list[int]]]:
    """Validate canonical Ayah ordering in ``segmentations`` and build lookups."""
    if not segmentations:
        raise ValueError("Cannot assemble passage from an empty Ayah corpus")

    coord_to_index: dict[tuple[int, int], int] = {}
    surah_to_ayahs: dict[int, list[int]] = {}
    prev_coord: tuple[int, int] | None = None

    for idx, seg in enumerate(segmentations):
        coord = (seg.surah_number, seg.ayah_number)
        if prev_coord is not None and coord <= prev_coord:
            raise ValueError(
                f"Ayah segmentations are not in strictly increasing canonical order: "
                f"{prev_coord[0]}:{prev_coord[1]} followed by {coord[0]}:{coord[1]}"
            )
        if coord in coord_to_index:
            raise ValueError(f"Duplicate Ayah in segmentations: {coord[0]}:{coord[1]}")
        coord_to_index[coord] = idx
        surah_to_ayahs.setdefault(seg.surah_number, []).append(seg.ayah_number)
        prev_coord = coord

    return coord_to_index, surah_to_ayahs


@lru_cache(maxsize=1)
def get_surah_final_ayahs() -> Mapping[int, int]:
    """Return the verified ``{surah_number: final_ayah_number}`` map for the full Quran.

    Derived once per process from the checksum-verified Tanzil source via the
    Step 1 structural validator, so no hand-written metadata table is used.
    """
    ayah_records, _ = parse_quran_file()
    return MappingProxyType(dict(validate_ayah_records(ayah_records)))


def _validate_contiguous_ayah_range(
    selected_segmentations: Sequence[AyahWordSegmentation],
    start_surah: int,
    start_ayah: int,
    end_surah: int,
    end_ayah: int,
    surah_final_ayahs: Mapping[int, int] | None = None,
) -> None:
    """Verify no Ayahs are missing inside the selected range.

    A transition from Surah N to Surah N+1 is accepted only if the preceding
    Ayah is Surah N's canonical final Ayah. ``surah_final_ayahs`` defaults to
    the verified corpus metadata and is only loaded when a transition occurs.
    Passages may still start or end mid-Surah.
    """
    if not selected_segmentations:
        raise ValueError(
            f"No Ayahs available for passage range {start_surah}:{start_ayah}-{end_surah}:{end_ayah}"
        )

    first = selected_segmentations[0]
    last = selected_segmentations[-1]
    if (first.surah_number, first.ayah_number) != (start_surah, start_ayah):
        raise ValueError(
            f"Passage start mismatch: expected {start_surah}:{start_ayah}, " f"got {first.ayah_id}"
        )
    if (last.surah_number, last.ayah_number) != (end_surah, end_ayah):
        raise ValueError(
            f"Passage end mismatch: expected {end_surah}:{end_ayah}, " f"got {last.ayah_id}"
        )

    prev_surah = first.surah_number
    prev_ayah = first.ayah_number
    for seg in selected_segmentations[1:]:
        if seg.surah_number == prev_surah:
            if seg.ayah_number != prev_ayah + 1:
                raise ValueError(
                    f"Missing Ayah in Surah {seg.surah_number} between "
                    f"{prev_surah}:{prev_ayah} and {seg.ayah_id}"
                )
        elif seg.surah_number == prev_surah + 1:
            if surah_final_ayahs is None:
                surah_final_ayahs = get_surah_final_ayahs()
            final_ayah = surah_final_ayahs.get(prev_surah)
            if final_ayah is None:
                raise ValueError(
                    f"No verified final-Ayah metadata for Surah {prev_surah}; "
                    f"cannot validate transition to {seg.ayah_id}"
                )
            if prev_ayah != final_ayah:
                raise ValueError(
                    f"Incomplete Surah {prev_surah} before transition to {seg.ayah_id}: "
                    f"passage reaches {prev_surah}:{prev_ayah} but Surah {prev_surah} "
                    f"ends at {prev_surah}:{final_ayah}"
                )
            if seg.ayah_number != 1:
                raise ValueError(
                    f"Surah {seg.surah_number} in passage must start at Ayah 1, "
                    f"got {seg.ayah_id}"
                )
        else:
            raise ValueError(f"Missing Surah between {prev_surah}:{prev_ayah} and {seg.ayah_id}")
        prev_surah = seg.surah_number
        prev_ayah = seg.ayah_number


def assemble_passage(
    start_surah: int,
    start_ayah: int,
    end_surah: int,
    end_ayah: int,
    *,
    segmentations: Sequence[AyahWordSegmentation] | None = None,
    passage_id: str | None = None,
) -> AssembledPassage:
    """Assemble an ordered, zero-based word passage for a contiguous Ayah range."""
    _validate_positive_int(start_surah, "start_surah")
    _validate_positive_int(start_ayah, "start_ayah")
    _validate_positive_int(end_surah, "end_surah")
    _validate_positive_int(end_ayah, "end_ayah")

    if (end_surah, end_ayah) < (start_surah, start_ayah):
        raise ValueError(
            f"Invalid passage range: end {end_surah}:{end_ayah} is before "
            f"start {start_surah}:{start_ayah}"
        )

    corpus_segmentations = build_quran_word_corpus()[0] if segmentations is None else segmentations
    coord_to_index, surah_to_ayahs = _index_segmentations(corpus_segmentations)

    if start_surah not in surah_to_ayahs:
        raise ValueError(f"Invalid or unavailable starting Surah: {start_surah}")
    if end_surah not in surah_to_ayahs:
        raise ValueError(f"Invalid or unavailable ending Surah: {end_surah}")

    start_coord = (start_surah, start_ayah)
    if start_coord not in coord_to_index:
        raise ValueError(f"Invalid or unavailable starting Ayah {start_surah}:{start_ayah}")

    end_coord = (end_surah, end_ayah)
    if end_coord not in coord_to_index:
        raise ValueError(f"Invalid or unavailable ending Ayah {end_surah}:{end_ayah}")

    start_idx = coord_to_index[start_coord]
    end_idx = coord_to_index[end_coord]
    selected_segmentations = corpus_segmentations[start_idx : end_idx + 1]

    _validate_contiguous_ayah_range(
        selected_segmentations,
        start_surah=start_surah,
        start_ayah=start_ayah,
        end_surah=end_surah,
        end_ayah=end_ayah,
    )

    passage_words: list[PassageWord] = []
    position_to_word_id: dict[int, str] = {}
    word_id_to_position: dict[str, int] = {}

    for seg in selected_segmentations:
        validate_ayah_segmentation(seg)
        for word in seg.words:
            pos = len(passage_words)
            if word.word_id in word_id_to_position:
                raise ValueError(f"Duplicate global word_id {word.word_id!r} in passage")
            passage_words.append(
                PassageWord(
                    passage_word_index=pos,
                    word_id=word.word_id,
                    surah_number=word.surah_number,
                    ayah_number=word.ayah_number,
                    word_index=word.word_index,
                    display_text=word.display_text,
                    text_norm=word.text_norm,
                    start_offset=word.start_offset,
                    end_offset=word.end_offset,
                )
            )
            position_to_word_id[pos] = word.word_id
            word_id_to_position[word.word_id] = pos

    if not passage_words:
        raise ValueError(
            f"Selected passage {start_surah}:{start_ayah}-{end_surah}:{end_ayah} "
            "contains no word records"
        )

    resolved_passage_id = (
        f"{start_surah}:{start_ayah}-{end_surah}:{end_ayah}" if passage_id is None else passage_id
    )
    passage = AssembledPassage(
        passage_id=resolved_passage_id,
        start_surah=start_surah,
        start_ayah=start_ayah,
        end_surah=end_surah,
        end_ayah=end_ayah,
        total_ayahs=len(selected_segmentations),
        total_words=len(passage_words),
        words=tuple(passage_words),
        position_to_word_id=position_to_word_id,
        word_id_to_position=word_id_to_position,
    )
    validate_passage(passage)
    return passage


def validate_passage(passage: AssembledPassage) -> None:
    """Validate passage invariants, zero-based indexing, ordering, and lookups."""
    if (passage.end_surah, passage.end_ayah) < (
        passage.start_surah,
        passage.start_ayah,
    ):
        raise ValueError(
            f"Invalid passage bounds in {passage.passage_id}: "
            f"{passage.end_surah}:{passage.end_ayah} < "
            f"{passage.start_surah}:{passage.start_ayah}"
        )

    if passage.total_ayahs < 1:
        raise ValueError(f"Passage {passage.passage_id} must contain at least 1 Ayah")

    if passage.total_words < 1 or passage.total_words != len(passage.words):
        raise ValueError(
            f"Passage {passage.passage_id} total_words ({passage.total_words}) "
            f"does not match word sequence length ({len(passage.words)})"
        )

    if len(passage.position_to_word_id) != passage.total_words:
        raise ValueError(f"Passage {passage.passage_id} position_to_word_id size mismatch")
    if len(passage.word_id_to_position) != passage.total_words:
        raise ValueError(f"Passage {passage.passage_id} word_id_to_position size mismatch")

    prev_global_key: tuple[int, int, int] | None = None
    for expected_pos, word in enumerate(passage.words):
        if word.passage_word_index != expected_pos:
            raise ValueError(
                f"Non-sequential passage_word_index in {passage.passage_id}: "
                f"expected {expected_pos}, got {word.passage_word_index}"
            )
        expected_word_id = f"{word.surah_number}:{word.ayah_number}:{word.word_index}"
        if word.word_id != expected_word_id:
            raise ValueError(
                f"Corrupted global word_id in {passage.passage_id}: "
                f"expected {expected_word_id!r}, got {word.word_id!r}"
            )

        global_key = (word.surah_number, word.ayah_number, word.word_index)
        if prev_global_key is not None and global_key <= prev_global_key:
            raise ValueError(
                f"Passage {passage.passage_id} words are not in canonical Quran order: "
                f"{prev_global_key} followed by {global_key}"
            )
        prev_global_key = global_key

        if passage.position_to_word_id.get(expected_pos) != word.word_id:
            raise ValueError(
                f"Forward mapping mismatch at position {expected_pos} in {passage.passage_id}"
            )
        if passage.word_id_to_position.get(word.word_id) != expected_pos:
            raise ValueError(
                f"Reverse mapping mismatch for {word.word_id!r} in {passage.passage_id}"
            )


def _validate_position_in_range(passage: AssembledPassage, position: int) -> None:
    if isinstance(position, bool) or not isinstance(position, int):
        raise TypeError(f"Passage position must be an int, got {type(position).__name__}")
    if position < 0 or position >= passage.total_words:
        raise IndexError(
            f"Passage position {position} out of range [0, {passage.total_words - 1}] "
            f"for passage {passage.passage_id}"
        )


def get_word_by_position(passage: AssembledPassage, position: int) -> PassageWord:
    """Return the ``PassageWord`` at zero-based ``position`` within ``passage``."""
    _validate_position_in_range(passage, position)
    return passage.words[position]


def get_word_id_by_position(passage: AssembledPassage, position: int) -> str:
    """Return the global ``surah:ayah:word`` ID for zero-based ``position``."""
    _validate_position_in_range(passage, position)
    return passage.position_to_word_id[position]


def get_position_by_word_id(passage: AssembledPassage, word_id: str) -> int:
    """Return the zero-based passage position for global ``word_id``."""
    if word_id not in passage.word_id_to_position:
        raise KeyError(
            f"Global word_id {word_id!r} does not belong to passage {passage.passage_id}"
        )
    return passage.word_id_to_position[word_id]


def assemble_mvp_passages(
    segmentations: Sequence[AyahWordSegmentation] | None = None,
) -> list[AssembledPassage]:
    """Assemble the two approved MVP passage units (Al-Fatiha and Juz 30)."""
    corpus_segmentations = build_quran_word_corpus()[0] if segmentations is None else segmentations
    return [
        assemble_passage(1, 1, 1, 7, segmentations=corpus_segmentations),
        assemble_passage(78, 1, 114, 6, segmentations=corpus_segmentations),
    ]


def export_passages_jsonl(
    passages: Sequence[AssembledPassage],
    output_path: Path = DEFAULT_MVP_PASSAGES_PATH,
) -> Path:
    """Export assembled passages deterministically as UTF-8 JSON Lines."""
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_path.open("w", encoding="utf-8", newline="\n") as handle:
        for passage in passages:
            for word in passage.words:
                payload = {
                    "passage_id": passage.passage_id,
                    **asdict(word),
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return resolved_path


def main(argv: Sequence[str] | None = None) -> int:
    """Assemble and verify the MVP Quran passages from the verified word corpus."""
    parser = argparse.ArgumentParser(
        description="Assemble and verify zero-based Quran passage word indexing."
    )
    parser.add_argument(
        "--export-mvp-passages",
        action="store_true",
        help=(
            "Export MVP passages (1:1-1:7 and 78:1-114:6) to "
            "data/processed/quran/mvp_passages.jsonl."
        ),
    )
    args = parser.parse_args(argv)

    segmentations, _ = build_quran_word_corpus()
    mvp_passages = assemble_mvp_passages(segmentations=segmentations)

    for passage in mvp_passages:
        first_word = get_word_by_position(passage, 0)
        last_word = get_word_by_position(passage, passage.total_words - 1)
        print(
            f"Passage {passage.passage_id}: {passage.total_ayahs} Ayahs, "
            f"{passage.total_words} words | "
            f"pos 0={first_word.word_id} ({first_word.display_text}), "
            f"pos {passage.total_words - 1}={last_word.word_id} ({last_word.display_text})"
        )

    if args.export_mvp_passages:
        exported_path = export_passages_jsonl(mvp_passages)
        print(f"Exported MVP passages to: {exported_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
