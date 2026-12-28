"""Quran content service for API-10 and API-01 (Implementation Phase 1, A2).

A thin read-only layer over the frozen Quran foundation. It never parses the
source itself, never rebuilds word IDs and never alters display text:

- ``parse_quran_file()`` reads the Tanzil source and verifies its SHA-256;
- ``validate_ayah_records()`` gives the verified Ayah count of every Surah;
- ``build_quran_word_corpus()`` gives each Ayah's verbatim ``original_text``
  and its word records;
- ``assemble_passage()`` builds every passage (positions, word IDs, ``D-016``);
- ``is_mvp_surah()`` defines the MVP scope (``D-003``).

Normalised matching text (``text_norm``) is never returned. Surah names come from
the checked Tanzil metadata (``surah_metadata``, D-056), never from the canonical text.

Scope (D-056): any range inside one Surah can be read, for all 114 Surahs; ranges
that span Surahs, and every recitation session, stay within the MVP scope (D-003).
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from backend.app.api.v1.schemas import (
    NameSource,
    PassageAyahOut,
    PassageResponse,
    PassageWordOut,
    SurahListResponse,
    SurahSummary,
    TextSource,
)
from backend.app.services.surah_metadata import (
    SOURCE_LICENCE,
    SOURCE_NAME,
    SOURCE_VERSION,
    SurahName,
    load_surah_names,
)
from ml.data.quran_parser import (
    AyahRecord,
    QuranVerificationSummary,
    parse_quran_file,
    validate_ayah_records,
)
from ml.data.quran_passages import AssembledPassage, assemble_passage
from ml.data.quran_words import AyahWordSegmentation, build_quran_word_corpus, is_mvp_surah
from ml.tracking.vocabulary import ErrorCode

TEXT_SOURCE_NAME = "Tanzil Quran Text (Uthmani)"
TEXT_SOURCE_VERSION = "1.1"

_PASSAGE_ID_RE = re.compile(
    r"^([1-9][0-9]{0,2}):([1-9][0-9]{0,2})-([1-9][0-9]{0,2}):([1-9][0-9]{0,2})$"
)


class ContentError(Exception):
    """A content request failed with a contract error code (mapped to HTTP by the API)."""

    def __init__(self, error_code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message


@dataclass(frozen=True)
class QuranCorpus:
    """Verified canonical data loaded once from the frozen foundation."""

    sha256: str
    segmentations: tuple[AyahWordSegmentation, ...]
    surah_ayah_counts: dict[int, int]
    segmentation_by_coord: dict[tuple[int, int], AyahWordSegmentation]
    surah_names: dict[int, SurahName]


CorpusLoader = Callable[[], tuple[Sequence[AyahRecord], QuranVerificationSummary]]


def load_corpus(loader: CorpusLoader = parse_quran_file) -> QuranCorpus:
    """Load and verify the canonical corpus through the frozen modules."""
    records, summary = loader()
    surah_ayah_counts = dict(validate_ayah_records(records))
    segmentations, _ = build_quran_word_corpus(records)
    by_coord = {(seg.surah_number, seg.ayah_number): seg for seg in segmentations}
    return QuranCorpus(
        sha256=summary.sha256,
        segmentations=tuple(segmentations),
        surah_ayah_counts=surah_ayah_counts,
        segmentation_by_coord=by_coord,
        surah_names=load_surah_names(surah_ayah_counts),
    )


def parse_passage_id(passage_id: str) -> tuple[int, int, int, int]:
    """Parse ``S:A-S:A`` (no leading zeros) or raise ``INVALID_PASSAGE_ID``."""
    match = _PASSAGE_ID_RE.fullmatch(passage_id)
    if match is None:
        raise ContentError(
            ErrorCode.INVALID_PASSAGE_ID,
            "Passage identifiers have the form surah:ayah-surah:ayah, for example 1:1-1:7",
        )
    start_surah, start_ayah, end_surah, end_ayah = (int(part) for part in match.groups())
    return start_surah, start_ayah, end_surah, end_ayah


class QuranContentService:
    """Serves the Surah list and assembled passages from the verified corpus."""

    def __init__(self, loader: CorpusLoader = parse_quran_file) -> None:
        self._loader = loader
        self._corpus: QuranCorpus | None = None
        self._lock = threading.Lock()
        self._passage_cache = lru_cache(maxsize=128)(self._build_passage)
        self._assembled_cache = lru_cache(maxsize=128)(self._assemble)

    def _get_corpus(self) -> QuranCorpus:
        if self._corpus is None:
            with self._lock:
                if self._corpus is None:
                    try:
                        self._corpus = load_corpus(self._loader)
                    except Exception as exc:  # source missing, checksum or structure failure
                        raise ContentError(
                            ErrorCode.INTERNAL_ERROR,
                            "The canonical Quran text is unavailable",
                        ) from exc
        return self._corpus

    def _source(self, corpus: QuranCorpus) -> TextSource:
        return TextSource(name=TEXT_SOURCE_NAME, version=TEXT_SOURCE_VERSION, sha256=corpus.sha256)

    def list_surahs(self) -> SurahListResponse:
        corpus = self._get_corpus()
        names = corpus.surah_names
        return SurahListResponse(
            surahs=[
                SurahSummary(
                    surah_number=surah,
                    ayah_count=count,
                    in_mvp_scope=is_mvp_surah(surah),
                    name_arabic=names[surah].name_arabic if names else None,
                    name_transliterated=names[surah].name_transliterated if names else None,
                    name_english=names[surah].name_english if names else None,
                    revelation_place=names[surah].revelation_place if names else None,  # type: ignore[arg-type]
                )
                for surah, count in sorted(corpus.surah_ayah_counts.items())
            ],
            source=self._source(corpus),
            name_source=(
                NameSource(name=SOURCE_NAME, version=SOURCE_VERSION, licence=SOURCE_LICENCE)
                if names
                else None
            ),
        )

    def get_passage(self, passage_id: str) -> PassageResponse:
        """API-01 (reading). D-056: any range inside one Surah, for all 114 Surahs."""
        bounds = parse_passage_id(passage_id)
        corpus = self._get_corpus()
        self._check_range(corpus, *bounds, reading=True)
        return self._passage_cache(bounds)

    def segmentations(self) -> tuple[AyahWordSegmentation, ...]:
        """The verified corpus, read-only (A7: the scripted provider looks up word text)."""
        return self._get_corpus().segmentations

    def get_assembled_passage(self, passage_id: str) -> AssembledPassage:
        """The frozen ``AssembledPassage`` for a session (A6), with A2's checks and errors."""
        bounds = parse_passage_id(passage_id)
        corpus = self._get_corpus()
        self._check_range(corpus, *bounds)
        return self._assembled_cache(bounds)

    def _assemble(self, bounds: tuple[int, int, int, int]) -> AssembledPassage:
        corpus = self._get_corpus()
        try:
            return assemble_passage(*bounds, segmentations=corpus.segmentations)
        except ValueError as exc:
            raise ContentError(ErrorCode.INVALID_PASSAGE_RANGE, "Invalid passage range") from exc

    @staticmethod
    def _check_range(
        corpus: QuranCorpus,
        start_surah: int,
        start_ayah: int,
        end_surah: int,
        end_ayah: int,
        *,
        reading: bool = False,
    ) -> None:
        if (end_surah, end_ayah) < (start_surah, start_ayah):
            raise ContentError(
                ErrorCode.INVALID_PASSAGE_RANGE, "The passage end comes before its start"
            )
        for surah, ayah in ((start_surah, start_ayah), (end_surah, end_ayah)):
            if (surah, ayah) not in corpus.segmentation_by_coord:
                raise ContentError(
                    ErrorCode.PASSAGE_NOT_FOUND, f"Ayah {surah}:{ayah} does not exist"
                )
        if reading and start_surah == end_surah:
            return  # D-056: one Surah can always be read
        if not all(is_mvp_surah(s) for s in range(start_surah, end_surah + 1)):
            raise ContentError(
                ErrorCode.OUT_OF_MVP_SCOPE,
                "Only Al-Fatiha (Surah 1) and Juz 30 (Surahs 78-114) are supported"
                + (" for passages that span Surahs" if reading else " for live recitation"),
            )

    def _build_passage(self, bounds: tuple[int, int, int, int]) -> PassageResponse:
        corpus = self._get_corpus()
        try:
            passage = assemble_passage(*bounds, segmentations=corpus.segmentations)
        except ValueError as exc:  # D-016 continuity or other frozen-module validation
            raise ContentError(ErrorCode.INVALID_PASSAGE_RANGE, "Invalid passage range") from exc
        return _to_response(passage, corpus, self._source(corpus))


def _to_response(
    passage: AssembledPassage, corpus: QuranCorpus, source: TextSource
) -> PassageResponse:
    """Map a frozen ``AssembledPassage`` to the API schema, checking text integrity."""
    ayah_positions: dict[tuple[int, int], list[int]] = {}
    words: list[PassageWordOut] = []
    for word in passage.words:
        segmentation = corpus.segmentation_by_coord[(word.surah_number, word.ayah_number)]
        if segmentation.original_text[word.start_offset : word.end_offset] != word.display_text:
            raise ContentError(ErrorCode.INTERNAL_ERROR, "Canonical text integrity check failed")
        ayah_positions.setdefault((word.surah_number, word.ayah_number), []).append(
            word.passage_word_index
        )
        words.append(
            PassageWordOut(
                passage_word_index=word.passage_word_index,
                word_id=word.word_id,
                surah_number=word.surah_number,
                ayah_number=word.ayah_number,
                word_index=word.word_index,
                display_text=word.display_text,
                start_offset=word.start_offset,
                end_offset=word.end_offset,
            )
        )
    ayahs = [
        PassageAyahOut(
            ayah_id=corpus.segmentation_by_coord[coord].ayah_id,
            surah_number=coord[0],
            ayah_number=coord[1],
            display_text=corpus.segmentation_by_coord[coord].original_text,
            first_position=positions[0],
            last_position=positions[-1],
        )
        for coord, positions in ayah_positions.items()
    ]
    if len(ayahs) != passage.total_ayahs:
        raise ContentError(ErrorCode.INTERNAL_ERROR, "Passage Ayah count integrity check failed")
    return PassageResponse(
        passage_id=passage.passage_id,
        start_surah=passage.start_surah,
        start_ayah=passage.start_ayah,
        end_surah=passage.end_surah,
        end_ayah=passage.end_ayah,
        total_ayahs=passage.total_ayahs,
        total_words=passage.total_words,
        ayahs=ayahs,
        words=words,
        source=source,
    )


_default_service: QuranContentService | None = None
_default_lock = threading.Lock()


def get_quran_content_service() -> QuranContentService:
    """FastAPI dependency: one shared service (corpus loaded on first use)."""
    global _default_service
    if _default_service is None:
        with _default_lock:
            if _default_service is None:
                _default_service = QuranContentService()
    return _default_service
