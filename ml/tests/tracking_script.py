"""Scripted token streams for A4 aligner and tracker tests.

No audio and no recognition model are involved. Each scripted "recognition
result" carries tokens chosen by the test, usually the canonical words of the
frozen passage (exactly what a perfect recogniser would emit), sometimes
altered to simulate substitutions, low confidence or off-passage speech.
Passing these tests shows that the alignment and tracking logic behaves as
specified; it does not show that real recitation can be recognised.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

from ml.data.quran_passages import AssembledPassage, assemble_passage
from ml.data.quran_words import build_quran_word_corpus
from ml.tracking.contracts import RecognitionResult, RecognitionTimings, Token, TrackingDecision
from ml.tracking.text_aligner import AlignerConfig, TextTokenAligner
from ml.tracking.vocabulary import (
    ProviderKind,
    RecognitionStatus,
    TrackingStatus,
    UnitType,
)
from ml.tracking.word_tracker import PassageWordTracker, TrackerConfig


@lru_cache(maxsize=1)
def _segmentations() -> tuple:
    return tuple(build_quran_word_corpus()[0])


@lru_cache(maxsize=32)
def passage(start_surah: int, start_ayah: int, end_surah: int, end_ayah: int) -> AssembledPassage:
    """A frozen passage, assembled from one cached corpus build (read-only)."""
    return assemble_passage(
        start_surah, start_ayah, end_surah, end_ayah, segmentations=_segmentations()
    )


def ayah_positions(passage: AssembledPassage, ayah_id: str) -> list[int]:
    """Zero-based passage positions of one Ayah, in order."""
    positions = [w.passage_word_index for w in passage.words if w.ayah_id == ayah_id]
    if not positions:
        raise KeyError(ayah_id)
    return positions


def result(
    sequence: int,
    texts: Iterable[str] = (),
    *,
    status: RecognitionStatus = RecognitionStatus.OK,
    unit: UnitType = UnitType.WORD,
    confidence: float | None = None,
    timings: Iterable[tuple[int, int]] | None = None,
    replaces_from_ms: int | None = None,
) -> RecognitionResult:
    texts = list(texts)
    spans = list(timings) if timings is not None else [None] * len(texts)
    tokens = tuple(
        Token(
            text,
            unit,
            start_ms=span[0] if span else None,
            end_ms=span[1] if span else None,
            confidence=confidence,
        )
        for text, span in zip(texts, spans, strict=True)
    )
    return RecognitionResult(
        provider_id="scripted-test",
        provider_kind=ProviderKind.SCRIPTED,
        provider_version="a4-test",
        sequence_number=sequence,
        status=status,
        timings=RecognitionTimings(inference_ms=0.0),
        tokens=tokens,
        replaces_from_ms=replaces_from_ms,
    )


class ScriptedRun:
    """Drives one aligner session and one tracker session with scripted results."""

    def __init__(
        self,
        passage: AssembledPassage,
        *,
        aligner_config: AlignerConfig | None = None,
        tracker_config: TrackerConfig | None = None,
        resume_from_position: int | None = None,
    ) -> None:
        self.passage = passage
        self.aligner = TextTokenAligner(aligner_config).start(passage)
        self.tracker = PassageWordTracker(tracker_config).start(
            passage, resume_from_position=resume_from_position
        )
        self.sequence = 0
        self.decisions: list[TrackingDecision] = []

    def send(self, recognition: RecognitionResult) -> TrackingDecision:
        hypotheses = self.aligner.update(recognition, self.tracker.anchor())
        decision = self.tracker.update(hypotheses)
        self.decisions.append(decision)
        return decision

    def _next(self) -> int:
        self.sequence += 1
        return self.sequence

    def say(
        self, positions: Iterable[int], *, per_update: int = 1, confidence: float | None = None
    ) -> list[TrackingDecision]:
        """Recite passage words (canonical text as tokens), ``per_update`` words per result."""
        positions = list(positions)
        texts = [self.passage.words[p].display_text for p in positions]
        return self.say_texts(texts, per_update=per_update, confidence=confidence)

    def say_texts(
        self, texts: Iterable[str], *, per_update: int = 1, confidence: float | None = None
    ) -> list[TrackingDecision]:
        texts = list(texts)
        out = []
        for i in range(0, len(texts), per_update):
            out.append(
                self.send(result(self._next(), texts[i : i + per_update], confidence=confidence))
            )
        return out

    def silence(self) -> TrackingDecision:
        """A chunk with no recitation speech (provider ``NO_SPEECH``): a pause."""
        return self.send(result(self._next(), status=RecognitionStatus.NO_SPEECH))

    def say_ayahs(self, *ayah_ids: str, pause_between: bool = True) -> list[TrackingDecision]:
        """Recite whole Ayahs word by word, with a pause before each when requested."""
        out: list[TrackingDecision] = []
        for ayah_id in ayah_ids:
            if pause_between:
                out.append(self.silence())
            out.extend(self.say(ayah_positions(self.passage, ayah_id)))
        return out

    @property
    def last(self) -> TrackingDecision:
        return self.decisions[-1]

    def confirmed_positions(self) -> list[int]:
        return [d.position for d in self.decisions if d.status is TrackingStatus.POSITION_AVAILABLE]
