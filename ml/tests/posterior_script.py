"""Synthetic CTC frame posteriors for Phase 2 S3 aligner tests.

No audio and no model are involved. Each "recognition result" carries frame
log-probabilities built by the test: for every letter unit of the words to be
"heard", ``frames_per_unit`` frames peaked on that unit (probability
``peak``), a blank frame between units, an optional separator frame after each
word, and blank frames for silence. Substitutions, noise and low confidence are
made by peaking other units or lowering ``peak``.

These frames are an idealised stand-in for a CTC model's output. Tests that
pass on them show that the alignment logic behaves as designed; they say
nothing about the accuracy of any real acoustic model.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from ml.acoustic.letter_units import LETTERS_V1, LetterInventory, word_unit_ids
from ml.acoustic.posterior_aligner import PosteriorAligner, PosteriorAlignerConfig
from ml.data.quran_passages import AssembledPassage
from ml.tests.tracking_script import ayah_positions
from ml.tracking.contracts import (
    FramePosteriors,
    RecognitionResult,
    RecognitionTimings,
    TrackingDecision,
)
from ml.tracking.vocabulary import ProviderKind, RecognitionStatus, TrackingStatus
from ml.tracking.word_tracker import PassageWordTracker, TrackerConfig

FRAME_SHIFT_MS = 20.0


def frame_row(index: int, inventory: LetterInventory, peak: float) -> np.ndarray:
    """One frame of log-probabilities peaked on unit ``index``."""
    rest = (1.0 - peak) / (inventory.size - 1)
    row = np.full(inventory.size, math.log(rest), dtype=np.float32)
    row[index] = math.log(peak)
    return row


class FrameBuilder:
    """Builds synthetic frame sequences for words, silence and noise."""

    def __init__(
        self,
        inventory: LetterInventory = LETTERS_V1,
        *,
        frames_per_unit: int = 1,
        peak: float = 0.9,
        separator: bool = True,
    ) -> None:
        self.inventory = inventory
        self.frames_per_unit = frames_per_unit
        self.peak = peak
        self.separator = separator

    def blank(self, n: int) -> list[np.ndarray]:
        return [frame_row(self.inventory.blank_index, self.inventory, self.peak) for _ in range(n)]

    def units(self, ids: Sequence[int], *, peak: float | None = None) -> list[np.ndarray]:
        p = self.peak if peak is None else peak
        rows: list[np.ndarray] = []
        for k, unit in enumerate(ids):
            if k:
                rows.append(frame_row(self.inventory.blank_index, self.inventory, p))
            rows.extend(frame_row(unit, self.inventory, p) for _ in range(self.frames_per_unit))
        return rows

    def word(self, text: str, *, peak: float | None = None) -> list[np.ndarray]:
        rows = self.units(word_unit_ids(text, self.inventory), peak=peak)
        rows.extend(self.blank(1))
        if self.separator:
            rows.append(frame_row(self.inventory.separator_index, self.inventory, self.peak))
            rows.extend(self.blank(1))
        return rows


def posteriors_result(
    sequence: int,
    rows: Sequence[np.ndarray],
    start_ms: int,
    *,
    inventory: LetterInventory = LETTERS_V1,
    status: RecognitionStatus = RecognitionStatus.OK,
) -> RecognitionResult:
    frames = None
    if rows:
        frames = FramePosteriors(
            unit_inventory_id=inventory.inventory_id,
            unit_inventory=inventory.units,
            blank_index=inventory.blank_index,
            frame_shift_ms=FRAME_SHIFT_MS,
            start_ms=start_ms,
            log_probs=np.vstack(rows).astype(np.float32),
        )
    return RecognitionResult(
        provider_id="synthetic-posteriors",
        provider_kind=ProviderKind.SCRIPTED,
        provider_version="s3-test",
        sequence_number=sequence,
        status=status,
        timings=RecognitionTimings(inference_ms=0.0),
        frame_posteriors=frames,
    )


class PosteriorRun:
    """Drives one posterior-aligner session and one unchanged A4 tracker session."""

    def __init__(
        self,
        passage: AssembledPassage,
        *,
        aligner_config: PosteriorAlignerConfig | None = None,
        tracker_config: TrackerConfig | None = None,
        builder: FrameBuilder | None = None,
    ) -> None:
        self.passage = passage
        self.builder = builder or FrameBuilder()
        self.aligner = PosteriorAligner(aligner_config, self.builder.inventory).start(passage)
        self.tracker = PassageWordTracker(tracker_config).start(passage)
        self.sequence = 0
        self.clock_ms = 0
        self.decisions: list[TrackingDecision] = []
        self.hypotheses: list = []

    def send_rows(self, rows: Sequence[np.ndarray]) -> TrackingDecision:
        self.sequence += 1
        recognition = posteriors_result(
            self.sequence, rows, self.clock_ms, inventory=self.builder.inventory
        )
        self.clock_ms += int(len(rows) * FRAME_SHIFT_MS)
        return self.send(recognition)

    def send(self, recognition: RecognitionResult) -> TrackingDecision:
        hypotheses = self.aligner.update(recognition, self.tracker.anchor())
        self.hypotheses.append(hypotheses)
        decision = self.tracker.update(hypotheses)
        self.decisions.append(decision)
        return decision

    def say(
        self, positions: Iterable[int], *, per_update: int = 1, peak: float | None = None
    ) -> list[TrackingDecision]:
        texts = [self.passage.words[p].display_text for p in positions]
        return self.say_texts(texts, per_update=per_update, peak=peak)

    def say_texts(
        self, texts: Iterable[str], *, per_update: int = 1, peak: float | None = None
    ) -> list[TrackingDecision]:
        texts = list(texts)
        out = []
        for i in range(0, len(texts), per_update):
            rows: list[np.ndarray] = []
            for text in texts[i : i + per_update]:
                rows.extend(self.builder.word(text, peak=peak))
            out.append(self.send_rows(rows))
        return out

    def silence(self, frames: int = 25) -> TrackingDecision:
        """Blank frames: a pause (25 x 20 ms = 500 ms, above the default 400 ms)."""
        return self.send_rows(self.builder.blank(frames))

    def say_ayahs(self, *ayah_ids: str, pause_between: bool = True) -> list[TrackingDecision]:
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
