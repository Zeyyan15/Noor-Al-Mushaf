"""Offline E0 runner structure: model output -> vocabulary mapping -> S3 aligner -> tracker.

Design: ``docs/E0_MODEL_READINESS_REVIEW.md`` §8. **E0 is BLOCKED**; this module is the
audio-independent structure only:

- No audio is loaded here. Each clip supplies its own samples through a callable; this
  module contains **no** audio loader, and none exists for Muaalem.
- No model is loaded here. The model sits behind the ``CtcAcousticModel`` protocol, so
  the provisional checkpoint can be replaced without touching the runner. Tests use a
  synthetic stand-in that returns scripted log-probabilities.
- No evaluation result is produced. A clip record holds the tracker timeline, the
  free-decoded transcript and timings. Headline scoring needs the open S6 scoring-time
  schedule (Q1a, Q1b) and manual word references, so it is not done here.

Pipeline per clip (offline, full-context posteriors; **not streaming**):

1. ``model.log_probs(samples)`` once for the clip, in the model's vocabulary;
2. split into chunks of ``chunk_ms`` of model frames;
3. per chunk: ``map_log_probs`` -> ``RecognitionResult(frame_posteriors=...)`` ->
   ``PosteriorAligner`` session -> unchanged A4 ``PassageWordTracker``;
4. ``greedy_decode`` of the whole clip in the model's vocabulary (transcript diagnostics).

Timings are wall-clock measurements of this offline run (model, mapping, aligner and
tracker) and are labelled as such; they are not ``D-026`` end-to-end latency.

Clip access (E0-2): every clip passes ``ClipAccessGuard.check`` before its samples are read.
Without a guard the runner is synthetic-only. Training-reciter smoke tests (``D-043`` (3)) run
with ``data_kind=None``: their records have no S4 data kind, so S4 reports, scoring summaries
and headline code refuse them by type (``ml.acoustic.training_smoke``). Test-reciter clips run only under a
``FROZEN_TEST`` guard holding a registered ``TestRunAuthorization``, inside ``run()``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ml.acoustic.ctc_vocab import (
    DecodedTranscript,
    MappingDiagnostics,
    VocabularyMapping,
    greedy_decode,
    map_log_probs,
)
from ml.acoustic.metrics import DataKind
from ml.acoustic.posterior_aligner import PosteriorAligner, PosteriorAlignerConfig, WordVariants
from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose
from ml.data.quran_passages import AssembledPassage
from ml.tracking.contracts import RecognitionResult, RecognitionTimings
from ml.tracking.vocabulary import ProviderKind, RecognitionStatus, TrackingStatus
from ml.tracking.word_tracker import PassageWordTracker, TrackerConfig

SAMPLE_RATE_HZ = 16_000


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Identity of the acoustic model behind a run (recorded with every clip record)."""

    model_id: str
    revision: str
    licence_ref: str  # entry in the design doc §3.5 register; required before real use
    provider_kind: ProviderKind
    frame_shift_ms: float

    def __post_init__(self) -> None:
        for name in ("model_id", "revision", "licence_ref"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} is required")
        if not isinstance(self.provider_kind, ProviderKind):
            raise ValueError("provider_kind must be a ProviderKind")
        if not self.frame_shift_ms > 0:
            raise ValueError("frame_shift_ms must be > 0")


@runtime_checkable
class CtcAcousticModel(Protocol):
    """Replaceable model interface: 16 kHz mono float samples in, T x V log-probabilities out."""

    @property
    def info(self) -> ModelInfo: ...

    def log_probs(self, samples: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class E0Clip:
    """One clip to run. ``samples`` is called once; this module never reads audio itself."""

    clip_id: str
    reciter_id: int | str
    passage: AssembledPassage
    samples: Callable[[], np.ndarray]


@dataclass(frozen=True, slots=True)
class ChunkOutcome:
    chunk_index: int
    audio_end_ms: int  # stream time covered so far (audio up to this time; S6 Q1b open)
    status: TrackingStatus
    position: int | None
    word_id: str | None
    last_valid_position: int | None
    mapping_ms: float
    align_ms: float  # aligner + tracker


@dataclass(frozen=True, slots=True)
class E0ClipRecord:
    clip_id: str
    reciter_id: int | str
    data_kind: DataKind | None  # None only for TRAINING_RECITER_DIAGNOSTIC (smoke tests)
    purpose: RunPurpose
    model: ModelInfo
    mapping_id: str
    audio_seconds: float
    frames: int
    timeline: tuple[ChunkOutcome, ...]
    transcript: DecodedTranscript
    diagnostics: tuple[MappingDiagnostics, ...]
    model_ms: float
    timing_note: str = "offline wall-clock on the run's machine; not D-026 end-to-end latency"

    @property
    def confirmed_positions(self) -> list[int]:
        return [
            c.position
            for c in self.timeline
            if c.status is TrackingStatus.POSITION_AVAILABLE and c.position is not None
        ]


class E0Runner:
    """Runs clips through one fixed model + mapping + aligner + tracker configuration."""

    def __init__(
        self,
        model: CtcAcousticModel,
        mapping: VocabularyMapping,
        *,
        data_kind: DataKind | None,
        chunk_ms: int = 500,
        aligner_config: PosteriorAlignerConfig | None = None,
        tracker_config: TrackerConfig | None = None,
        guard: ClipAccessGuard | None = None,
        word_variants: WordVariants | None = None,
    ) -> None:
        if not isinstance(model, CtcAcousticModel):
            raise TypeError("model must implement CtcAcousticModel")
        if data_kind is not None and not isinstance(data_kind, DataKind):
            raise ValueError(
                "data_kind must be a DataKind, or None for training-reciter smoke tests"
            )
        if guard is None:
            if data_kind is not DataKind.SYNTHETIC:
                raise ClipAccessRefused("a non-synthetic run needs an explicit ClipAccessGuard")
            guard = ClipAccessGuard.synthetic()
        if not isinstance(guard, ClipAccessGuard):
            raise TypeError("guard must be a ClipAccessGuard")
        if guard.data_kind is not data_kind:
            # Training-reciter smoke tests have no S4 data kind (None) and must be run with
            # data_kind=None: they are never labelled SYNTHETIC, VALIDATION or TEST.
            raise ClipAccessRefused(
                f"data_kind {data_kind} does not match purpose {guard.purpose.value}"
            )
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be > 0")
        info = model.info
        if chunk_ms % info.frame_shift_ms:
            raise ValueError("chunk_ms must be a whole number of model frames")
        self.model = model
        self.mapping = mapping
        self.data_kind = data_kind
        self.chunk_ms = chunk_ms
        self.frames_per_chunk = int(round(chunk_ms / info.frame_shift_ms))
        self.aligner = PosteriorAligner(aligner_config, mapping.inventory, word_variants)
        self.tracker_config = tracker_config
        self.guard = guard
        if guard.purpose is not RunPurpose.FROZEN_TEST:
            guard.open_run()  # non-test guards are open for the runner's lifetime

    def run_clip(self, clip: E0Clip) -> E0ClipRecord:
        self.guard.check(clip.reciter_id)  # before any sample is read
        info = self.model.info
        samples = np.asarray(clip.samples())
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("samples must be a non-empty 1-D array (16 kHz mono)")
        t0 = time.perf_counter()
        log_probs = np.asarray(self.model.log_probs(samples))
        model_ms = (time.perf_counter() - t0) * 1000.0
        if log_probs.ndim != 2 or log_probs.shape[0] == 0:
            raise ValueError("model returned no frames")

        session = self.aligner.start(clip.passage)
        tracker = PassageWordTracker(self.tracker_config).start(clip.passage)
        timeline: list[ChunkOutcome] = []
        diagnostics: list[MappingDiagnostics] = []
        shift = info.frame_shift_ms
        try:
            for index, first in enumerate(range(0, log_probs.shape[0], self.frames_per_chunk)):
                rows = log_probs[first : first + self.frames_per_chunk]
                start_ms = int(round(first * shift))
                m0 = time.perf_counter()
                posteriors, diag = map_log_probs(
                    self.mapping, rows, frame_shift_ms=shift, start_ms=start_ms
                )
                mapping_ms = (time.perf_counter() - m0) * 1000.0
                recognition = RecognitionResult(
                    provider_id=info.model_id,
                    provider_kind=info.provider_kind,
                    provider_version=info.revision,
                    sequence_number=index + 1,
                    status=RecognitionStatus.OK,
                    timings=RecognitionTimings(inference_ms=model_ms if index == 0 else 0.0),
                    frame_posteriors=posteriors,
                )
                a0 = time.perf_counter()
                hypotheses = session.update(recognition, tracker.anchor())
                decision = tracker.update(hypotheses)
                align_ms = (time.perf_counter() - a0) * 1000.0
                diagnostics.append(diag)
                timeline.append(
                    ChunkOutcome(
                        chunk_index=index,
                        audio_end_ms=int(round((first + rows.shape[0]) * shift)),
                        status=decision.status,
                        position=decision.position,
                        word_id=decision.word_id,
                        last_valid_position=decision.last_valid_position,
                        mapping_ms=mapping_ms,
                        align_ms=align_ms,
                    )
                )
        finally:
            session.close()

        return E0ClipRecord(
            clip_id=clip.clip_id,
            reciter_id=clip.reciter_id,
            data_kind=self.data_kind,
            purpose=self.guard.purpose,
            model=info,
            mapping_id=self.mapping.mapping_id,
            audio_seconds=samples.size / SAMPLE_RATE_HZ,
            frames=int(log_probs.shape[0]),
            timeline=tuple(timeline),
            transcript=greedy_decode(self.mapping, log_probs),
            diagnostics=tuple(diagnostics),
            model_ms=model_ms,
        )

    def run(self, clips: Sequence[E0Clip]) -> list[E0ClipRecord]:
        """Run all clips. Every clip is checked first, so a refused clip stops the run early."""
        if self.guard.purpose is RunPurpose.FROZEN_TEST:
            self.guard.open_run()  # once per authorization
        try:
            for c in clips:
                self.guard.check(c.reciter_id)
            return [self.run_clip(c) for c in clips]
        finally:
            if self.guard.purpose is RunPurpose.FROZEN_TEST:
                self.guard.close_run()
