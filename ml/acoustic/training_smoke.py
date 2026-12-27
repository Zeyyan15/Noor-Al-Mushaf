"""Training-reciter smoke-test report (``D-043`` (3); E0-7 support, audio-independent code).

A smoke test checks that the pipeline runs end to end on real training-reciter audio: the model
loads, produces frames, the aligner and tracker respond, and how fast it runs on this machine.
It is **not** an evaluation.

How training smoke results are kept apart (S4 ``metrics.py`` is frozen and is not changed):

- Runs use ``RunPurpose.TRAINING_RECITER_DIAGNOSTIC`` and ``data_kind=None``. They are never
  labelled ``SYNTHETIC``, ``VALIDATION`` or ``TEST``.
- Without an S4 ``DataKind`` they **can't enter** S4 reports, ``scoring_points.summarise``
  (headline accuracy) or the S6 statistics, all of which require a ``DataKind``.
- This module produces its own report type, ``TrainingSmokeReport``. It has no accuracy,
  coverage or false-confirmation figure and no scoring-point classes; its letter edit counts
  are against the **dataset** text (a dataset reference, never a manual reference).
- ``experiment_record.require_tuning_inputs`` and ``require_headline_input`` refuse training
  smoke records, and a training record can never be marked as used for tuning or carry a
  target verdict.
- Only training reciters are accepted (``ml.data.mualem_split``); a validation or test
  reciter's record is refused.

Pure functions over runner records: no audio, no model, no I/O.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ml.acoustic.e0_runner import E0ClipRecord
from ml.acoustic.letter_units import SEPARATOR, letters_only
from ml.acoustic.metrics import edit_counts
from ml.acoustic.run_guard import PURPOSE_LABEL, RunPurpose
from ml.data.mualem_split import RECITER_SPLIT
from ml.tracking.vocabulary import TrackingStatus

SMOKE_LABEL = PURPOSE_LABEL[RunPurpose.TRAINING_RECITER_DIAGNOSTIC]
NOT_EVIDENCE = (
    "Not evidence of generalisation or final performance: training-split reciters say nothing "
    "about held-out reciters, and the reference is dataset text, not a manual reference."
)


class SmokeTestError(ValueError):
    """A record that does not belong in a training-reciter smoke test."""


@dataclass(frozen=True, slots=True)
class SmokeClip:
    clip_id: str
    reciter_id: int
    audio_seconds: float
    frames: int
    model_ms: float
    chunks: int
    confirmed_chunks: int
    failed_chunks: int  # INVALID_AUDIO or PROCESSING_ERROR
    letter_errors: int  # free decoding vs. dataset text, letters only, separator excluded
    reference_letters: int


@dataclass(frozen=True, slots=True)
class TrainingSmokeReport:
    """Pipeline health on training reciters. Deliberately has no accuracy figures."""

    clips: tuple[SmokeClip, ...]
    label: str = SMOKE_LABEL
    note: str = NOT_EVIDENCE
    headline_eligible: bool = False
    tuning_eligible: bool = False
    reference_kind: str = "dataset text (not a manual reference)"

    @property
    def audio_seconds(self) -> float:
        return sum(c.audio_seconds for c in self.clips)

    @property
    def real_time_factor(self) -> float | None:
        """Model time / audio time on this machine (offline; not D-026 latency)."""
        audio = self.audio_seconds
        return sum(c.model_ms for c in self.clips) / 1000.0 / audio if audio else None

    @property
    def diagnostic_letter_error_rate(self) -> float | None:
        """Pooled letter edits / reference letters against dataset text. Diagnostic only."""
        total = sum(c.reference_letters for c in self.clips)
        return sum(c.letter_errors for c in self.clips) / total if total else None

    def lines(self) -> list[str]:
        rtf = self.real_time_factor
        ler = self.diagnostic_letter_error_rate
        return [
            self.label,
            self.note,
            f"clips: {len(self.clips)}, audio: {self.audio_seconds:.1f} s",
            (
                f"real-time factor (offline): {rtf:.3f}"
                if rtf is not None
                else "real-time factor: n/a"
            ),
            (
                f"letter error rate vs. dataset text (diagnostic): {ler:.3f}"
                if ler is not None
                else "letter error rate: n/a"
            ),
            f"chunks with a confirmed position: {sum(c.confirmed_chunks for c in self.clips)}"
            f" of {sum(c.chunks for c in self.clips)}",
            f"failed chunks: {sum(c.failed_chunks for c in self.clips)}",
        ]


def _letters(units: Sequence[str]) -> list[str]:
    return [u for u in letters_only(list(units)) if u != SEPARATOR]


def training_smoke_report(
    records: Sequence[E0ClipRecord], reference_units: Mapping[str, Sequence[str]]
) -> TrainingSmokeReport:
    """Summarise runner records of a training-reciter smoke test.

    ``reference_units``: per clip ID, the S1 letter units of the clip's dataset word range
    (S5 ``ClipInput.unit_ids`` turned into labels, or ``word_units`` of its words).
    """
    clips: list[SmokeClip] = []
    for record in records:
        if record.purpose is not RunPurpose.TRAINING_RECITER_DIAGNOSTIC:
            raise SmokeTestError(
                f"{record.clip_id}: a {record.purpose.value} record is not a training smoke test"
            )
        if record.data_kind is not None:
            raise SmokeTestError(f"{record.clip_id}: smoke-test records carry no S4 data kind")
        reciter = record.reciter_id
        if isinstance(reciter, bool) or RECITER_SPLIT.get(reciter) != "train":  # type: ignore[arg-type]
            raise SmokeTestError(f"{record.clip_id}: reciter {reciter} is not a training reciter")
        if record.clip_id not in reference_units:
            raise SmokeTestError(f"{record.clip_id}: no reference units given")
        reference = _letters(reference_units[record.clip_id])
        hypothesis = _letters(record.transcript.letter_units())
        counts = edit_counts(reference, hypothesis)
        statuses = [c.status for c in record.timeline]
        clips.append(
            SmokeClip(
                clip_id=record.clip_id,
                reciter_id=int(reciter),  # type: ignore[arg-type]
                audio_seconds=record.audio_seconds,
                frames=record.frames,
                model_ms=record.model_ms,
                chunks=len(statuses),
                confirmed_chunks=sum(s is TrackingStatus.POSITION_AVAILABLE for s in statuses),
                failed_chunks=sum(
                    s in (TrackingStatus.INVALID_AUDIO, TrackingStatus.PROCESSING_ERROR)
                    for s in statuses
                ),
                letter_errors=counts.errors,
                reference_letters=counts.reference_length,
            )
        )
    return TrainingSmokeReport(tuple(clips))
