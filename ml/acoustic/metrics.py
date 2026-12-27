"""Evaluation metrics (Implementation Phase 2, task S4).

Design reference: ``docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`` §5.4. Two
families are kept **separate** and must never be merged into one number:

1. **Recognition and transcript quality** (diagnostic, §5.4.1): how close a free
   (unconstrained) decoding of the model output is to the reference text.
   - ``unit_error_rate``: edit distance over letter units (blank removed).
   - ``transcript_quality``: word error rate and exact-word accuracy over the
     words of the transcript.
   A good transcript is **not** evidence of correct positions (§5.4.3).

2. **Position-tracking quality** (primary, §5.4.2): how the tracker's decisions
   compare with reference passage positions.
   - ``position_tracking_quality``: accuracy, precision, false-confirmation
     rate, uncertain rate, off-passage rate, coverage and failure rate, plus the
     position error (word distance) of every confirmation.

Rules that apply throughout:
- **Uncertainty is never correct.** Only a ``POSITION_AVAILABLE`` decision at the
  reference position counts as correct. ``UNCERTAIN`` is counted separately; it
  is a safe outcome but lowers accuracy and coverage.
- Decisions whose reference is ``None`` (Basmala words, 109:1, frames with no
  reference) are **unscored** and reported as a count, never dropped silently.
- Every report carries a ``data_kind``. A ``SYNTHETIC`` report describes logic
  tests on made-up inputs and says nothing about real model accuracy;
  ``summary()`` states this in its first line.

Pure functions only: no audio, no model, no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ml.acoustic.letter_units import BLANK, SEPARATOR, LetterInventory, units_to_words
from ml.tracking.vocabulary import TrackingStatus


class DataKind(StrEnum):
    """Where the evaluated inputs came from."""

    SYNTHETIC = "SYNTHETIC"
    VALIDATION = "VALIDATION"
    TEST = "TEST"


_DATA_KIND_NOTE = {
    DataKind.SYNTHETIC: "SYNTHETIC inputs: a logic check, not a measure of real model accuracy.",
    DataKind.VALIDATION: "VALIDATION split: for tuning only; not a final result.",
    DataKind.TEST: "TEST split: final evaluation of one frozen configuration.",
}


def _require_kind(kind: object) -> DataKind:
    if not isinstance(kind, DataKind):
        raise ValueError("data_kind must be a DataKind")
    return kind


# -- edit distance ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EditCounts:
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float | None:
        """Errors / reference length (``None`` for an empty reference)."""
        if self.reference_length == 0:
            return None
        return self.errors / self.reference_length


def edit_counts(reference: Sequence[object], hypothesis: Sequence[object]) -> EditCounts:
    """Levenshtein alignment counts (substitutions, deletions, insertions)."""
    n, m = len(reference), len(hypothesis)
    # cost[i][j] = (total, subs, dels, ins)
    previous = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        current = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                diag = previous[j - 1]
            else:
                d = previous[j - 1]
                diag = (d[0] + 1, d[1] + 1, d[2], d[3])
            up = previous[j]
            up = (up[0] + 1, up[1], up[2] + 1, up[3])
            left = current[j - 1]
            left = (left[0] + 1, left[1], left[2], left[3] + 1)
            current.append(min(diag, up, left))
        previous = current
    total, subs, dels, ins = previous[m]
    del total
    return EditCounts(subs, dels, ins, n)


# -- 1. letter / unit recognition quality ------------------------------------------------


def greedy_ctc_decode(log_probs: np.ndarray, inventory: LetterInventory) -> tuple[str, ...]:
    """Free (best-path) CTC decoding: argmax per frame, collapse repeats, drop blanks.

    Used **only** for transcript quality (design §4.4 step 1), never for positions.
    """
    array = np.asarray(log_probs)
    if array.ndim != 2 or array.shape[1] != inventory.size:
        raise ValueError("log_probs must be frames x inventory size")
    best = array.argmax(axis=1)
    out: list[str] = []
    previous = None
    for index in best:
        index = int(index)
        if index != previous and index != inventory.blank_index:
            out.append(inventory.units[index])
        previous = index
    return tuple(out)


@dataclass(frozen=True, slots=True)
class UnitErrorReport:
    data_kind: DataKind
    counts: EditCounts
    include_separator: bool

    @property
    def unit_error_rate(self) -> float | None:
        return self.counts.rate


def unit_error_rate(
    reference_units: Sequence[str],
    hypothesis_units: Sequence[str],
    *,
    data_kind: DataKind,
    include_separator: bool = False,
) -> UnitErrorReport:
    """Letter-unit error rate. Blanks are always removed; separators only if asked."""
    _require_kind(data_kind)

    def clean(units: Sequence[str]) -> list[str]:
        return [u for u in units if u != BLANK and (include_separator or u != SEPARATOR)]

    return UnitErrorReport(
        data_kind, edit_counts(clean(reference_units), clean(hypothesis_units)), include_separator
    )


# -- 2. transcript quality ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TranscriptReport:
    data_kind: DataKind
    word_counts: EditCounts
    exact_words: int
    reference_words: int

    @property
    def word_error_rate(self) -> float | None:
        return self.word_counts.rate

    @property
    def exact_word_accuracy(self) -> float | None:
        """Reference words matched exactly in the alignment / reference words."""
        if self.reference_words == 0:
            return None
        return self.exact_words / self.reference_words


def transcript_quality(
    reference_units: Sequence[str],
    hypothesis_units: Sequence[str],
    *,
    data_kind: DataKind,
) -> TranscriptReport:
    """Word-level transcript quality; words are split at the separator unit."""
    _require_kind(data_kind)
    ref_words = units_to_words(list(reference_units))
    hyp_words = units_to_words(list(hypothesis_units))
    counts = edit_counts(ref_words, hyp_words)
    exact = counts.reference_length - counts.substitutions - counts.deletions
    return TranscriptReport(data_kind, counts, exact, len(ref_words))


# -- 3-6. position-tracking quality ---------------------------------------------------------

_FAILURE_STATUSES = frozenset({TrackingStatus.INVALID_AUDIO, TrackingStatus.PROCESSING_ERROR})


@dataclass(frozen=True, slots=True)
class PositionReport:
    """Tracking quality over a sequence of decisions (see module rules)."""

    data_kind: DataKind
    total_decisions: int
    unscored: int
    scored: int
    confirmed: int
    correct: int
    within_tolerance: int
    tolerance_words: int
    uncertain: int
    off_passage: int
    failures: int
    other: int
    errors: tuple[int, ...]  # signed: predicted - reference, one per scored confirmation
    reference_words: int
    reference_words_confirmed: int

    def _share(self, count: int, total: int) -> float | None:
        return count / total if total else None

    @property
    def accuracy(self) -> float | None:
        """Correct confirmations / scored decisions. Uncertain counts as not correct."""
        return self._share(self.correct, self.scored)

    @property
    def accuracy_within_tolerance(self) -> float | None:
        return self._share(self.within_tolerance, self.scored)

    @property
    def precision(self) -> float | None:
        """Correct confirmations / scored confirmations."""
        return self._share(self.correct, self.confirmed)

    @property
    def false_confirmation_rate(self) -> float | None:
        """Wrong confirmations / scored confirmations (the safety metric)."""
        return self._share(self.confirmed - self.correct, self.confirmed)

    @property
    def uncertain_rate(self) -> float | None:
        return self._share(self.uncertain, self.scored)

    @property
    def off_passage_rate(self) -> float | None:
        return self._share(self.off_passage, self.scored)

    @property
    def coverage(self) -> float | None:
        """Scored decisions that confirmed any position / scored decisions."""
        return self._share(self.confirmed, self.scored)

    @property
    def word_coverage(self) -> float | None:
        """Distinct reference words correctly confirmed at least once / distinct reference words."""
        return self._share(self.reference_words_confirmed, self.reference_words)

    @property
    def failure_rate(self) -> float | None:
        """``INVALID_AUDIO`` and ``PROCESSING_ERROR`` decisions / all decisions."""
        return self._share(self.failures, self.total_decisions)

    @property
    def mean_abs_error(self) -> float | None:
        if not self.errors:
            return None
        return float(np.mean(np.abs(self.errors)))

    @property
    def median_abs_error(self) -> float | None:
        if not self.errors:
            return None
        return float(np.median(np.abs(self.errors)))

    @property
    def p95_abs_error(self) -> float | None:
        if not self.errors:
            return None
        return float(np.percentile(np.abs(self.errors), 95))

    @property
    def max_abs_error(self) -> int | None:
        if not self.errors:
            return None
        return int(max(abs(e) for e in self.errors))

    @property
    def mean_signed_error(self) -> float | None:
        """Positive: ahead of the reciter; negative: behind."""
        if not self.errors:
            return None
        return float(np.mean(self.errors))

    def summary(self) -> str:
        def fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.3f}"

        return "\n".join(
            [
                _DATA_KIND_NOTE[self.data_kind],
                f"decisions {self.total_decisions} (scored {self.scored}, unscored {self.unscored})",
                f"accuracy {fmt(self.accuracy)}; precision {fmt(self.precision)}; "
                f"false-confirmation rate {fmt(self.false_confirmation_rate)}",
                f"uncertain rate {fmt(self.uncertain_rate)}; off-passage rate "
                f"{fmt(self.off_passage_rate)}; coverage {fmt(self.coverage)}; "
                f"failure rate {fmt(self.failure_rate)}",
                f"position error |words|: mean {fmt(self.mean_abs_error)}, "
                f"p95 {fmt(self.p95_abs_error)}, max {self.max_abs_error}",
            ]
        )


def position_tracking_quality(
    decisions: Sequence[tuple[TrackingStatus, int | None]],
    references: Sequence[int | None],
    *,
    data_kind: DataKind,
    tolerance_words: int = 1,
) -> PositionReport:
    """Score ``(status, position)`` decisions against reference positions.

    ``references[i]`` is the passage position being recited when decision ``i``
    was made, or ``None`` when it is unknown or unscored. A ``POSITION_AVAILABLE``
    decision must carry a position; any other status must not.
    """
    _require_kind(data_kind)
    if len(decisions) != len(references):
        raise ValueError("decisions and references must have the same length")
    if tolerance_words < 0:
        raise ValueError("tolerance_words must be >= 0")
    unscored = confirmed = correct = within = uncertain = off = failures = other = 0
    errors: list[int] = []
    ref_words: set[int] = set()
    hit_words: set[int] = set()
    for (status, position), reference in zip(decisions, references, strict=True):
        if not isinstance(status, TrackingStatus):
            raise ValueError("every decision status must be a TrackingStatus")
        if (status is TrackingStatus.POSITION_AVAILABLE) != (position is not None):
            raise ValueError("only POSITION_AVAILABLE decisions carry a position")
        if status in _FAILURE_STATUSES:
            failures += 1
        if reference is None:
            unscored += 1
            continue
        ref_words.add(reference)
        if status is TrackingStatus.POSITION_AVAILABLE:
            assert position is not None
            confirmed += 1
            error = position - reference
            errors.append(error)
            if error == 0:
                correct += 1
                hit_words.add(reference)
            if abs(error) <= tolerance_words:
                within += 1
        elif status is TrackingStatus.UNCERTAIN:
            uncertain += 1
        elif status is TrackingStatus.OFF_PASSAGE:
            off += 1
        elif status not in _FAILURE_STATUSES:
            other += 1
    return PositionReport(
        data_kind=data_kind,
        total_decisions=len(decisions),
        unscored=unscored,
        scored=len(decisions) - unscored,
        confirmed=confirmed,
        correct=correct,
        within_tolerance=within,
        tolerance_words=tolerance_words,
        uncertain=uncertain,
        off_passage=off,
        failures=failures,
        other=other,
        errors=tuple(errors),
        reference_words=len(ref_words),
        reference_words_confirmed=len(hit_words),
    )
