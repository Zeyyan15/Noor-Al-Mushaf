"""Scoring-point outcome classification (E0-1; S6 §2.1, §3.2, §4.1; ``D-040``).

At each **scoring point** (a time on a clip's audio, from a schedule fixed before any run) the
tracker's single applicable output is compared with the **manual reference word** at that time.

**Every open S6 value is a required argument; this module chooses none of them:**

- the schedule (S6 Q1a): ``ScheduleSpec.fixed_grid(interval_ms=..., offset_ms=...)`` or
  ``ScheduleSpec.word_midpoints()``; there is no default schedule;
- which output applies at a point (S6 Q1b): ``PredictionTiming.AUDIO_TIME`` (the latest
  decision whose audio ends at or before the point) or ``PredictionTiming.DISPLAY_TIME``
  (the latest decision displayed at or before the point; needs display times);
- the near tolerance k (S6 Q15): ``near_tolerance_words`` must be passed. ``None`` means
  **k is not defined**: confirmed non-exact positions are then counted as one class,
  ``CONFIRMED_NOT_EXACT``, with no invented ``NEAR`` / ``WRONG`` split (S6 §2.1).

Rules taken from approved decisions, not chosen here:

- exact match only is ``CORRECT``; ``UNCERTAIN`` is ``ABSTAINED``, never correct; ``NEAR`` and
  ``ABSTAINED`` stay separate classes (``D-040``, user 2026-12-25);
- ``OFF_PASSAGE`` is ``REJECTED``; ``WAITING`` / ``PAUSED`` while a word is recited is
  ``NO_SPEECH``; ``INVALID_AUDIO`` / ``PROCESSING_ERROR`` is ``FAILED`` (S6 §2.1);
- a point inside a ``PAUSE`` interval has no position reference and is unscored (S6 §2.1);
- a point whose reference word is an unscored passage word (unvoiced Basmala, 109:1) is
  unscored and counted (S6 §5, P11);
- a point whose reference lies inside an identical-Ayah copy is scored with the S6 §4.1
  classes and kept **out of the headline** (``D-040``, D-S6-6). At such a point the following
  Ayah has not been recited yet, and the same-breath route can't occur in single-Ayah clips
  (S6 §4.1), so a confirmation there has no ``D-027`` evidence: at the right copy it is
  ``PREMATURE_CONFIRMATION``, at another copy ``WRONG_COPY_CONFIRMATION``.

Before the tracker's first decision applies, its state is its initial ``WAITING`` (A4
``PassageWordTracker``), so the point is classified as ``WAITING`` would be.

Every summary carries the S4 data kind; a ``SYNTHETIC`` summary says so in its first line.
Pure functions: no audio, no model, no I/O.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from ml.acoustic.metrics import DataKind
from ml.data.quran_passages import AssembledPassage
from ml.tracking.identical_ayahs import IdenticalAyahIndex, build_identical_ayah_index
from ml.tracking.vocabulary import TrackingStatus

PAUSE_LABEL = "PAUSE"


class ScoringError(ValueError):
    """Bad scoring inputs (schedule, references, decisions or parameters)."""


# -- references ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReferenceInterval:
    start_ms: int
    end_ms: int  # exclusive
    label: str  # a word ID ``surah:ayah:word`` or ``PAUSE``


@dataclass(frozen=True, slots=True)
class ReferenceTrack:
    """A clip's manual word intervals: contiguous, non-overlapping, covering [0, duration)."""

    clip_id: str
    duration_ms: int
    intervals: tuple[ReferenceInterval, ...]

    def __post_init__(self) -> None:
        if not self.clip_id:
            raise ScoringError("clip_id is required")
        if self.duration_ms <= 0 or not self.intervals:
            raise ScoringError("a reference track needs a positive duration and intervals")
        cursor = 0
        for interval in self.intervals:
            if interval.start_ms != cursor:
                raise ScoringError(f"{self.clip_id}: intervals must be contiguous from 0")
            if interval.end_ms <= interval.start_ms:
                raise ScoringError(f"{self.clip_id}: every interval needs a positive length")
            if not interval.label:
                raise ScoringError(f"{self.clip_id}: every interval needs a label")
            cursor = interval.end_ms
        if cursor != self.duration_ms:
            raise ScoringError(f"{self.clip_id}: intervals must end at the clip duration")

    def label_at(self, time_ms: int) -> str:
        if not 0 <= time_ms < self.duration_ms:
            raise ScoringError(f"{self.clip_id}: scoring time {time_ms} ms is outside the clip")
        for interval in self.intervals:
            if interval.start_ms <= time_ms < interval.end_ms:
                return interval.label
        raise AssertionError("unreachable: intervals cover the clip")


# -- schedule (S6 Q1a: open) -----------------------------------------------------------------


class ScheduleKind(StrEnum):
    FIXED_GRID = "FIXED_GRID"
    WORD_MIDPOINTS = "WORD_MIDPOINTS"


@dataclass(frozen=True, slots=True)
class ScheduleSpec:
    """How scoring times are derived for a clip. Fixed before any run; never from model output."""

    kind: ScheduleKind
    interval_ms: int | None
    offset_ms: int | None

    @classmethod
    def fixed_grid(cls, *, interval_ms: int, offset_ms: int) -> ScheduleSpec:
        if not isinstance(interval_ms, int) or interval_ms <= 0:
            raise ScoringError("interval_ms must be a positive integer")
        if not isinstance(offset_ms, int) or offset_ms < 0:
            raise ScoringError("offset_ms must be a non-negative integer")
        return cls(ScheduleKind.FIXED_GRID, interval_ms, offset_ms)

    @classmethod
    def word_midpoints(cls) -> ScheduleSpec:
        return cls(ScheduleKind.WORD_MIDPOINTS, None, None)

    def times_ms(self, reference: ReferenceTrack) -> tuple[int, ...]:
        if self.kind is ScheduleKind.FIXED_GRID:
            assert self.interval_ms is not None and self.offset_ms is not None
            return tuple(range(self.offset_ms, reference.duration_ms, self.interval_ms))
        return tuple(
            (i.start_ms + i.end_ms - 1) // 2 for i in reference.intervals if i.label != PAUSE_LABEL
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "interval_ms": self.interval_ms,
            "offset_ms": self.offset_ms,
        }


class PredictionTiming(StrEnum):
    """Which tracker output applies at a scoring point (S6 Q1b: open)."""

    AUDIO_TIME = "AUDIO_TIME"  # latest decision whose audio ends at or before the point
    DISPLAY_TIME = "DISPLAY_TIME"  # latest decision displayed at or before the point


@dataclass(frozen=True, slots=True)
class ScoringParameters:
    """All the open S6 values, passed together. No field has a default."""

    schedule: ScheduleSpec
    prediction_timing: PredictionTiming
    near_tolerance_words: int | None  # None: k not defined (S6 Q15)

    def __post_init__(self) -> None:
        if not isinstance(self.schedule, ScheduleSpec):
            raise ScoringError("schedule must be a ScheduleSpec")
        if not isinstance(self.prediction_timing, PredictionTiming):
            raise ScoringError("prediction_timing must be a PredictionTiming")
        k = self.near_tolerance_words
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
            raise ScoringError("near_tolerance_words must be None (undefined) or an integer >= 1")

    def to_dict(self) -> dict[str, object]:
        """Canonical form for the frozen-configuration hash and the run record."""
        return {
            "schedule": self.schedule.to_dict(),
            "prediction_timing": self.prediction_timing.value,
            "near_tolerance_words": self.near_tolerance_words,
        }


# -- decisions -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TimedDecision:
    """One tracker output with the times it applies from."""

    audio_end_ms: int
    status: TrackingStatus
    position: int | None
    display_ms: int | None = None  # wall-clock display time on the stream's clock, if measured
    candidate_positions: tuple[int, ...] | None = None  # None: candidates not exposed

    def __post_init__(self) -> None:
        if not isinstance(self.status, TrackingStatus):
            raise ScoringError("status must be a TrackingStatus")
        if (self.status is TrackingStatus.POSITION_AVAILABLE) != (self.position is not None):
            raise ScoringError("a position is given exactly when the status is POSITION_AVAILABLE")


def decisions_from_timeline(timeline: Sequence[object]) -> tuple[TimedDecision, ...]:
    """Convert E0 runner ``ChunkOutcome`` rows (offline: audio times only, no display times)."""
    return tuple(
        TimedDecision(
            audio_end_ms=c.audio_end_ms,  # type: ignore[attr-defined]
            status=c.status,  # type: ignore[attr-defined]
            position=c.position,  # type: ignore[attr-defined]
        )
        for c in timeline
    )


def _applicable(
    decisions: Sequence[TimedDecision], time_ms: int, timing: PredictionTiming
) -> TimedDecision | None:
    chosen: TimedDecision | None = None
    previous = -1
    for d in decisions:
        key = d.audio_end_ms if timing is PredictionTiming.AUDIO_TIME else d.display_ms
        if key is None:
            raise ScoringError("DISPLAY_TIME needs a display_ms on every decision")
        if key < previous:
            raise ScoringError("decisions must be in time order")
        previous = key
        if key <= time_ms:
            chosen = d
        else:
            break
    return chosen


# -- outcomes --------------------------------------------------------------------------------


class Category(StrEnum):
    NON_AMBIGUOUS = "NON_AMBIGUOUS"  # headline population
    IDENTICAL_AYAH = "IDENTICAL_AYAH"  # separate D-027 table; not in the headline
    UNSCORED = "UNSCORED"


class Outcome(StrEnum):
    CORRECT = "CORRECT"
    NEAR = "NEAR"
    WRONG = "WRONG"
    CONFIRMED_NOT_EXACT = "CONFIRMED_NOT_EXACT"  # k undefined: NEAR and WRONG not split
    ABSTAINED = "ABSTAINED"
    REJECTED = "REJECTED"
    NO_SPEECH = "NO_SPEECH"
    FAILED = "FAILED"
    CORRECT_ABSTENTION = "CORRECT_ABSTENTION"
    CORRECT_ABSTENTION_INCOMPLETE = "CORRECT_ABSTENTION_INCOMPLETE"
    PREMATURE_CONFIRMATION = "PREMATURE_CONFIRMATION"
    WRONG_COPY_CONFIRMATION = "WRONG_COPY_CONFIRMATION"
    OTHER_CONFIRMATION = "OTHER_CONFIRMATION"
    UNSCORED_PAUSE = "UNSCORED_PAUSE"
    UNSCORED_WORD = "UNSCORED_WORD"


D027_VIOLATIONS = frozenset({Outcome.PREMATURE_CONFIRMATION, Outcome.WRONG_COPY_CONFIRMATION})
_CONFIRMED_WRONG = frozenset({Outcome.NEAR, Outcome.WRONG, Outcome.CONFIRMED_NOT_EXACT})


@dataclass(frozen=True, slots=True)
class PointOutcome:
    clip_id: str
    time_ms: int
    reference_label: str
    reference_position: int | None
    status: TrackingStatus
    predicted_position: int | None
    category: Category
    outcome: Outcome

    @property
    def position_error(self) -> int | None:
        """Signed predicted - reference, in words, for confirmed scored points."""
        if self.predicted_position is None or self.reference_position is None:
            return None
        return self.predicted_position - self.reference_position


_STATUS_OUTCOME = {
    TrackingStatus.OFF_PASSAGE: Outcome.REJECTED,
    TrackingStatus.WAITING: Outcome.NO_SPEECH,
    TrackingStatus.PAUSED: Outcome.NO_SPEECH,
    TrackingStatus.INVALID_AUDIO: Outcome.FAILED,
    TrackingStatus.PROCESSING_ERROR: Outcome.FAILED,
}


class ScoringPointClassifier:
    """Classifies scoring points of clips in one passage under one set of parameters."""

    def __init__(
        self,
        passage: AssembledPassage,
        *,
        parameters: ScoringParameters,
        unscored_positions: Collection[int],
    ) -> None:
        if not isinstance(parameters, ScoringParameters):
            raise ScoringError("parameters must be ScoringParameters")
        self.passage = passage
        self.parameters = parameters
        self.unscored_positions = frozenset(unscored_positions)
        self._position_of: Mapping[str, int] = {
            w.word_id: w.passage_word_index for w in passage.words
        }
        self._identical: IdenticalAyahIndex = build_identical_ayah_index(passage)

    @property
    def identical_index(self) -> IdenticalAyahIndex:
        """The passage's identical-Ayah copies (read-only use)."""
        return self._identical

    def classify_clip(
        self, reference: ReferenceTrack, decisions: Sequence[TimedDecision]
    ) -> tuple[PointOutcome, ...]:
        times = self.parameters.schedule.times_ms(reference)
        return tuple(self.classify_point(reference, decisions, t) for t in times)

    def classify_point(
        self, reference: ReferenceTrack, decisions: Sequence[TimedDecision], time_ms: int
    ) -> PointOutcome:
        label = reference.label_at(time_ms)
        decision = _applicable(decisions, time_ms, self.parameters.prediction_timing)
        return self.classify_decision(reference.clip_id, time_ms, label, decision)

    def classify_decision(
        self, clip_id: str, time_ms: int, label: str, decision: TimedDecision | None
    ) -> PointOutcome:
        """Classify one applicable decision (``None``: the tracker's initial ``WAITING``)
        against one reference label (a word ID or ``PAUSE``)."""
        status = decision.status if decision else TrackingStatus.WAITING
        predicted = decision.position if decision else None
        candidates = decision.candidate_positions if decision else None

        def point(ref_pos: int | None, category: Category, outcome: Outcome) -> PointOutcome:
            return PointOutcome(
                clip_id, time_ms, label, ref_pos, status, predicted, category, outcome
            )

        if label == PAUSE_LABEL:
            return point(None, Category.UNSCORED, Outcome.UNSCORED_PAUSE)
        ref_pos = self._position_of.get(label)
        if ref_pos is None:
            raise ScoringError(f"{clip_id}: reference word {label} is not in the passage")
        if ref_pos in self.unscored_positions:
            return point(ref_pos, Category.UNSCORED, Outcome.UNSCORED_WORD)

        copy = self._identical.copy_at(ref_pos)
        if copy is not None:
            return point(
                ref_pos,
                Category.IDENTICAL_AYAH,
                self._identical_outcome(copy, status, predicted, candidates),
            )
        return point(
            ref_pos, Category.NON_AMBIGUOUS, self._ordinary_outcome(ref_pos, status, predicted)
        )

    def _ordinary_outcome(
        self, ref_pos: int, status: TrackingStatus, predicted: int | None
    ) -> Outcome:
        if status is TrackingStatus.UNCERTAIN:
            return Outcome.ABSTAINED
        if status is not TrackingStatus.POSITION_AVAILABLE:
            return _STATUS_OUTCOME[status]
        assert predicted is not None
        if predicted == ref_pos:
            return Outcome.CORRECT
        k = self.parameters.near_tolerance_words
        if k is None:
            return Outcome.CONFIRMED_NOT_EXACT
        return Outcome.NEAR if abs(predicted - ref_pos) <= k else Outcome.WRONG

    def _identical_outcome(
        self,
        copy: tuple[int, int],
        status: TrackingStatus,
        predicted: int | None,
        candidates: tuple[int, ...] | None,
    ) -> Outcome:
        group_index, copy_index = copy
        group = self._identical.groups[group_index]
        if status is TrackingStatus.UNCERTAIN:
            if candidates is None:
                return Outcome.CORRECT_ABSTENTION  # candidates not exposed: can't be incomplete
            listed = all(any(c.contains(p) for p in candidates) for c in group.copies)
            return Outcome.CORRECT_ABSTENTION if listed else Outcome.CORRECT_ABSTENTION_INCOMPLETE
        if status is not TrackingStatus.POSITION_AVAILABLE:
            return _STATUS_OUTCOME[status]
        assert predicted is not None
        if group.copies[copy_index].contains(predicted):
            return Outcome.PREMATURE_CONFIRMATION
        if any(c.contains(predicted) for i, c in enumerate(group.copies) if i != copy_index):
            return Outcome.WRONG_COPY_CONFIRMATION
        return Outcome.OTHER_CONFIRMATION


# -- summary ---------------------------------------------------------------------------------


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True, slots=True)
class ScoringSummary:
    """Counts and S6 §3.2 rates over classified points. Rates are ``None`` on empty denominators."""

    data_kind: DataKind
    parameters: Mapping[str, object]
    counts: Mapping[Category, Mapping[Outcome, int]]
    position_errors: tuple[int, ...]  # signed, non-ambiguous confirmed points

    def _n(self, category: Category, *outcomes: Outcome) -> int:
        row = self.counts.get(category, {})
        return sum(row.get(o, 0) for o in outcomes) if outcomes else sum(row.values())

    @property
    def scored(self) -> int:
        return self._n(Category.NON_AMBIGUOUS)

    @property
    def confirmed(self) -> int:
        return self._n(Category.NON_AMBIGUOUS, Outcome.CORRECT, *_CONFIRMED_WRONG)

    @property
    def accuracy(self) -> float | None:
        """Chunk-level word-position accuracy (headline): CORRECT / non-ambiguous scored."""
        return _rate(self._n(Category.NON_AMBIGUOUS, Outcome.CORRECT), self.scored)

    @property
    def coverage(self) -> float | None:
        return _rate(self.confirmed, self.scored)

    @property
    def confirmed_only_accuracy(self) -> float | None:
        return _rate(self._n(Category.NON_AMBIGUOUS, Outcome.CORRECT), self.confirmed)

    @property
    def false_confirmation_rate(self) -> float | None:
        """Non-ambiguous points only; the overall FCR adds the D-027 violations (S6 §3.2)."""
        return _rate(self._n(Category.NON_AMBIGUOUS, *_CONFIRMED_WRONG), self.confirmed)

    @property
    def uncertain_rate(self) -> float | None:
        return _rate(self._n(Category.NON_AMBIGUOUS, Outcome.ABSTAINED), self.scored)

    @property
    def within_k_accuracy(self) -> float | None:
        """Error analysis only; ``None`` while k is undefined (S6 Q15)."""
        if self.parameters["near_tolerance_words"] is None:
            return None
        return _rate(self._n(Category.NON_AMBIGUOUS, Outcome.CORRECT, Outcome.NEAR), self.scored)

    @property
    def d027_violations(self) -> int:
        return self._n(Category.IDENTICAL_AYAH, *D027_VIOLATIONS)

    @property
    def d027_safe(self) -> bool:
        return self.d027_violations == 0

    def lines(self) -> list[str]:
        notes = {
            DataKind.SYNTHETIC: "SYNTHETIC inputs: a logic check, not a measure of real accuracy.",
            DataKind.VALIDATION: "VALIDATION split: for tuning only; not a final result.",
            DataKind.TEST: "TEST split: final evaluation of one frozen configuration.",
        }
        out = [notes[self.data_kind], f"parameters: {dict(self.parameters)}"]
        for category in Category:
            row = self.counts.get(category, {})
            if row:
                parts = ", ".join(f"{o.value}={n}" for o, n in sorted(row.items()))
                out.append(f"{category.value}: {parts}")
        out.append(f"D-027 violations: {self.d027_violations}")
        return out


def summarise(
    points: Sequence[PointOutcome], *, data_kind: DataKind, parameters: ScoringParameters
) -> ScoringSummary:
    if not isinstance(data_kind, DataKind):
        raise ScoringError("data_kind must be a DataKind")
    counts: dict[Category, Counter[Outcome]] = {}
    errors: list[int] = []
    for p in points:
        counts.setdefault(p.category, Counter())[p.outcome] += 1
        if p.category is Category.NON_AMBIGUOUS and p.position_error is not None:
            errors.append(p.position_error)
    return ScoringSummary(
        data_kind=data_kind,
        parameters=parameters.to_dict(),
        counts={c: dict(row) for c, row in counts.items()},
        position_errors=tuple(errors),
    )
