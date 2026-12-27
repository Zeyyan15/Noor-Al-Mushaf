"""Recitation mistake observations (research prototype; ``docs/RECITATION_ANALYSIS_DESIGN.md``).

Two sources, kept apart and labelled:

1. **Tracker position events** (F-04: ``SKIP_DETECTED``, ``LOW_MATCH_WORD``, ``RESTART`` with
   stable word IDs). They say how the alignment moved, not what was said. A skip becomes a
   *possible omission*; a low match a *possible substitution or unclear recognition*; a restart
   is a *repetition or correction*, which is information, not a mistake.
2. **Letter-level posterior evidence** for words already force-aligned (``forced_alignment``):
   per expected letter, the posterior margin of the expected unit over the best other letter
   in the frames aligned to it, and a free greedy CTC reading of the word's segment. A word is
   reported only when both disagree with the expected text beyond **explicit** thresholds.

Evidence levels:

- ``POSSIBLE``: what every observation here is. The detector is **unvalidated**: there are no
  manually annotated mistakes to measure it against, so its scores are uncalibrated.
- ``CONFIRMED_TEXT_ERROR``: reserved. Emitted only when the analyser is given a
  ``ValidationRecord`` (an annotated validation set, its SHA-256, the measured precision and the
  approval reference). None exists, so nothing is confirmed.
- ``INFORMATION``: not a mistake (a restart, a correction).

Pronunciation differences and Tajweed rules are **named but never emitted**: Muaalem has no
pronunciation or Tajweed labels for this project, and no expert-annotated set exists
(``capabilities()``). Uncertain recognition is never turned into a mistake: a word whose
letters are simply weak (low margin) but whose greedy reading matches the expected text, or a
segment too short to read, gives no observation.

Feedback text describes evidence, never proficiency (``D-007``). Expected text is the canonical
Tanzil display text of the passage word; nothing here changes it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from ml.acoustic.letter_units import LETTERS_V1, LetterInventory, word_unit_ids
from ml.analysis.forced_alignment import ForcedAlignment


class Category(StrEnum):
    WORD_OMISSION = "WORD_OMISSION"
    WORD_SUBSTITUTION = "WORD_SUBSTITUTION"  # or unclear recognition: the system can't tell
    WORD_REPETITION = "WORD_REPETITION"  # a restart / correction
    LETTER_DIFFERENCE = "LETTER_DIFFERENCE"  # letter omission or substitution
    PRONUNCIATION_DIFFERENCE = "PRONUNCIATION_DIFFERENCE"  # named only; never emitted
    POSSIBLE_TAJWEED = "POSSIBLE_TAJWEED"  # named only; never emitted


class Evidence(StrEnum):
    CONFIRMED_TEXT_ERROR = "CONFIRMED_TEXT_ERROR"
    POSSIBLE = "POSSIBLE"
    INFORMATION = "INFORMATION"


NEVER_EMITTED = frozenset({Category.PRONUNCIATION_DIFFERENCE, Category.POSSIBLE_TAJWEED})


def capabilities() -> dict[str, str]:
    """What each category is, today. Shown with every report so nothing is over-claimed."""
    return {
        Category.WORD_OMISSION: "prototype: from tracker skip events; unvalidated",
        Category.WORD_SUBSTITUTION: "prototype: low match or letter evidence; unvalidated",
        Category.WORD_REPETITION: "position event (restart); information, not a mistake",
        Category.LETTER_DIFFERENCE: "prototype: letter posterior evidence; unvalidated",
        Category.PRONUNCIATION_DIFFERENCE: "not implemented: needs pronunciation labels",
        Category.POSSIBLE_TAJWEED: "not implemented: needs expert Tajweed annotations",
    }


class AnalysisError(ValueError):
    """Inputs or settings the analyser refuses."""


@dataclass(frozen=True, slots=True)
class ValidationRecord:
    """Evidence that a detector was measured on annotated validation data (none exists yet)."""

    annotation_sha256: str
    measured_precision: float
    approval_ref: str

    def __post_init__(self) -> None:
        if len(self.annotation_sha256) != 64 or not self.approval_ref.strip():
            raise AnalysisError("a validation record needs the annotation SHA-256 and an approval")
        if not 0 < self.measured_precision <= 1:
            raise AnalysisError("measured_precision must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class LetterDifference:
    op: str  # "substitute", "omit", "insert"
    expected: str | None  # letter unit
    recognised: str | None


@dataclass(frozen=True, slots=True)
class Observation:
    word_id: str
    position: int
    category: Category
    evidence: Evidence
    expected_text: str  # canonical display text (unchanged)
    recognised: str | None  # greedy letter reading of the segment, if any (units, no diacritics)
    score: float | None  # uncalibrated evidence strength; None for position events
    calibrated: bool
    source: str  # "tracker-event" or "letter-posteriors"
    feedback: str
    letters: tuple[LetterDifference, ...] = field(default=())

    def to_dict(self) -> dict[str, object]:
        return {
            "word_id": self.word_id,
            "position": self.position,
            "category": self.category.value,
            "evidence": self.evidence.value,
            "expected_text": self.expected_text,
            "recognised": self.recognised,
            "score": self.score,
            "calibrated": self.calibrated,
            "source": self.source,
            "feedback": self.feedback,
            "letters": [
                {"op": d.op, "expected": d.expected, "recognised": d.recognised}
                for d in self.letters
            ],
        }


# -- 1. tracker events -------------------------------------------------------------------------


def from_tracker_events(
    details: Sequence[Mapping[str, object]], words: Mapping[int, tuple[str, str]]
) -> list[Observation]:
    """F-04 event details -> observations. ``words``: position -> (word_id, display text).

    A detail whose word IDs do not match the passage is refused, never guessed at.
    """
    out: list[Observation] = []
    for d in details:
        event = d.get("event")
        positions = d.get("positions") or []
        word_ids = d.get("word_ids") or []
        if len(positions) != len(word_ids) or not positions:  # type: ignore[arg-type]
            raise AnalysisError(f"{event}: positions and word_ids must be non-empty and match")
        for position, word_id in zip(positions, word_ids, strict=True):  # type: ignore[call-overload]
            if words.get(position, (None,))[0] != word_id:
                raise AnalysisError(f"{event}: {word_id} is not at position {position}")
            text = words[position][1]
            if event == "SKIP_DETECTED":
                out.append(
                    Observation(
                        word_id,
                        position,
                        Category.WORD_OMISSION,
                        Evidence.POSSIBLE,
                        text,
                        None,
                        None,
                        False,
                        "tracker-event",
                        "This word may have been missed: the tracking moved past it "
                        "without hearing it. It may also be a recognition gap.",
                    )
                )
            elif event == "LOW_MATCH_WORD":
                out.append(
                    Observation(
                        word_id,
                        position,
                        Category.WORD_SUBSTITUTION,
                        Evidence.POSSIBLE,
                        text,
                        None,
                        None,
                        False,
                        "tracker-event",
                        "This word was heard only as a weak match. It may have been "
                        "read differently, or the recognition may be unclear.",
                    )
                )
            elif event == "RESTART":
                out.append(
                    Observation(
                        word_id,
                        position,
                        Category.WORD_REPETITION,
                        Evidence.INFORMATION,
                        text,
                        None,
                        None,
                        False,
                        "tracker-event",
                        "You went back and read from this word again.",
                    )
                )
            else:
                raise AnalysisError(f"unknown event {event!r}")
    return out


# -- 2. letter evidence ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LetterEvidenceSettings:
    """Explicit thresholds (no defaults: untuned until annotated data exists)."""

    max_letter_margin: float  # a letter is weak when its mean margin (nats) is below this
    min_weak_fraction: float  # share of weak letters for a word to be reported
    substitution_fraction: float  # share of differing letters to call it a word substitution
    min_segment_frames: int  # shorter segments are not read at all

    def __post_init__(self) -> None:
        for name in ("min_weak_fraction", "substitution_fraction"):
            if not 0 < getattr(self, name) <= 1:
                raise AnalysisError(f"{name} must be in (0, 1]")
        if self.min_segment_frames < 1:
            raise AnalysisError("min_segment_frames must be >= 1")


def greedy_reading(
    log_probs: np.ndarray, inventory: LetterInventory = LETTERS_V1
) -> tuple[int, ...]:
    """Collapse the frame-wise best units, dropping blanks and separators."""
    best = np.argmax(np.asarray(log_probs), axis=1)
    out: list[int] = []
    previous = -1
    for u in best:
        u = int(u)
        if u != previous and u not in (inventory.blank_index, inventory.separator_index):
            out.append(u)
        previous = u
    return tuple(out)


def letter_edits(
    expected: Sequence[int], recognised: Sequence[int]
) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment (substitute, omit = missing from recognised, insert)."""
    n, m = len(expected), len(recognised)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j] + 1,
                d[i, j - 1] + 1,
                d[i - 1, j - 1] + (expected[i - 1] != recognised[j - 1]),
            )
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (expected[i - 1] != recognised[j - 1]):
            if expected[i - 1] != recognised[j - 1]:
                ops.append(("substitute", expected[i - 1], recognised[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops.append(("omit", expected[i - 1], None))
            i -= 1
        else:
            ops.append(("insert", None, recognised[j - 1]))
            j -= 1
    return ops[::-1]


def letter_margins(
    log_probs: np.ndarray, alignment: ForcedAlignment, inventory: LetterInventory = LETTERS_V1
):
    """Per word: the mean margin (expected unit minus best other letter unit) of each letter."""
    lp = np.asarray(log_probs, dtype=np.float64)
    out = []
    for span in alignment.words:
        margins = []
        for letter in span.letters:
            rows = lp[letter.first_frame : letter.last_frame + 1]
            others = rows.copy()
            others[:, [inventory.blank_index, inventory.separator_index, letter.unit_id]] = -np.inf
            margins.append(float(np.mean(rows[:, letter.unit_id] - others.max(axis=1))))
        out.append(tuple(margins))
    return out


def from_letter_evidence(
    log_probs: np.ndarray,
    alignment: ForcedAlignment,
    texts: Mapping[str, str],
    *,
    settings: LetterEvidenceSettings,
    validation: ValidationRecord | None = None,
    inventory: LetterInventory = LETTERS_V1,
) -> list[Observation]:
    """Letter-level observations for aligned words. ``texts``: word_id -> display text."""
    if not isinstance(settings, LetterEvidenceSettings):
        raise AnalysisError("settings must be LetterEvidenceSettings")
    lp = np.asarray(log_probs)
    level = Evidence.CONFIRMED_TEXT_ERROR if validation is not None else Evidence.POSSIBLE
    out: list[Observation] = []
    for span, margins in zip(
        alignment.words, letter_margins(lp, alignment, inventory), strict=True
    ):
        if span.segment_last - span.segment_first + 1 < settings.min_segment_frames:
            continue  # too short to read: no claim either way
        expected = word_unit_ids(texts[span.word_id], inventory)
        reading = greedy_reading(lp[span.segment_first : span.segment_last + 1], inventory)
        weak = sum(m < settings.max_letter_margin for m in margins) / len(margins)
        edits = letter_edits(expected, reading)
        if not edits or weak < settings.min_weak_fraction:
            continue  # the reading matches, or the evidence is not weak enough: no observation
        diffs = tuple(
            LetterDifference(
                op,
                None if e is None else inventory.units[e],
                None if r is None else inventory.units[r],
            )
            for op, e, r in edits
        )
        changed = sum(op != "insert" for op, _, _ in edits) / len(expected)
        category = (
            Category.WORD_SUBSTITUTION
            if changed >= settings.substitution_fraction
            else Category.LETTER_DIFFERENCE
        )
        feedback = (
            "This word may have been read as a different word."
            if category is Category.WORD_SUBSTITUTION
            else "Some letters of this word may have been missed or changed."
        )
        if level is Evidence.POSSIBLE:
            feedback += " Not confirmed: the analysis has not been validated."
        out.append(
            Observation(
                span.word_id,
                span.position,
                category,
                level,
                texts[span.word_id],
                "".join(inventory.units[u] for u in reading) or None,
                round(-min(margins), 3),
                False,
                "letter-posteriors",
                feedback,
                diffs,
            )
        )
    return out
