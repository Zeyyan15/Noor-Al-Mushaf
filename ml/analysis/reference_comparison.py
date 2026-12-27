"""Selected-Qari reference comparison (research prototype; gated; ``docs/RECITATION_ANALYSIS_DESIGN.md``).

Design, so different voices, speeds and styles do not count as mistakes:

- **Same words, not same waveform.** Both the user's and the reference's recitation are
  force-aligned to the same canonical passage words (``forced_alignment``), so they are
  compared word by word. Waveforms and spectra are never compared directly.
- **Speaker-robust features.** Each word is represented by its CTC letter **posteriorgram**
  (frames x letter units from the acoustic model), which depends far less on the voice than
  the signal does. Two segments are compared with dynamic time warping over a per-frame
  distance ``-log(sum_v p_user(v) p_ref(v))`` (Bhattacharyya-style inner product), normalised by
  the warping path length, so a slower reading is not a difference.
- **Tempo-normalised timing.** Each word's core duration is divided by the reciter's own median
  word duration, then by the reference's. A ratio far from 1 is a *timing difference* (for
  example a held or shortened vowel), reported as such and **not** as a Tajweed ruling.

Every output is ``POSSIBLE`` and uncalibrated, with explicit thresholds and no defaults.

**Gate.** A reference is used only after it is registered with a dataset, revision, licence
status and an approval reference. The registry starts empty: no reference recitation has been
approved for this purpose (Qari-reference comparison needs its own data and scope approval).
References hold no audio: posteriors are computed at run time from permitted local audio and
are never stored, exported or redistributed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ml.analysis.forced_alignment import ForcedAlignment


class ReferenceRefused(PermissionError):
    """A reference that has not been approved, or inputs that cannot be compared."""


@dataclass(frozen=True, slots=True)
class ReferenceRecitation:
    reference_id: str
    qari_label: str  # a display label agreed with the data owner (no personal data beyond it)
    dataset: str
    revision: str
    licence_status: str
    approval_ref: str

    def __post_init__(self) -> None:
        for name in ("reference_id", "qari_label", "dataset", "revision", "licence_status"):
            if not getattr(self, name).strip():
                raise ReferenceRefused(f"{name} is required")
        if not self.approval_ref.strip():
            raise ReferenceRefused("a reference recitation needs a recorded approval")


class ReferenceRegistry:
    """Approved reference recitations. Empty by default; nothing is pre-registered."""

    def __init__(self) -> None:
        self._items: dict[str, ReferenceRecitation] = {}

    def register(self, reference: ReferenceRecitation) -> None:
        if not isinstance(reference, ReferenceRecitation):
            raise ReferenceRefused("register a ReferenceRecitation")
        if reference.reference_id in self._items:
            raise ReferenceRefused(f"{reference.reference_id} is already registered")
        self._items[reference.reference_id] = reference

    def get(self, reference_id: str) -> ReferenceRecitation:
        try:
            return self._items[reference_id]
        except KeyError:
            raise ReferenceRefused(f"{reference_id!r} is not an approved reference") from None

    def available(self) -> tuple[ReferenceRecitation, ...]:
        return tuple(self._items.values())


def posteriorgram_distance(user: np.ndarray, reference: np.ndarray) -> float:
    """Length-normalised DTW distance between two log-posteriorgrams (frames x units)."""
    a, b = np.exp(np.asarray(user, dtype=np.float64)), np.exp(
        np.asarray(reference, dtype=np.float64)
    )
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not len(a) or not len(b):
        raise ReferenceRefused("posteriorgrams must be non-empty and share one unit inventory")
    local = -np.log(np.clip(a @ b.T, 1e-12, None))
    n, m = local.shape
    cost = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (
                (cost[i - 1, j - 1], steps[i - 1, j - 1]),
                (cost[i - 1, j], steps[i - 1, j]),
                (cost[i, j - 1], steps[i, j - 1]),
            )
            best, length = min(options, key=lambda o: o[0])
            cost[i, j] = best + local[i - 1, j - 1]
            steps[i, j] = length + 1
    return float(cost[n, m] / steps[n, m])


@dataclass(frozen=True, slots=True)
class ComparisonSettings:
    """Explicit thresholds (no defaults: untuned)."""

    max_phonetic_distance: float  # above: a possible pronunciation difference
    max_timing_ratio: float  # outside [1/r, r] after tempo normalisation: a timing difference

    def __post_init__(self) -> None:
        if not self.max_phonetic_distance > 0 or not self.max_timing_ratio > 1:
            raise ReferenceRefused("max_phonetic_distance must be > 0 and max_timing_ratio > 1")


@dataclass(frozen=True, slots=True)
class WordComparison:
    word_id: str
    position: int
    phonetic_distance: float
    timing_ratio: float  # tempo-normalised user / reference duration
    possible_pronunciation_difference: bool
    possible_timing_difference: bool
    evidence: str = "POSSIBLE"
    calibrated: bool = False

    @property
    def feedback(self) -> str | None:
        parts = []
        if self.possible_pronunciation_difference:
            parts.append("may sound different from the reference recitation")
        if self.possible_timing_difference:
            parts.append(
                "was held "
                + ("longer" if self.timing_ratio > 1 else "shorter")
                + " than in the reference, relative to your own pace"
            )
        if not parts:
            return None
        return "This word " + " and ".join(parts) + ". Not a Tajweed ruling; not validated."


def _tempo(alignment: ForcedAlignment) -> np.ndarray:
    durations = np.array([w.last_frame - w.first_frame + 1 for w in alignment.words], dtype=float)
    return durations / np.median(durations)


def compare(
    reference: ReferenceRecitation,
    user_log_probs: np.ndarray,
    user_alignment: ForcedAlignment,
    reference_log_probs: np.ndarray,
    reference_alignment: ForcedAlignment,
    *,
    settings: ComparisonSettings,
) -> list[WordComparison]:
    """Compare the user with an approved reference, word by word, on the same passage words."""
    if not isinstance(reference, ReferenceRecitation):
        raise ReferenceRefused("compare needs an approved ReferenceRecitation from the registry")
    user_ids = [(w.word_id, w.position) for w in user_alignment.words]
    if user_ids != [(w.word_id, w.position) for w in reference_alignment.words]:
        raise ReferenceRefused("both alignments must cover the same passage words in order")
    tu, tr = _tempo(user_alignment), _tempo(reference_alignment)
    out = []
    for i, (u, r) in enumerate(zip(user_alignment.words, reference_alignment.words, strict=True)):
        distance = posteriorgram_distance(
            user_log_probs[u.first_frame : u.last_frame + 1],
            reference_log_probs[r.first_frame : r.last_frame + 1],
        )
        ratio = float(tu[i] / tr[i])
        out.append(
            WordComparison(
                u.word_id,
                u.position,
                round(distance, 4),
                round(ratio, 3),
                distance > settings.max_phonetic_distance,
                not (1 / settings.max_timing_ratio <= ratio <= settings.max_timing_ratio),
            )
        )
    return out


def summary_lines(results: Sequence[WordComparison]) -> list[str]:
    flagged = [r for r in results if r.feedback]
    return [f"{len(results)} words compared; {len(flagged)} possible differences (unvalidated)."]
