"""CTC forced alignment of known passage words on S1 letter posteriors.

Given frame log-probabilities over an S1 ``LetterInventory`` (``T x V``; column 0 the CTC
blank, column 1 the word separator) and a sequence of passage words, find the single best
CTC path that reads exactly those words' letter units in order (standard CTC Viterbi: blank,
letter, blank, ...; a repeated letter needs a blank between). The separator is not a target:
its probability is folded into the blank states, so a model may or may not emit it between
words.

The result gives each word a frame span and each letter its aligned frames. It is used offline
by ``mistakes`` (letter evidence) and ``reference_comparison`` (word segments). It does **not**
decide where the reciter is: that remains the S3 aligner and the frozen A4 tracker. It reads
no audio; it is given posteriors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ml.acoustic.letter_units import LETTERS_V1, LetterInventory, word_unit_ids

_NEG = -1e30


class AlignmentError(ValueError):
    """Inputs that cannot be force-aligned."""


@dataclass(frozen=True, slots=True)
class LetterSpan:
    unit_id: int
    first_frame: int
    last_frame: int  # inclusive


@dataclass(frozen=True, slots=True)
class WordSpan:
    word_id: str
    position: int
    first_frame: int  # first letter frame
    last_frame: int  # last letter frame (inclusive): the word's core, used for timing
    segment_first: int  # segment: from the previous word's end (or frame 0) ...
    segment_last: int  # ... to just before the next word's first letter (or the last frame)
    letters: tuple[LetterSpan, ...]


@dataclass(frozen=True, slots=True)
class ForcedAlignment:
    words: tuple[WordSpan, ...]
    log_likelihood: float  # best-path log probability (nats)
    frames: int
    frame_shift_ms: float

    def word_ms(self, span: WordSpan) -> tuple[float, float]:
        """The word's core (first to last letter frame) in milliseconds."""
        return span.first_frame * self.frame_shift_ms, (span.last_frame + 1) * self.frame_shift_ms


def _check(log_probs: np.ndarray, inventory: LetterInventory) -> np.ndarray:
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2 or lp.shape[0] == 0 or lp.shape[1] != inventory.size:
        raise AlignmentError(f"log_probs must be T x {inventory.size} for {inventory.inventory_id}")
    if not np.all(np.isfinite(lp)):
        raise AlignmentError("log_probs must be finite")
    return lp


def force_align(
    log_probs: np.ndarray,
    words: Sequence[tuple[str, int, str]],
    *,
    frame_shift_ms: float,
    inventory: LetterInventory = LETTERS_V1,
) -> ForcedAlignment:
    """Align ``words`` (``(word_id, passage position, display text)``, in reading order)."""
    lp = _check(log_probs, inventory)
    if not words:
        raise AlignmentError("no words to align")
    if not frame_shift_ms > 0:
        raise AlignmentError("frame_shift_ms must be > 0")
    labels: list[int] = []
    owner: list[int] = []  # word index of each label
    for w, (_, _, text) in enumerate(words):
        ids = word_unit_ids(text, inventory)
        labels.extend(ids)
        owner.extend([w] * len(ids))
    blank = inventory.blank_index
    emit_blank = np.logaddexp(lp[:, blank], lp[:, inventory.separator_index])
    states = 2 * len(labels) + 1  # blank, l1, blank, l2, ..., blank
    t_frames = lp.shape[0]
    minimum = len(labels) + sum(1 for a, b in zip(labels, labels[1:], strict=False) if a == b)
    if t_frames < minimum:
        raise AlignmentError(f"{t_frames} frames cannot hold {len(labels)} letter units")

    idx = np.arange(states)
    label_of = np.full(states, -1)
    label_of[1::2] = labels
    # The skip arc (s-2 -> s) is allowed into a letter state whose letter differs from the previous.
    can_skip = np.zeros(states, dtype=bool)
    can_skip[3::2] = np.asarray(labels[1:]) != np.asarray(labels[:-1])
    emit = np.where(idx % 2 == 0, emit_blank[:, None], lp[:, np.maximum(label_of, 0)])

    score = np.full(states, _NEG)
    back = np.zeros((t_frames, states), dtype=np.int32)
    score[:2] = emit[0, :2]
    for t in range(1, t_frames):
        stay = score
        one = np.concatenate(([_NEG], score[:-1]))
        two = np.where(can_skip, np.concatenate(([_NEG, _NEG], score[:-2])), _NEG)
        stacked = np.vstack((stay, one, two))
        choice = np.argmax(stacked, axis=0)
        best = stacked[choice, idx]
        back[t] = idx - choice
        score = np.where(best > _NEG / 2, best + emit[t], _NEG)
    end = states - 1 if score[states - 1] >= score[states - 2] else states - 2
    if score[end] <= _NEG / 2:
        raise AlignmentError("no complete path through every letter")
    path = [0] * t_frames
    s = end
    for t in range(t_frames - 1, -1, -1):
        path[t] = s
        s = int(back[t, s]) if t else s

    letter_frames: dict[int, list[int]] = {}
    for t, s in enumerate(path):
        if s % 2 == 1:
            letter_frames.setdefault(s // 2, []).append(t)
    spans: list[WordSpan] = []
    label_index = 0
    for w, (word_id, position, _) in enumerate(words):
        letters = []
        while label_index < len(labels) and owner[label_index] == w:
            frames = letter_frames[label_index]
            letters.append(LetterSpan(labels[label_index], frames[0], frames[-1]))
            label_index += 1
        spans.append((word_id, position, letters))
    out = []
    for i, (word_id, position, letters) in enumerate(spans):
        seg_first = 0 if i == 0 else letters[0].first_frame
        seg_last = spans[i + 1][2][0].first_frame - 1 if i + 1 < len(spans) else t_frames - 1
        out.append(
            WordSpan(
                word_id,
                position,
                letters[0].first_frame,
                letters[-1].last_frame,
                seg_first,
                seg_last,
                tuple(letters),
            )
        )
    return ForcedAlignment(tuple(out), float(score[end]), t_frames, frame_shift_ms)
