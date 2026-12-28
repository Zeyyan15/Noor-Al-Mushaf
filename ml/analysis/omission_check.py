"""Whole-Ayah omission check (Issue 2, proposal P3, ``D-062``). Off by default.

Why: the A4 tracker reports a skip only for at most ``max_skip_words`` words inside one
aligner path; longer jumps start a fresh path, and the words jumped over are passed without
evidence either way. In correct recitation this happens all the time (confirmations are
sparse), so "not covered" cannot mean "missed" (``docs/ISSUE2_ROOT_CAUSES.md``, RC4).

What it does: when the tracker confirms a word ``q`` after the previous confirmed word ``p``
(``q > p``), every whole Ayah ``A`` strictly between them that the confirming path did not
cover is checked against the audio itself. The model's frame scores of the recent audio are
force-aligned twice to the passage letters around the jump, **with** ``A`` and **without** it
(same words before and after; a free start in the words before the jump and a free end in the
words at and after ``q``, with leading and trailing filler for speech outside them). If the
audio contains ``A``, the path without it must squeeze ``A``'s letters into the neighbouring
words and loses badly; if ``A`` was not said, the path with it must spend frames on letters
that are not there. ``A`` is reported as *possibly missed* only when the path without it is
better by at least ``min_margin_per_letter`` nats per letter of ``A``. At most one Ayah is
reported per jump (the best margin), and none when that Ayah has a near-identical neighbour
(letter similarity at least ``max_neighbour_similarity``): when one of two such Ayahs is
missing, the audio cannot tell which (validation: the twin of a cut Ayah was sometimes the
better fit), so the check withholds the report rather than name the wrong Ayah.

It never guesses: no check runs when the audio since the confirmation before ``p`` has a gap
(a catch-up skip, ``D-059``), is not in the buffer, or is too long; the check then abstains. It
never moves the highlight, never changes a tracker decision and never relaxes a threshold of
the frozen tracker or aligner; it only adds a ``SKIP_DETECTED`` detail for the Ayah's words. A
finding is a possible omission from model evidence, not a confirmed mistake.

Settings from the ``D-062`` validation calibration (60 complete Juz 30 recitations by the three
validation reciters, as recited and with 255 single-Ayah cuts): ``min_margin_per_letter`` 4.0,
``max_neighbour_similarity`` 0.8 gave no report on correct recitation (highest margin -1.87),
196 of 255 cut Ayahs named, none named wrongly.
"""

from __future__ import annotations

import difflib
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ml.acoustic.letter_units import LETTERS_V1, LetterInventory, word_unit_ids
from ml.data.quran_passages import AssembledPassage
from ml.tracking.contracts import FramePosteriors

_NEG = -np.inf
WordVariants = Callable[[str], Sequence[Sequence[int]]]


@dataclass(frozen=True, slots=True)
class OmissionCheckConfig:
    """Check parameters. ``min_margin_per_letter`` is set from validation data (D-062)."""

    min_margin_per_letter: float = 4.0
    max_neighbour_similarity: float = 0.8
    buffer_s: float = 60.0
    lookback_s: float = 8.0
    lead_words: int = 3
    trail_words: int = 3
    filler_log_penalty: float = 2.0
    max_region_s: float = 45.0
    max_chain_words: int = 80
    max_checks_per_jump: int = 3

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_margin_per_letter):
            raise ValueError("min_margin_per_letter must be finite")
        if not 0.0 < self.max_neighbour_similarity <= 1.0:
            raise ValueError("max_neighbour_similarity must be in (0, 1]")
        for name in ("buffer_s", "max_region_s", "filler_log_penalty"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0")
        if self.lookback_s < 0:
            raise ValueError("lookback_s must be >= 0")
        for name in ("lead_words", "trail_words"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        for name in ("max_chain_words", "max_checks_per_jump"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")


@dataclass(frozen=True, slots=True)
class OmissionCheck:
    """One check of one Ayah (kept for measurement; ``margin`` is None when it abstained)."""

    ayah_id: str
    positions: tuple[int, ...]
    word_ids: tuple[str, ...]
    margin_per_letter: float | None
    reported: bool
    abstained: str | None = None


@dataclass(frozen=True, slots=True)
class _Ayah:
    ayah_id: str
    first: int
    last: int


class OmissionVerifier:
    """Per-session whole-Ayah omission check over the provider's frame posteriors."""

    def __init__(
        self,
        passage: AssembledPassage,
        inventory: LetterInventory = LETTERS_V1,
        config: OmissionCheckConfig | None = None,
        word_variants: WordVariants | None = None,
    ) -> None:
        if inventory.include_diacritics:
            raise ValueError("the omission check uses the letters-only inventory")
        self.passage = passage
        self.inventory = inventory
        self.config = config or OmissionCheckConfig()
        self._chains: list[list[tuple[int, ...]]] = []
        self._letters: list[int] = []
        for word in passage.words:
            spelling = word_unit_ids(word.display_text, inventory)
            chains = [spelling]
            if word_variants is not None:
                for variant in word_variants(word.display_text):
                    chain = tuple(int(u) for u in variant)
                    if chain and chain not in chains:
                        chains.append(chain)
            self._chains.append(chains)
            self._letters.append(len(spelling))
        self._ayahs: list[_Ayah] = []
        for word in passage.words:
            if self._ayahs and self._ayahs[-1].ayah_id == word.ayah_id:
                last = self._ayahs[-1]
                self._ayahs[-1] = _Ayah(last.ayah_id, last.first, word.passage_word_index)
            else:
                self._ayahs.append(
                    _Ayah(word.ayah_id, word.passage_word_index, word.passage_word_index)
                )
        self._twins: set[str] = set()
        ayah_letters = [
            [u for i in range(a.first, a.last + 1) for u in self._chains[i][0]] for a in self._ayahs
        ]
        limit = self.config.max_neighbour_similarity
        for k in range(len(self._ayahs) - 1):
            ratio = difflib.SequenceMatcher(None, ayah_letters[k], ayah_letters[k + 1]).ratio()
            if ratio >= limit:
                self._twins |= {self._ayahs[k].ayah_id, self._ayahs[k + 1].ayah_id}
        self._rows: deque[np.ndarray] = deque()
        self._first_frame = 0  # absolute index of self._rows[0]
        self._frames = 0  # absolute frames seen
        self._shift_ms: float | None = None
        self._next_ms: float | None = None
        self._gaps: list[int] = []  # absolute frame indices a gap precedes
        self._confirmed: list[tuple[int, int]] = []  # (position, absolute frame at confirmation)
        self.checks: list[OmissionCheck] = []

    # -- input -----------------------------------------------------------------------------

    def observe(
        self,
        posteriors: FramePosteriors | None,
        *,
        confirmed_position: int | None,
        covered_positions: Sequence[int] = (),
    ) -> tuple[OmissionCheck, ...]:
        """Add one chunk's new frames; on a forward confirmation, check jumped Ayahs.

        ``posteriors`` is ``None`` when the provider has no new frames yet (it is still
        collecting audio for its next window); that is not a gap. A gap is detected from the
        frames' ``start_ms``: a catch-up skip (``D-059``) makes the next frames start late.
        ``confirmed_position`` is the tracker's position for a ``POSITION_AVAILABLE`` chunk
        (``None`` otherwise). Returns only the checks that **reported** an omission.
        """
        self._append(posteriors)
        if confirmed_position is None:
            return ()
        previous = self._confirmed[-1][0] if self._confirmed else None
        findings: tuple[OmissionCheck, ...] = ()
        if previous is not None and confirmed_position > previous + 1:
            findings = self._check(previous, confirmed_position, set(covered_positions))
        if previous is None or confirmed_position != previous:
            self._confirmed.append((confirmed_position, self._frames))
            del self._confirmed[:-3]
        return findings

    def _append(self, posteriors: FramePosteriors | None) -> None:
        if posteriors is None:
            return
        if posteriors.unit_inventory_id != self.inventory.inventory_id:
            raise ValueError("posteriors use a different unit inventory")
        shift = float(posteriors.frame_shift_ms)
        if self._shift_ms is None:
            self._shift_ms = shift
        elif shift != self._shift_ms:
            raise ValueError("frame shift changed within a session")
        if self._next_ms is None or abs(posteriors.start_ms - self._next_ms) > shift / 2:
            if self._frames:
                self._gaps.append(self._frames)
        rows = np.asarray(posteriors.log_probs, dtype=np.float64)
        for row in rows:
            self._rows.append(row - row.max())
        self._frames += rows.shape[0]
        self._next_ms = posteriors.start_ms + rows.shape[0] * shift
        keep = int(self.config.buffer_s * 1000 / shift)
        while len(self._rows) > keep:
            self._rows.popleft()
            self._first_frame += 1
        self._gaps = [g for g in self._gaps if g > self._first_frame]

    # -- check -------------------------------------------------------------------------------

    def _check(self, p: int, q: int, covered: set[int]) -> tuple[OmissionCheck, ...]:
        cfg = self.config
        candidates = [
            a
            for a in self._ayahs
            if a.first > p and a.last < q and not covered.intersection(range(a.first, a.last + 1))
        ][: cfg.max_checks_per_jump]
        if not candidates:
            return ()
        assert self._shift_ms is not None
        frames_per_s = 1000.0 / self._shift_ms
        anchor_pos, anchor_frame = self._confirmed[-2] if len(self._confirmed) >= 2 else (0, 0)
        start = max(0, anchor_frame - int(cfg.lookback_s * frames_per_s))
        lo_word = max(0, min(anchor_pos, p) - cfg.lead_words)
        hi_word = min(self.passage.total_words - 1, q + cfg.trail_words)
        reason = None
        if start < self._first_frame:
            reason = "audio no longer buffered"
        elif any(start < g <= self._frames for g in self._gaps):
            reason = "audio gap (catch-up skip)"
        elif (self._frames - start) > cfg.max_region_s * frames_per_s:
            reason = "region too long"
        elif hi_word - lo_word + 1 > cfg.max_chain_words:
            reason = "jump too long"
        rows = None
        if reason is None:
            rows = np.array(list(self._rows)[start - self._first_frame :])
            if rows.shape[0] == 0:
                reason = "no audio"
        scored: list[OmissionCheck] = []
        for a in candidates:
            positions = tuple(range(a.first, a.last + 1))
            ids = tuple(self.passage.position_to_word_id[i] for i in positions)
            if reason is not None:
                self.checks.append(OmissionCheck(a.ayah_id, positions, ids, None, False, reason))
                continue
            assert rows is not None
            starts = set(range(lo_word, min(p, a.first - 1) + 1))
            ends = set(range(q, hi_word + 1))
            words = list(range(lo_word, hi_word + 1))
            with_a = self._score(rows, words, starts, ends)
            without = self._score(rows, [w for w in words if w not in positions], starts, ends)
            letters = sum(self._letters[i] for i in positions)
            margin = (without - with_a) / max(1, letters)
            scored.append(OmissionCheck(a.ayah_id, positions, ids, float(margin), False))
        if not scored:
            return ()
        best = max(scored, key=lambda c: c.margin_per_letter or -math.inf)
        out: list[OmissionCheck] = []
        for check in scored:
            if check is best and math.isfinite(check.margin_per_letter or -math.inf):
                if check.margin_per_letter >= cfg.min_margin_per_letter:
                    if check.ayah_id in self._twins:
                        check = OmissionCheck(
                            check.ayah_id,
                            check.positions,
                            check.word_ids,
                            check.margin_per_letter,
                            False,
                            "near-identical neighbour Ayah",
                        )
                    else:
                        check = OmissionCheck(
                            check.ayah_id,
                            check.positions,
                            check.word_ids,
                            check.margin_per_letter,
                            True,
                        )
                        out.append(check)
            self.checks.append(check)
        return tuple(out)

    def _score(self, rows: np.ndarray, words: list[int], starts: set[int], ends: set[int]) -> float:
        """Best path log-score (relative to each frame's best unit) through ``words`` in order."""
        inv = self.inventory
        unit_col: list[int] = []
        pred1: list[int] = []
        pred2: list[int] = []
        entry: list[list[int]] = []  # per chain word: b0 and u1 states of each chain
        exits: list[list[int]] = []  # per chain word: uk, bk, sep states of each chain
        word_states: list[tuple[int, int]] = []
        for w in words:
            first = len(unit_col)
            ent: list[int] = []
            ext: list[int] = []
            for chain in self._chains[w]:
                b0 = len(unit_col)
                unit_col.append(inv.blank_index)
                pred1.append(-1)
                pred2.append(-1)
                last = -1
                for k, u in enumerate(chain):
                    s = len(unit_col)
                    unit_col.append(u)
                    pred1.append(s - 1)
                    pred2.append(s - 2 if k > 0 and chain[k - 1] != u else -1)
                    last = s
                    unit_col.append(inv.blank_index)
                    pred1.append(s)
                    pred2.append(-1)
                sep = len(unit_col)
                unit_col.append(inv.separator_index)
                pred1.append(sep - 1)
                pred2.append(last)
                ent += [b0, b0 + 1]
                ext += [last, last + 1, sep]
            entry.append(ent)
            exits.append(ext)
            word_states.append((first, len(unit_col)))
        n = len(unit_col)
        col = np.array(unit_col)
        p1 = np.array(pred1)
        p2 = np.array(pred2)
        ok1, ok2 = p1 >= 0, p2 >= 0
        p1c, p2c = np.clip(p1, 0, None), np.clip(p2, 0, None)
        start_mask = np.zeros(n, dtype=bool)
        end_mask = np.zeros(n, dtype=bool)
        for j, w in enumerate(words):
            lo, hi = word_states[j]
            if w in starts:
                start_mask[lo:hi] = True
            if w in ends:
                end_mask[lo:hi] = True
        start_entries = np.array(
            [s for j, w in enumerate(words) if w in starts for s in entry[j]], dtype=np.int64
        )
        end_exits = np.array(
            [s for j, w in enumerate(words) if w in ends for s in exits[j]], dtype=np.int64
        )
        # Word j's exits feed word j + 1's entries; rows padded by repeating their own states.
        if len(words) > 1:
            ext_w = max(len(e) for e in exits[:-1])
            ent_w = max(len(e) for e in entry[1:])
            ext_mat = np.array([[e[min(i, len(e) - 1)] for i in range(ext_w)] for e in exits[:-1]])
            ent_mat = np.array([[e[min(i, len(e) - 1)] for i in range(ent_w)] for e in entry[1:]])
        else:
            ext_mat = ent_mat = None
        quiet = [inv.blank_index, inv.separator_index]
        letters = np.ones(rows.shape[1], dtype=bool)
        letters[quiet] = False
        pen = self.config.filler_log_penalty

        def filler(row: np.ndarray) -> float:
            return max(float(row[quiet].max()), float(row[letters].max()) - pen)

        score = np.where(start_mask, rows[0][col], _NEG)
        lead = filler(rows[0])
        trail = _NEG
        for row in rows[1:]:
            best = np.maximum(score, np.where(ok1, score[p1c], _NEG))
            best = np.maximum(best, np.where(ok2, score[p2c], _NEG))
            if ext_mat is not None:
                x = score[ext_mat].max(axis=1, keepdims=True)
                best[ent_mat] = np.maximum(best[ent_mat], x)
            if start_entries.size:
                best[start_entries] = np.maximum(best[start_entries], lead)
            f = filler(row)
            trail = max(trail, float(score[end_exits].max()) if end_exits.size else _NEG) + f
            lead += f
            score = best + row[col]
        final = float(score[end_mask].max()) if end_mask.any() else _NEG
        return max(final, trail)
