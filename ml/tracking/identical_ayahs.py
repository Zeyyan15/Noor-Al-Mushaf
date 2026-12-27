"""Identical-Ayah index for the ``D-027`` uncertainty policy.

Implementation Phase 1, milestone A4. Built only from the selected passage's own
frozen words (``AssembledPassage``); nothing is hard-coded.

Grouping basis: Ayahs whose words have identical **matching text**
(``text_norm``, frozen normalisation ``D-011``/``D-013``). A text matcher cannot
tell such Ayahs apart, whatever their display text. In Al-Fatiha + Juz 30 this
gives the four pairs with identical canonical text documented in
``docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`` §1.4 (83:9/83:20, 83:23/83:35,
84:2/84:5, 109:3/109:5) plus two pairs whose canonical text differs only by a
mark that depends on the neighbouring Ayah (79:33/80:32: a shadda;
82:13/83:22: U+06E2 small high meem). Applying ``D-027`` to those two as well is
stricter, never looser, than the documented policy.

Only copies inside the passage count (design §1.4, R1): a passage holding one
copy has no ambiguity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ml.data.quran_passages import AssembledPassage


@dataclass(frozen=True, slots=True)
class AyahCopy:
    """One occurrence of a repeated Ayah, as zero-based passage positions."""

    ayah_id: str
    first_position: int
    last_position: int

    def contains(self, position: int) -> bool:
        return self.first_position <= position <= self.last_position

    @property
    def positions(self) -> range:
        return range(self.first_position, self.last_position + 1)


@dataclass(frozen=True, slots=True)
class IdenticalAyahGroup:
    """Two or more Ayahs of the passage with identical matching text."""

    copies: tuple[AyahCopy, ...]


class IdenticalAyahIndex:
    """Lookup of repeated-Ayah copies and of the words that distinguish them."""

    def __init__(self, passage: AssembledPassage, groups: tuple[IdenticalAyahGroup, ...]) -> None:
        self._norms = tuple(word.text_norm for word in passage.words)
        self.groups = groups
        self._copy_at: dict[int, tuple[int, int]] = {}
        for group_index, group in enumerate(groups):
            for copy_index, copy in enumerate(group.copies):
                for position in copy.positions:
                    self._copy_at[position] = (group_index, copy_index)

    def copy_at(self, position: int) -> tuple[int, int] | None:
        """``(group index, copy index)`` of the copy holding ``position``, if any."""
        return self._copy_at.get(position)

    def copy(self, group_index: int, copy_index: int) -> AyahCopy:
        return self.groups[group_index].copies[copy_index]

    def following_offset(self, group_index: int, copy_index: int) -> int | None:
        """Words after the copy needed to tell it apart from every other copy.

        ``k`` means: the words at ``last + 1 .. last + k`` of this copy, where
        word ``last + k`` is the first that differs from (or is missing after)
        each other copy. ``None`` when the passage ends before that happens
        (design §1.4, U6: words outside the passage are not used).
        """
        return self._distinguishing_offset(group_index, copy_index, step=1)

    def preceding_offset(self, group_index: int, copy_index: int) -> int | None:
        """Words before the copy needed to tell it apart (``first - k .. first - 1``)."""
        return self._distinguishing_offset(group_index, copy_index, step=-1)

    def _distinguishing_offset(self, group_index: int, copy_index: int, step: int) -> int | None:
        group = self.groups[group_index]
        this = group.copies[copy_index]
        total = len(self._norms)
        needed = 0
        for other_index, other in enumerate(group.copies):
            if other_index == copy_index:
                continue
            k = 1
            while True:
                if step > 0:
                    mine, theirs = this.last_position + k, other.last_position + k
                else:
                    mine, theirs = this.first_position - k, other.first_position - k
                if not 0 <= mine < total:
                    return None
                if not 0 <= theirs < total or self._norms[mine] != self._norms[theirs]:
                    break
                k += 1
            needed = max(needed, k)
        return needed


def build_identical_ayah_index(passage: AssembledPassage) -> IdenticalAyahIndex:
    """Group the passage's Ayahs by identical matching text (two or more copies)."""
    ayah_positions: dict[str, list[int]] = defaultdict(list)
    for word in passage.words:
        ayah_positions[word.ayah_id].append(word.passage_word_index)
    by_text: dict[tuple[str, ...], list[AyahCopy]] = defaultdict(list)
    for ayah_id, positions in ayah_positions.items():
        key = tuple(passage.words[p].text_norm for p in positions)
        by_text[key].append(AyahCopy(ayah_id, positions[0], positions[-1]))
    groups = tuple(
        IdenticalAyahGroup(tuple(sorted(copies, key=lambda c: c.first_position)))
        for copies in by_text.values()
        if len(copies) > 1
    )
    groups = tuple(sorted(groups, key=lambda g: g.copies[0].first_position))
    return IdenticalAyahIndex(passage, groups)
