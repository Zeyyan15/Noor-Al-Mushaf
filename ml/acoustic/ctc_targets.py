"""CTC target sequences for a selected passage (Implementation Phase 2, task S2).

Design reference: ``docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`` §4.2 and §4.4
step 2. A target is the passage's words, each converted by the S1 tokeniser,
joined by the word separator ``|``, plus an exact map from every unit back to
its source word:

- ``unit_positions[j]`` is the zero-based passage position (``D-005``) of the
  word that unit ``j`` belongs to, or ``SEPARATOR_POSITION`` (-1) for a
  separator;
- ``words`` holds one ``TargetWordSpan`` per word: its passage position, its
  stable global word ID (``surah:ayah:word``) taken from the frozen passage map,
  never recomputed, its Ayah ID, and the half-open unit range it occupies.

Word boundaries come from the canonical word list, so the map is exact by
construction. Repeated words (the same text at several positions) get identical
unit sequences but different positions and word IDs. An Ayah boundary uses the
same separator as any other word boundary; ``is_ayah_start`` and ``is_ayah_end``
record where Ayahs begin and end. Basmala words and 109:1 stay in the target;
whether they are scored is decided by the evaluation (design §4.2 items 3-4).

``positions`` selects a subset of the passage (for example a training clip's
word IDs from the manifest). It must be strictly increasing; nothing is
reordered or invented. No audio is read here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ml.acoustic.letter_units import LETTERS_V1, LetterInventory, word_unit_ids
from ml.data.quran_passages import AssembledPassage

SEPARATOR_POSITION = -1


@dataclass(frozen=True, slots=True)
class TargetWordSpan:
    """One passage word inside a CTC target: units ``[start, end)``."""

    position: int
    word_id: str
    ayah_id: str
    start: int
    end: int
    is_ayah_start: bool
    is_ayah_end: bool


@dataclass(frozen=True, slots=True)
class CtcTarget:
    """A CTC target sequence with its exact unit-to-word map."""

    passage_id: str
    inventory_id: str
    unit_ids: tuple[int, ...]
    unit_positions: tuple[int, ...]
    words: tuple[TargetWordSpan, ...]
    include_separator: bool

    def __len__(self) -> int:
        return len(self.unit_ids)

    @property
    def min_frames(self) -> int:
        """Fewest frames a CTC path needs: one per unit, plus a blank between equal neighbours."""
        repeats = sum(1 for a, b in zip(self.unit_ids, self.unit_ids[1:], strict=False) if a == b)
        return len(self.unit_ids) + repeats

    def word_id_of_unit(self, index: int) -> str | None:
        """Global word ID of unit ``index`` (``None`` for a separator)."""
        position = self.unit_positions[index]
        if position == SEPARATOR_POSITION:
            return None
        return self._span_at(position).word_id

    def span_of_position(self, position: int) -> TargetWordSpan:
        return self._span_at(position)

    def _span_at(self, position: int) -> TargetWordSpan:
        for span in self.words:
            if span.position == position:
                return span
        raise KeyError(position)


def _ayah_flags(passage: AssembledPassage, position: int) -> tuple[bool, bool]:
    word = passage.words[position]
    start = position == 0 or passage.words[position - 1].ayah_id != word.ayah_id
    last = position == passage.total_words - 1
    end = last or passage.words[position + 1].ayah_id != word.ayah_id
    return start, end


def build_ctc_target(
    passage: AssembledPassage,
    inventory: LetterInventory = LETTERS_V1,
    *,
    positions: Iterable[int] | None = None,
    include_separator: bool = True,
) -> CtcTarget:
    """Build the CTC target for ``passage`` (or the selected ``positions`` of it)."""
    if positions is None:
        selected = list(range(passage.total_words))
    else:
        selected = list(positions)
    if not selected:
        raise ValueError("a CTC target needs at least one word")
    for position in selected:
        if (
            not isinstance(position, int)
            or isinstance(position, bool)
            or not 0 <= position < passage.total_words
        ):
            raise ValueError(f"position {position!r} is outside passage {passage.passage_id}")
    if any(b <= a for a, b in zip(selected, selected[1:], strict=False)):
        raise ValueError("positions must be strictly increasing")

    unit_ids: list[int] = []
    unit_positions: list[int] = []
    spans: list[TargetWordSpan] = []
    for k, position in enumerate(selected):
        if k and include_separator:
            unit_ids.append(inventory.separator_index)
            unit_positions.append(SEPARATOR_POSITION)
        word = passage.words[position]
        word_id = passage.position_to_word_id[position]
        if word.word_id != word_id or word.passage_word_index != position:
            raise ValueError(f"passage map and word record disagree at position {position}")
        ids = word_unit_ids(word.display_text, inventory)
        start = len(unit_ids)
        unit_ids.extend(ids)
        unit_positions.extend([position] * len(ids))
        is_start, is_end = _ayah_flags(passage, position)
        spans.append(
            TargetWordSpan(
                position=position,
                word_id=word_id,
                ayah_id=word.ayah_id,
                start=start,
                end=len(unit_ids),
                is_ayah_start=is_start,
                is_ayah_end=is_end,
            )
        )
    return CtcTarget(
        passage_id=passage.passage_id,
        inventory_id=inventory.inventory_id,
        unit_ids=tuple(unit_ids),
        unit_positions=tuple(unit_positions),
        words=tuple(spans),
        include_separator=include_separator,
    )


def validate_ctc_target(
    target: CtcTarget,
    passage: AssembledPassage,
    inventory: LetterInventory,
) -> list[str]:
    """Return every inconsistency between ``target``, the frozen passage and ``inventory``."""
    problems: list[str] = []
    if target.inventory_id != inventory.inventory_id:
        problems.append("inventory ID differs")
    if target.passage_id != passage.passage_id:
        problems.append("passage ID differs")
    if len(target.unit_ids) != len(target.unit_positions):
        problems.append("unit_ids and unit_positions differ in length")
        return problems
    for j, unit in enumerate(target.unit_ids):
        if not 0 <= unit < inventory.size:
            problems.append(f"unit {j} index {unit} is outside the inventory")
        elif unit == inventory.blank_index:
            problems.append(f"unit {j} is the CTC blank")
        elif (unit == inventory.separator_index) != (
            target.unit_positions[j] == SEPARATOR_POSITION
        ):
            problems.append(f"unit {j}: separator and its position marker disagree")
    previous_end = 0
    previous_position = -1
    for span in target.words:
        if not 0 <= span.position < passage.total_words:
            problems.append(f"span position {span.position} is outside the passage")
            continue
        if span.position <= previous_position:
            problems.append("word spans are not in increasing passage order")
        if passage.position_to_word_id[span.position] != span.word_id:
            problems.append(f"word ID at position {span.position} differs from the passage")
        if passage.words[span.position].ayah_id != span.ayah_id:
            problems.append(f"Ayah ID at position {span.position} differs from the passage")
        if span.end <= span.start:
            problems.append(f"word at position {span.position} has no units")
        gap = span.start - previous_end
        expected_gap = 1 if (span is not target.words[0] and target.include_separator) else 0
        if gap != expected_gap:
            problems.append(f"unexpected units between words before position {span.position}")
        if any(p != span.position for p in target.unit_positions[span.start : span.end]):
            problems.append(f"unit map of position {span.position} is inconsistent")
        expected = word_unit_ids(passage.words[span.position].display_text, inventory)
        if tuple(target.unit_ids[span.start : span.end]) != expected:
            problems.append(f"units of position {span.position} differ from the tokeniser")
        previous_end = span.end
        previous_position = span.position
    if target.words and previous_end != len(target.unit_ids):
        problems.append("units after the last word")
    return problems
