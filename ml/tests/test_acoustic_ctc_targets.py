"""Phase 2 S2: CTC target builder (``ml/acoustic/ctc_targets.py``).

Frozen passages only; no audio.
"""

from __future__ import annotations

import dataclasses

import pytest

from ml.acoustic.ctc_targets import (
    SEPARATOR_POSITION,
    CtcTarget,
    build_ctc_target,
    validate_ctc_target,
)
from ml.acoustic.letter_units import LETTERS_DIACRITICS_V1, LETTERS_V1, word_unit_ids
from ml.tests.tracking_script import ayah_positions, passage


@pytest.fixture(scope="module")
def fatiha():
    return passage(1, 1, 1, 7)


@pytest.fixture(scope="module")
def juz30():
    return passage(78, 1, 114, 6)


@pytest.mark.parametrize("inventory", [LETTERS_V1, LETTERS_DIACRITICS_V1])
def test_full_passage_targets_validate(fatiha, juz30, inventory) -> None:
    for p in (fatiha, juz30):
        target = build_ctc_target(p, inventory)
        assert validate_ctc_target(target, p, inventory) == []
        assert len(target.words) == p.total_words


def test_word_ids_come_from_the_frozen_passage_map(juz30) -> None:
    target = build_ctc_target(juz30)
    for span in target.words:
        assert span.word_id == juz30.position_to_word_id[span.position]
        assert span.word_id == juz30.words[span.position].word_id
        surah, ayah, word = span.word_id.split(":")
        assert span.ayah_id == f"{surah}:{ayah}"


def test_every_unit_maps_back_to_its_word(fatiha) -> None:
    target = build_ctc_target(fatiha)
    for span in target.words:
        for j in range(span.start, span.end):
            assert target.unit_positions[j] == span.position
            assert target.word_id_of_unit(j) == span.word_id
        assert target.unit_ids[span.start : span.end] == word_unit_ids(
            fatiha.words[span.position].display_text
        )


def test_separators_sit_between_words_only(fatiha) -> None:
    target = build_ctc_target(fatiha)
    separators = [j for j, p in enumerate(target.unit_positions) if p == SEPARATOR_POSITION]
    assert len(separators) == fatiha.total_words - 1
    assert target.unit_positions[0] != SEPARATOR_POSITION
    assert target.unit_positions[-1] != SEPARATOR_POSITION
    for j in separators:
        assert target.unit_ids[j] == LETTERS_V1.separator_index
        assert target.word_id_of_unit(j) is None


def test_without_separator_words_are_adjacent(fatiha) -> None:
    target = build_ctc_target(fatiha, include_separator=False)
    assert SEPARATOR_POSITION not in target.unit_positions
    assert validate_ctc_target(target, fatiha, LETTERS_V1) == []
    for a, b in zip(target.words, target.words[1:], strict=False):
        assert a.end == b.start


def test_zero_based_positions_and_order(juz30) -> None:
    target = build_ctc_target(juz30)
    assert [s.position for s in target.words] == list(range(juz30.total_words))
    assert target.words[0].position == 0


def test_repeated_words_get_identical_units_but_distinct_ids(fatiha) -> None:
    # الرحمن الرحيم appears in 1:1 (words 3-4) and 1:3 (words 1-2).
    target = build_ctc_target(fatiha)
    first = target.span_of_position(fatiha.word_id_to_position["1:1:3"])
    second = target.span_of_position(fatiha.word_id_to_position["1:3:1"])
    assert target.unit_ids[first.start : first.end] == target.unit_ids[second.start : second.end]
    assert first.word_id != second.word_id
    assert first.position != second.position


def test_identical_ayahs_have_identical_units_but_distinct_ids(juz30) -> None:
    target = build_ctc_target(juz30)
    for a, b in [("83:9", "83:20"), ("109:3", "109:5"), ("79:33", "80:32"), ("82:13", "83:22")]:
        pa, pb = ayah_positions(juz30, a), ayah_positions(juz30, b)
        assert len(pa) == len(pb)
        for x, y in zip(pa, pb, strict=True):
            sx, sy = target.span_of_position(x), target.span_of_position(y)
            assert target.unit_ids[sx.start : sx.end] == target.unit_ids[sy.start : sy.end]
            assert sx.word_id != sy.word_id


def test_ayah_boundaries_are_flagged(juz30) -> None:
    target = build_ctc_target(juz30)
    starts = [s for s in target.words if s.is_ayah_start]
    ends = [s for s in target.words if s.is_ayah_end]
    assert len(starts) == len(ends) == juz30.total_ayahs == 564
    last = target.words[-1]
    assert last.word_id.startswith("114:6:") and last.is_ayah_end
    for span in starts:
        assert span.position == 0 or juz30.words[span.position - 1].ayah_id != span.ayah_id


def test_subset_targets_follow_selected_positions(juz30) -> None:
    positions = ayah_positions(juz30, "112:1") + ayah_positions(juz30, "112:2")
    target = build_ctc_target(juz30, positions=positions)
    assert [s.position for s in target.words] == positions
    assert validate_ctc_target(target, juz30, LETTERS_V1) == []


@pytest.mark.parametrize("bad", [[], [3, 2], [1, 1], [-1], [10**6], [True]])
def test_invalid_positions_are_rejected(fatiha, bad) -> None:
    with pytest.raises(ValueError):
        build_ctc_target(fatiha, positions=bad)


def test_min_frames_counts_a_blank_between_equal_units() -> None:
    target = CtcTarget("x", "ar-letters-v1", (5, 5, 6, 7, 7, 7), (0,) * 6, (), True)
    assert target.min_frames == 6 + 3


def test_validation_catches_tampering(fatiha) -> None:
    target = build_ctc_target(fatiha)
    span = target.words[2]
    tampered = [
        dataclasses.replace(target, inventory_id="other"),
        dataclasses.replace(
            target, words=(dataclasses.replace(span, word_id="1:9:9"),) + target.words[1:]
        ),
        dataclasses.replace(target, unit_ids=(0,) + target.unit_ids[1:]),
        dataclasses.replace(target, unit_positions=(5,) + target.unit_positions[1:]),
        dataclasses.replace(target, words=target.words[::-1]),
    ]
    for t in tampered:
        assert validate_ctc_target(t, fatiha, LETTERS_V1), t


def test_building_a_target_does_not_change_the_passage(fatiha) -> None:
    before = [(w.display_text, w.text_norm, w.word_id) for w in fatiha.words]
    build_ctc_target(fatiha, LETTERS_DIACRITICS_V1)
    assert [(w.display_text, w.text_norm, w.word_id) for w in fatiha.words] == before
