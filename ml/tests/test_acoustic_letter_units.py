"""Phase 2 S1: Arabic letter units (``ml/acoustic/letter_units.py``).

Uses only the frozen Tanzil text (read-only) and hand-written strings.
"""

from __future__ import annotations

import unicodedata
from functools import lru_cache

import pytest

from ml.acoustic.letter_units import (
    BLANK,
    DIACRITICS,
    INVENTORIES,
    LETTERS,
    LETTERS_DIACRITICS_V1,
    LETTERS_V1,
    SEPARATOR,
    EmptyWordError,
    UnsupportedCharacterError,
    is_dropped_mark,
    letters_only,
    text_units,
    units_to_words,
    word_unit_ids,
    word_units,
)
from ml.data.quran_words import build_quran_word_corpus
from ml.preprocessing.arabic_text import QURANIC_ANNOTATION_MARKS_TO_REMOVE
from ml.tests.tracking_script import passage


@lru_cache(maxsize=1)
def _all_words() -> tuple:
    return tuple(w for seg in build_quran_word_corpus()[0] for w in seg.words)


# -- inventories -------------------------------------------------------------------------


def test_inventories_are_versioned_and_start_with_blank_and_separator() -> None:
    assert set(INVENTORIES) == {"ar-letters-v1", "ar-letters-diacritics-v1"}
    for inventory in INVENTORIES.values():
        assert inventory.units[0] == BLANK
        assert inventory.units[1] == SEPARATOR
        assert inventory.blank_index == 0
        assert inventory.separator_index == 1
        assert len(set(inventory.units)) == inventory.size


def test_letters_only_inventory_has_36_letters_and_no_diacritics() -> None:
    assert LETTERS_V1.size == 2 + 36
    assert len(LETTERS) == 36
    assert not LETTERS_V1.include_diacritics
    assert not any(d in LETTERS_V1 for d in DIACRITICS)


def test_diacritic_inventory_adds_exactly_eleven_marks() -> None:
    assert LETTERS_DIACRITICS_V1.size == LETTERS_V1.size + 11
    assert LETTERS_DIACRITICS_V1.units[: LETTERS_V1.size] == LETTERS_V1.units
    assert LETTERS_DIACRITICS_V1.is_diacritic(LETTERS_DIACRITICS_V1.index("\u0651"))
    assert LETTERS_DIACRITICS_V1.is_letter(LETTERS_DIACRITICS_V1.index("\u0628"))


def test_unknown_unit_lookup_raises() -> None:
    with pytest.raises(UnsupportedCharacterError):
        LETTERS_V1.index("\u0651")


# -- whole-corpus coverage and determinism -------------------------------------------------


def test_every_quran_word_converts_in_both_inventories() -> None:
    words = _all_words()
    assert len(words) == 77881
    for word in words:
        letters = word_units(word.display_text, LETTERS_V1)
        full = word_units(word.display_text, LETTERS_DIACRITICS_V1)
        assert letters, word.word_id
        # Removing diacritic units always gives the letters-only sequence.
        assert letters_only(full) == letters, word.word_id


def test_letter_units_equal_the_frozen_matching_text() -> None:
    for word in _all_words():
        assert "".join(word_units(word.display_text)) == word.text_norm, word.word_id


def test_conversion_is_deterministic() -> None:
    sample = [w.display_text for w in _all_words()[:500]]
    first = [word_unit_ids(t, LETTERS_DIACRITICS_V1) for t in sample]
    second = [word_unit_ids(t, LETTERS_DIACRITICS_V1) for t in sample]
    assert first == second


def test_display_text_is_never_modified() -> None:
    fatiha = passage(1, 1, 1, 7)
    before = [(w.display_text, w.text_norm) for w in fatiha.words]
    for w in fatiha.words:
        word_units(w.display_text, LETTERS_DIACRITICS_V1)
        word_units(w.display_text)
    assert [(w.display_text, w.text_norm) for w in fatiha.words] == before


# -- normalisation edge cases ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\u0671\u0644\u0644\u0651\u064e\u0647\u0650", "\u0627\u0644\u0644\u0647"),  # ٱللَّهِ
        ("\u0623\u0646", "\u0627\u0646"),  # أن: alef with hamza folded
        ("\u0625\u0646", "\u0627\u0646"),  # إن
        ("\u0622\u0645\u0646", "\u0627\u0645\u0646"),  # آمن
        ("\u0639\u0644\u0649", "\u0639\u0644\u064a"),  # على: alef maksura folded
        ("\u0645\u0624\u0645\u0646", "\u0645\u0624\u0645\u0646"),  # مؤمن: ؤ kept
        ("\u0628\u0626\u0631", "\u0628\u0626\u0631"),  # بئر: ئ kept
        ("\u0631\u062d\u0645\u0629", "\u0631\u062d\u0645\u0629"),  # رحمة: ة kept, not ه
        ("\u0643\u0640\u062a\u0627\u0628", "\u0643\u062a\u0627\u0628"),  # tatweel dropped
        ("\u0647\u0650\u06e6", "\u0647\u06e6"),  # small yeh kept as a letter
    ],
)
def test_letters_only_edge_cases(text: str, expected: str) -> None:
    assert "".join(word_units(text)) == expected


def test_annotation_and_pause_marks_are_dropped() -> None:
    base = "\u0642\u0627\u0644"  # قال
    for mark in sorted(QURANIC_ANNOTATION_MARKS_TO_REMOVE):
        assert is_dropped_mark(mark)
        assert word_units(base + mark) == word_units(base)
        assert word_units(base + mark, LETTERS_DIACRITICS_V1) == word_units(
            base, LETTERS_DIACRITICS_V1
        )


def test_diacritic_variant_keeps_marks_after_their_letter() -> None:
    # بِسْمِ: beh kasra, seen sukun, meem kasra
    units = word_units("\u0628\u0650\u0633\u0652\u0645\u0650", LETTERS_DIACRITICS_V1)
    assert units == ("\u0628", "\u0650", "\u0633", "\u0652", "\u0645", "\u0650")


def test_diacritic_marks_follow_canonical_order_whatever_the_typing_order() -> None:
    # رَبِّ: shadda and kasra on beh, typed in both orders. NFC orders them by
    # combining class (kasra 32 before shadda 33), so both give the same units.
    a = word_units("\u0631\u064e\u0628\u0651\u0650", LETTERS_DIACRITICS_V1)
    b = word_units("\u0631\u064e\u0628\u0650\u0651", LETTERS_DIACRITICS_V1)
    assert a == b == ("\u0631", "\u064e", "\u0628", "\u0650", "\u0651")


def test_superscript_alef_is_a_diacritic_unit_only_in_the_diacritic_variant() -> None:
    text = "\u0644\u0670\u0643\u0650\u0646"  # لٰكِن
    assert "\u0670" not in word_units(text)
    assert "\u0670" in word_units(text, LETTERS_DIACRITICS_V1)


def test_nfc_composed_maddah_gives_no_separate_unit() -> None:
    decomposed = "\u0627\u0653\u0645\u0646"  # alef + maddah, composed to آ by NFC
    assert unicodedata.normalize("NFC", decomposed)[0] == "\u0622"
    units = word_units(decomposed, LETTERS_DIACRITICS_V1)
    assert units == ("\u0627", "\u0645", "\u0646")


@pytest.mark.parametrize("bad", ["abc", "\u0628a", "\u0628\u0661", "\u0628.", "\u0628\u060c"])
def test_unsupported_characters_raise(bad: str) -> None:
    with pytest.raises(UnsupportedCharacterError):
        word_units(bad)


def test_unsupported_tashkeel_raises_only_in_the_diacritic_variant() -> None:
    text = "\u0628\u0656"  # beh + subscript alef (U+0656): tashkeel range, not a unit
    assert word_units(text) == ("\u0628",)
    with pytest.raises(UnsupportedCharacterError):
        word_units(text, LETTERS_DIACRITICS_V1)


@pytest.mark.parametrize("bad", ["", "\u0628 \u0628", "\u0628\t", None, 7])
def test_word_input_is_validated(bad: object) -> None:
    with pytest.raises(ValueError):
        word_units(bad)  # type: ignore[arg-type]


def test_a_word_with_no_letter_raises() -> None:
    with pytest.raises(EmptyWordError):
        word_units("\u06de")  # rub el hizb only
    with pytest.raises(EmptyWordError):
        word_units("\u0640\u0651", LETTERS_DIACRITICS_V1)


# -- text helpers --------------------------------------------------------------------------------


def test_text_units_put_one_separator_between_words() -> None:
    units = text_units("\u0628\u0633\u0645  \u0627\u0644\u0644\u0647")
    assert units.count(SEPARATOR) == 1
    assert units_to_words(units) == ["\u0628\u0633\u0645", "\u0627\u0644\u0644\u0647"]


def test_units_to_words_ignores_blanks_and_repeated_separators() -> None:
    units = [BLANK, "\u0628", SEPARATOR, SEPARATOR, BLANK, "\u0627", BLANK]
    assert units_to_words(units) == ["\u0628", "\u0627"]
