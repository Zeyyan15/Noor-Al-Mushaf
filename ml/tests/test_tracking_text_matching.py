"""A4: recognised-token handling and letter similarity (``ml/tracking/text_matching.py``)."""

from __future__ import annotations

import pytest

from ml.preprocessing.arabic_text import normalize_arabic_text
from ml.tests.tracking_script import passage as assemble_passage
from ml.tracking.contracts import ContractViolation, Token
from ml.tracking.text_matching import (
    TokenStream,
    edit_distance,
    normalize_for_matching,
    similarity,
)
from ml.tracking.vocabulary import UnitType

W = UnitType.WORD
C = UnitType.CHAR
S = UnitType.SUBWORD


def tokens(unit: UnitType, *texts: str) -> tuple[Token, ...]:
    return tuple(Token(t, unit) for t in texts)


def norms(stream: TokenStream) -> list[tuple[str, bool, bool]]:
    return [(w.norm, w.complete, w.pause_before) for w in stream.words()]


def test_matching_uses_the_frozen_normalisation_and_drops_spaces() -> None:
    fatiha = assemble_passage(1, 1, 1, 7)
    for word in fatiha.words:
        assert normalize_for_matching(word.display_text) == word.text_norm
        assert word.text_norm == normalize_arabic_text(word.display_text)
    # Text without diacritics or marks (as a recogniser may emit) matches the same norm.
    plain = normalize_for_matching(fatiha.words[1].display_text)
    assert normalize_for_matching(plain) == plain
    assert normalize_for_matching("ب س م") == "بسم"


def test_edit_distance_and_similarity() -> None:
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "abd") == 1
    assert edit_distance("", "abc") == 3
    assert edit_distance("kitten", "sitting") == 3
    assert similarity("abcd", "abcd") == 1.0
    assert similarity("abcd", "abce") == pytest.approx(0.75)
    assert similarity("", "abc") == 0.0
    assert 0.0 <= similarity("xyz", "abc") <= 1.0


def test_word_tokens_are_complete_words_and_split_on_whitespace() -> None:
    stream = TokenStream(W, pause_gap_ms=400)
    stream.apply(tokens(W, "ab", "cd ef"), None)
    assert norms(stream) == [("ab", True, False), ("cd", True, False), ("ef", True, False)]


def test_char_tokens_need_a_separator_or_pause_to_complete_a_word() -> None:
    stream = TokenStream(C, pause_gap_ms=400)
    stream.apply(tokens(C, "a", "b", "|", "c", "d"), None)
    assert norms(stream) == [("ab", True, False), ("cd", False, False)]
    stream.mark_pause()  # NO_SPEECH after the last character completes the word
    assert norms(stream) == [("ab", True, False), ("cd", True, False)]
    stream.apply(tokens(C, "e", " "), None)
    assert norms(stream)[-1] == ("e", True, True)


def test_subword_tokens_start_words_with_the_word_marker() -> None:
    stream = TokenStream(S, pause_gap_ms=400)
    stream.apply(tokens(S, "▁ab", "c", "▁de"), None)
    assert norms(stream) == [("abc", True, False), ("de", False, False)]


def test_pause_markers_and_timing_gaps_set_pause_before() -> None:
    stream = TokenStream(W, pause_gap_ms=400)
    stream.apply(
        (
            Token("a", W, start_ms=0, end_ms=100),
            Token("b", W, start_ms=150, end_ms=200),  # 50 ms gap: same breath
            Token("c", W, start_ms=700, end_ms=800),  # 500 ms gap: a pause
        ),
        None,
    )
    stream.mark_pause()
    stream.apply((Token("d", W),), None)
    assert [w.pause_before for w in stream.words()] == [False, False, True, True]


def test_revision_replaces_tokens_from_the_given_time() -> None:
    stream = TokenStream(W, pause_gap_ms=400)
    stream.apply(
        (
            Token("a", W, start_ms=0, end_ms=100),
            Token("x", W, start_ms=200, end_ms=300),
            Token("y", W, start_ms=400, end_ms=500),
        ),
        None,
    )
    stream.apply((Token("b", W, start_ms=200, end_ms=300),), replaces_from_ms=200)
    assert [w.norm for w in stream.words()] == ["a", "b"]


def test_revision_drops_untimed_tokens_rather_than_guessing() -> None:
    stream = TokenStream(W, pause_gap_ms=400)
    stream.apply(tokens(W, "a", "b"), None)
    stream.apply((Token("c", W, start_ms=0, end_ms=10),), replaces_from_ms=500)
    assert [w.norm for w in stream.words()] == ["c"]


def test_low_token_confidence_is_kept_as_the_word_minimum() -> None:
    stream = TokenStream(C, pause_gap_ms=400)
    stream.apply(
        (Token("a", C, confidence=0.9), Token("b", C, confidence=0.4), Token("|", C)), None
    )
    assert stream.words()[0].confidence == pytest.approx(0.4)


def test_tokens_that_normalise_to_nothing_are_not_words_but_keep_their_pause() -> None:
    stream = TokenStream(W, pause_gap_ms=400)
    stream.apply(tokens(W, "a"), None)
    stream.mark_pause()
    stream.apply(tokens(W, "ۖ", "b"), None)  # a lone pause mark, then a word
    assert norms(stream) == [("a", True, False), ("b", True, True)]


def test_phoneme_streams_and_mixed_units_are_rejected() -> None:
    with pytest.raises(ContractViolation):
        TokenStream(UnitType.PHONEME, pause_gap_ms=400)
    stream = TokenStream(W, pause_gap_ms=400)
    with pytest.raises(ContractViolation):
        stream.apply(tokens(C, "a"), None)
