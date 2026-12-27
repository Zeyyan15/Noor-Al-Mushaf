"""E0 prep: model vocabulary -> ``ar-letters-v1`` mapping (``ml/acoustic/ctc_vocab.py``).

Synthetic frame log-probabilities over the provisional candidate's real token list
(``vocab.json`` text, no weights). No audio and no model: these tests check the mapping
rules, not any model's accuracy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.acoustic.ctc_vocab import (
    DEFAULT_FLOOR_LOG_PROB,
    JONATASGROSMAN_XLSR53_AR_VOCAB,
    AbsentUnitPolicy,
    ModelVocabulary,
    TokenRole,
    VocabularyError,
    build_vocabulary_mapping,
    greedy_decode,
    jonatasgrosman_vocabulary,
    map_log_probs,
)
from ml.acoustic.letter_units import BLANK, LETTERS_DIACRITICS_V1, LETTERS_V1, SEPARATOR
from ml.acoustic.metrics import greedy_ctc_decode
from ml.preprocessing.arabic_text import normalize_arabic_text

ALEF, ALEF_HAMZA_ABOVE, ALEF_HAMZA_BELOW, ALEF_MADDA = "\u0627", "\u0623", "\u0625", "\u0622"
ALEF_MAKSURA, YEH, LAM, BEH, MEEM = "\u0649", "\u064a", "\u0644", "\u0628", "\u0645"
FATHA, SHADDA, TATWEEL = "\u064e", "\u0651", "\u0640"
SMALL_WAW, WAW = "\u06e5", "\u0648"


@pytest.fixture(scope="module")
def vocab() -> ModelVocabulary:
    return jonatasgrosman_vocabulary()


@pytest.fixture(scope="module")
def mapping(vocab):
    return build_vocabulary_mapping(vocab)


def rows(vocab: ModelVocabulary, tokens: list[str], peak: float = 0.9) -> np.ndarray:
    """One log-softmax frame per token, peaked on that token."""
    out = np.full((len(tokens), vocab.size), math.log((1 - peak) / (vocab.size - 1)))
    for i, token in enumerate(tokens):
        out[i, vocab.tokens.index(token)] = math.log(peak)
    return out.astype(np.float32)


# -- vocabulary and roles -------------------------------------------------------------------


def test_real_vocabulary_shape(vocab):
    assert vocab.size == 51
    assert vocab.blank_token == "<pad>" and vocab.blank_index == 0
    assert vocab.word_delimiter == "|" and vocab.delimiter_index == 4
    assert vocab.tokens[:6] == ("<pad>", "<s>", "</s>", "<unk>", "|", "-")


def test_roles_of_every_token(mapping):
    by_role = {r: [t.token for t in mapping.tokens_with_role(r)] for r in TokenRole}
    assert by_role[TokenRole.BLANK] == ["<pad>"]
    assert by_role[TokenRole.SEPARATOR] == ["|"]
    assert by_role[TokenRole.SPECIAL] == ["<s>", "</s>", "<unk>"]
    assert by_role[TokenRole.UNMAPPED] == ["-"]
    assert by_role[TokenRole.NON_LETTER] == [TATWEEL]
    assert by_role[TokenRole.DIACRITIC] == [chr(c) for c in range(0x064B, 0x0653)]
    assert len(by_role[TokenRole.LETTER]) == 36
    assert sum(len(v) for v in by_role.values()) == 51


def test_letters_come_from_the_frozen_normaliser(mapping):
    for t in mapping.tokens_with_role(TokenRole.LETTER):
        assert t.unit == normalize_arabic_text(t.token)
        assert t.unit in LETTERS_V1


def test_hamza_alef_forms_and_maksura_fold(mapping):
    assert {mapping.tokens[i].token for i in mapping.source_indices(ALEF)} == {
        ALEF,
        ALEF_HAMZA_ABOVE,
        ALEF_HAMZA_BELOW,
        ALEF_MADDA,
    }
    assert {mapping.tokens[i].token for i in mapping.source_indices(YEH)} == {YEH, ALEF_MAKSURA}
    # Hamza carriers and teh marbuta stay distinct S1 letters.
    for letter in ("\u0621", "\u0624", "\u0626", "\u0629"):
        assert [mapping.tokens[i].token for i in mapping.source_indices(letter)] == [letter]


def test_absent_units_are_the_small_letters(mapping):
    assert mapping.absent_units == ("\u06e5", "\u06e6", "\u06e7", "\u06e8")
    assert mapping.source_indices(SMALL_WAW) == ()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(mapping={"<pad>": 0, "|": 2}), "0..V-1"),
        (dict(mapping={"<pad>": 0, "|": 0}), "0..V-1"),
    ],
)
def test_vocabulary_ids_must_be_contiguous(kwargs, message):
    with pytest.raises(VocabularyError, match=message):
        ModelVocabulary.from_mapping("x", blank_token="<pad>", word_delimiter="|", **kwargs)


def test_vocabulary_validation():
    with pytest.raises(VocabularyError, match="blank_token"):
        ModelVocabulary("x", ("a", "|"), "<pad>", "|")
    with pytest.raises(VocabularyError, match="word_delimiter"):
        ModelVocabulary("x", ("<pad>", "a"), "<pad>", "|")
    with pytest.raises(VocabularyError, match="unique"):
        ModelVocabulary("x", ("<pad>", "|", "|"), "<pad>", "|")
    with pytest.raises(VocabularyError, match="special"):
        ModelVocabulary("x", ("<pad>", "|"), "<pad>", "|", frozenset({"<pad>"}))


def test_diacritic_inventory_is_refused(vocab):
    with pytest.raises(VocabularyError, match="letters-only"):
        build_vocabulary_mapping(vocab, LETTERS_DIACRITICS_V1)


def test_share_policy_needs_an_explicit_complete_map(vocab):
    with pytest.raises(VocabularyError, match="explicit"):
        build_vocabulary_mapping(vocab, absent_policy=AbsentUnitPolicy.SHARE)
    with pytest.raises(VocabularyError, match="without a source"):
        build_vocabulary_mapping(
            vocab, absent_policy=AbsentUnitPolicy.SHARE, shared_sources={SMALL_WAW: [WAW]}
        )
    with pytest.raises(VocabularyError, match="not an absent unit"):
        build_vocabulary_mapping(
            vocab, absent_policy=AbsentUnitPolicy.SHARE, shared_sources={WAW: [WAW]}
        )
    with pytest.raises(VocabularyError, match="only used with"):
        build_vocabulary_mapping(vocab, shared_sources={SMALL_WAW: [WAW]})


def test_mapping_id_changes_with_every_choice(vocab):
    a = build_vocabulary_mapping(vocab).mapping_id
    b = build_vocabulary_mapping(vocab, floor_log_prob=-20.0).mapping_id
    assert a != b and a.startswith("jonatasgrosman-xlsr53-ar@af46c2d8->ar-letters-v1/")
    assert build_vocabulary_mapping(vocab).mapping_id == a


# -- posterior path: blank semantics and mass accounting --------------------------------------------


def test_blank_column_is_copied_bit_for_bit(vocab, mapping):
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(40, vocab.size))
    log_probs = (logits - np.log(np.exp(logits).sum(1, keepdims=True))).astype(np.float32)
    post, _ = map_log_probs(mapping, log_probs, frame_shift_ms=20.0, start_ms=0)
    assert np.array_equal(post.log_probs[:, LETTERS_V1.blank_index], log_probs[:, 0])
    assert np.array_equal(post.log_probs[:, LETTERS_V1.separator_index], log_probs[:, 4])


@pytest.mark.parametrize("token", [FATHA, SHADDA, TATWEEL, "<unk>", "<s>", "</s>", "-"])
def test_excluded_tokens_never_add_to_the_blank(vocab, mapping, token):
    """A frame dominated by a diacritic/special/unmapped token keeps the model's own blank value."""
    frame = rows(vocab, [token], peak=0.97)
    post, diag = map_log_probs(mapping, frame, frame_shift_ms=20.0, start_ms=0)
    assert post.log_probs[0, 0] == pytest.approx(frame[0, 0])  # tiny, unchanged
    assert math.exp(post.log_probs[0, 0]) < 0.01
    assert math.exp(diag.excluded_log_mass[0]) > 0.97
    role = mapping.tokens[vocab.tokens.index(token)].role
    assert diag.argmax_role_counts[role] == 1


def test_probability_mass_is_partitioned_not_renormalised(vocab, mapping):
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(25, vocab.size))
    log_probs = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    post, diag = map_log_probs(mapping, log_probs.astype(np.float32), frame_shift_ms=20, start_ms=0)
    present = [i for i, u in enumerate(LETTERS_V1.units) if u not in mapping.absent_units]
    total = np.exp(post.log_probs[:, present].astype(np.float64)).sum(1) + np.exp(
        diag.excluded_log_mass
    )
    np.testing.assert_allclose(total, 1.0, atol=1e-5)
    # Rows over S1 alone sum to less than one by exactly the excluded mass.
    assert np.all(np.exp(post.log_probs[:, present].astype(np.float64)).sum(1) < 1.0)


def test_folded_letters_are_summed(vocab, mapping):
    frame = np.full((1, vocab.size), math.log(0.1 / 47))
    frame[0, vocab.tokens.index(ALEF_HAMZA_ABOVE)] = math.log(0.5)
    frame[0, vocab.tokens.index(ALEF)] = math.log(0.2)
    frame[0, vocab.tokens.index(ALEF_MADDA)] = math.log(0.1)
    frame[0, vocab.tokens.index(ALEF_HAMZA_BELOW)] = math.log(0.1)
    post, _ = map_log_probs(mapping, frame.astype(np.float32), frame_shift_ms=20, start_ms=0)
    assert math.exp(post.log_probs[0, LETTERS_V1.index(ALEF)]) == pytest.approx(0.9, rel=1e-5)


def test_absent_letter_gets_the_floor(vocab, mapping):
    post, diag = map_log_probs(mapping, rows(vocab, [WAW]), frame_shift_ms=20, start_ms=0)
    assert post.log_probs[0, LETTERS_V1.index(SMALL_WAW)] == pytest.approx(DEFAULT_FLOOR_LOG_PROB)
    assert diag.absent_policy is AbsentUnitPolicy.FLOOR


def test_share_policy_copies_letter_evidence_never_blank(vocab):
    shared = build_vocabulary_mapping(
        vocab,
        absent_policy=AbsentUnitPolicy.SHARE,
        shared_sources={"\u06e5": [WAW], "\u06e6": [YEH], "\u06e7": [YEH], "\u06e8": ["\u0646"]},
    )
    frame = rows(vocab, [WAW])
    post, _ = map_log_probs(shared, frame, frame_shift_ms=20, start_ms=0)
    assert (
        post.log_probs[0, LETTERS_V1.index(SMALL_WAW)] == post.log_probs[0, LETTERS_V1.index(WAW)]
    )
    assert post.log_probs[0, 0] == frame[0, 0]


def test_output_is_valid_s1_frame_posteriors(vocab, mapping):
    post, _ = map_log_probs(mapping, rows(vocab, [LAM, "<pad>"]), frame_shift_ms=20, start_ms=40)
    assert post.unit_inventory_id == "ar-letters-v1"
    assert post.unit_inventory == LETTERS_V1.units
    assert post.blank_index == 0 and post.start_ms == 40 and post.log_probs.dtype == np.float32


@pytest.mark.parametrize(
    "bad, message",
    [
        (np.zeros((3, 51), dtype=np.float32), "log-softmax"),  # logits, not log-probs
        (np.zeros((3, 50), dtype=np.float32), "vocabulary size"),
        (np.zeros((0, 51), dtype=np.float32), "vocabulary size"),
        (np.full((2, 51), np.nan, dtype=np.float32), "finite"),
        ([[0.0] * 51], "numpy"),
    ],
)
def test_bad_inputs_are_refused(mapping, bad, message):
    with pytest.raises(VocabularyError, match=message):
        map_log_probs(mapping, bad, frame_shift_ms=20, start_ms=0)


# -- token path: CTC decoding in the model's vocabulary -------------------------------------------


def test_repeated_letter_needs_a_blank_between(vocab, mapping):
    two = greedy_decode(mapping, rows(vocab, [LAM, "<pad>", LAM]))
    one = greedy_decode(mapping, rows(vocab, [LAM, LAM, LAM]))
    assert two.words[0].letters == (LAM, LAM)
    assert one.words[0].letters == (LAM,)
    assert one.symbols[0].first_frame == 0 and one.symbols[0].last_frame == 2


def test_diacritic_between_identical_letters_separates_them_as_the_model_would(vocab, mapping):
    decoded = greedy_decode(mapping, rows(vocab, [LAM, FATHA, LAM]))
    word = decoded.words[0]
    assert word.letters == (LAM, LAM)
    assert word.diacritics == (FATHA,)
    assert word.raw == LAM + FATHA + LAM
    assert decoded.diacritics_emitted == 1


def test_blank_only_is_removed(vocab, mapping):
    decoded = greedy_decode(mapping, rows(vocab, ["<pad>", BEH, "<pad>", "<pad>", MEEM, "<pad>"]))
    assert decoded.letter_units() == (BEH, MEEM)
    assert [s.token for s in decoded.symbols] == [BEH, MEEM]


def test_separator_splits_words_and_empty_words_are_not_created(vocab, mapping):
    decoded = greedy_decode(mapping, rows(vocab, ["|", BEH, "|", "|", MEEM, "|"]))
    assert [w.letters for w in decoded.words] == [(BEH,), (MEEM,)]
    assert decoded.letter_units() == (BEH, SEPARATOR, MEEM)


def test_unknown_and_unmapped_tokens_stay_visible(vocab, mapping):
    decoded = greedy_decode(mapping, rows(vocab, [BEH, "<unk>", MEEM, "|", "-", "|", "<s>"]))
    first, second, third = decoded.words
    assert first.letters == (BEH, MEEM) and first.unreadable == ("<unk>",)
    assert first.has_unreadable and first.raw == BEH + "<unk>" + MEEM
    assert second.letters == () and second.unreadable == ("-",)
    assert third.unreadable == ("<s>",)
    assert decoded.unreadable_words == 3
    # Words without letters add no letter units but are still in ``words``.
    assert decoded.letter_units() == (BEH, MEEM)


def test_tatweel_is_a_harmless_non_letter(vocab, mapping):
    word = greedy_decode(mapping, rows(vocab, [BEH, TATWEEL, MEEM])).words[0]
    assert word.letters == (BEH, MEEM) and word.non_letters == (TATWEEL,)
    assert not word.has_unreadable


def test_decoded_letters_equal_the_frozen_normaliser_on_the_raw_text(vocab, mapping):
    tokens = [ALEF_HAMZA_ABOVE, LAM, FATHA, "<pad>", LAM, SHADDA, ALEF_MAKSURA, "|", BEH, TATWEEL]
    decoded = greedy_decode(mapping, rows(vocab, tokens))
    for word in decoded.words:
        assert word.letters_text == normalize_arabic_text(word.raw)


def test_folding_collision_is_a_known_documented_effect(vocab, mapping):
    """أ then ا with no blank: two letters for the model, one ا when read as S1 CTC."""
    frames = rows(vocab, [ALEF_HAMZA_ABOVE, ALEF])
    assert greedy_decode(mapping, frames).words[0].letters == (ALEF, ALEF)
    post, _ = map_log_probs(mapping, frames, frame_shift_ms=20, start_ms=0)
    assert greedy_ctc_decode(post.log_probs, LETTERS_V1) == (ALEF,)


def test_confidence_reflects_peak(vocab, mapping):
    strong = greedy_decode(mapping, rows(vocab, [BEH], peak=0.95)).words[0].confidence
    weak = greedy_decode(mapping, rows(vocab, [BEH], peak=0.3)).words[0].confidence
    assert strong == pytest.approx(0.95, rel=1e-5) and weak == pytest.approx(0.3, rel=1e-5)


def test_vocab_constant_is_the_published_token_list():
    assert len(JONATASGROSMAN_XLSR53_AR_VOCAB) == 51
    assert BLANK == "<blank>"  # S1's blank name; the model's blank is "<pad>"
