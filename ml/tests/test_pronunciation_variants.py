"""Issue 2 P1/P2 (D-062): pronunciation variants of letter units and the small-letter mapping.

Arabic words are built from code points so the source stays readable in any editor.
"""

from __future__ import annotations

import unicodedata

import numpy as np
import pytest

from ml.acoustic.ctc_vocab import (
    AbsentUnitPolicy,
    build_vocabulary_mapping,
    jonatasgrosman_vocabulary,
    map_log_probs,
)
from ml.acoustic.letter_units import LETTERS_DIACRITICS_V1, LETTERS_V1, word_units
from ml.acoustic.posterior_aligner import (
    POSTERIOR_ALIGNER_COMPONENT,
    POSTERIOR_ALIGNER_VARIANTS_COMPONENT,
    PosteriorAligner,
)
from ml.acoustic.pronunciation_variants import (
    MAX_VARIANTS,
    SMALL_LETTER_SOURCES,
    word_variant_ids,
    word_variant_units,
)
from ml.tests.posterior_script import FrameBuilder, PosteriorRun
from ml.tests.tracking_script import passage
from ml.tracking.contracts import ContractViolation

ALEF, NOON, MEEM, WAW, YEH = "\u0627", "\u0646", "\u0645", "\u0648", "\u064a"


def u(*codes: int) -> str:
    return "".join(chr(c) for c in codes)


# Canonical Tanzil words, as code points (checked against the passage below).
RAHMAN = u(
    0x671, 0x644, 0x631, 0x64E, 0x651, 0x62D, 0x652, 0x645, 0x64E, 0x640, 0x670, 0x646, 0x650
)
SAJA = u(0x633, 0x64E, 0x62C, 0x64E, 0x649, 0x670)
KANU = u(0x643, 0x64E, 0x627, 0x646, 0x64F, 0x648, 0x627, 0x6DF)
SIRAJA = u(0x633, 0x650, 0x631, 0x64E, 0x627, 0x62C, 0x64B, 0x6ED, 0x627)
RABBUHU = u(0x631, 0x64E, 0x628, 0x64F, 0x651, 0x647, 0x64F, 0x6E5)
FI = u(0x641, 0x650, 0x649)
HUM = u(0x647, 0x64F, 0x645, 0x652)


def joined(text: str) -> list[str]:
    return ["".join(v) for v in word_variant_units(text)]


def test_spelling_is_always_first_and_unchanged() -> None:
    for text in (RAHMAN, SAJA, KANU, SIRAJA, RABBUHU, FI, HUM):
        assert word_variant_units(text)[0] == word_units(text)


@pytest.mark.parametrize(
    ("text", "pronounced"),
    [
        (RAHMAN, u(0x631, 0x62D, 0x645, 0x627, 0x646)),  # wasla + sun lam dropped, dagger alef
        (SAJA, u(0x633, 0x62C, 0x627)),  # alef maksura with dagger alef said as alef
        (KANU, u(0x643, 0x627, 0x646, 0x648)),  # alef with rounded zero is silent
        (SIRAJA, u(0x633, 0x631, 0x627, 0x62C, 0x645)),  # tanween with iqlab said as meem
        (RABBUHU, u(0x631, 0x628, 0x647)),  # small waw dropped at a stop
    ],
)
def test_pronounced_forms_are_offered(text, pronounced) -> None:
    assert pronounced in joined(text)


def test_maksura_after_kasra_is_not_turned_into_alef() -> None:
    assert joined(FI) == ["".join(word_units(FI))]


def test_a_word_without_rules_has_only_its_spelling() -> None:
    assert word_variant_units(HUM) == (word_units(HUM),)


def test_variants_use_only_inventory_letters_and_are_unique() -> None:
    p = passage(78, 1, 114, 6)
    letters = set(LETTERS_V1.units[2:])
    for w in p.words:
        variants = word_variant_units(w.display_text)
        assert variants[0] == word_units(w.display_text)
        assert len(variants) == len(set(variants)) <= MAX_VARIANTS
        assert all(v and set(v) <= letters for v in variants)


def test_display_text_is_not_modified() -> None:
    text = str(RAHMAN)
    word_variant_units(text)
    assert text == RAHMAN


def test_max_variants_is_respected_and_validated() -> None:
    assert len(word_variant_units(RAHMAN, max_variants=2)) == 2
    assert len(word_variant_units(RAHMAN, max_variants=1)) == 1
    with pytest.raises(ValueError):
        word_variant_units(RAHMAN, max_variants=0)
    with pytest.raises(ValueError):
        word_variant_units(RAHMAN, LETTERS_DIACRITICS_V1)


def test_ids_match_units() -> None:
    ids = word_variant_ids(RAHMAN)
    assert ids == tuple(tuple(LETTERS_V1.index(x) for x in v) for v in word_variant_units(RAHMAN))


# -- P1: small letters share the evidence of their full letters -------------------------------


def test_share_mapping_gives_small_letters_their_source_evidence() -> None:
    vocab = jonatasgrosman_vocabulary()
    floor = build_vocabulary_mapping(vocab)
    share = build_vocabulary_mapping(
        vocab, absent_policy=AbsentUnitPolicy.SHARE, shared_sources=SMALL_LETTER_SOURCES
    )
    assert set(floor.absent_units) == set(SMALL_LETTER_SOURCES)
    assert floor.mapping_id != share.mapping_id
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(6, vocab.size))
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    posts, _ = map_log_probs(share, log_probs, frame_shift_ms=20, start_ms=0)
    floor_posts, _ = map_log_probs(floor, log_probs, frame_shift_ms=20, start_ms=0)
    inv = LETTERS_V1
    for small, (source,) in SMALL_LETTER_SOURCES.items():
        np.testing.assert_allclose(
            posts.log_probs[:, inv.index(small)], posts.log_probs[:, inv.index(source)]
        )
        assert np.all(floor_posts.log_probs[:, inv.index(small)] < -20)
    # Everything else, the blank included, is unchanged.
    others = [i for i, x in enumerate(inv.units) if x not in SMALL_LETTER_SOURCES]
    np.testing.assert_array_equal(posts.log_probs[:, others], floor_posts.log_probs[:, others])


# -- P2 in the aligner ----------------------------------------------------------------------


def test_aligner_without_variants_keeps_its_identity_and_graph() -> None:
    fatiha = passage(1, 1, 1, 7)
    plain = PosteriorAligner()
    assert plain.component == POSTERIOR_ALIGNER_COMPONENT
    with_variants = PosteriorAligner(word_variants=word_variant_ids)
    assert with_variants.component == POSTERIOR_ALIGNER_VARIANTS_COMPONENT
    a, b = plain.start(fatiha), with_variants.start(fatiha)
    assert b._num_states > a._num_states
    assert a._entry_b0.shape == (1, fatiha.total_words)


def test_first_variant_must_be_the_spelling() -> None:
    fatiha = passage(1, 1, 1, 7)
    with pytest.raises(ContractViolation):
        PosteriorAligner(word_variants=lambda text: ((LETTERS_V1.index(ALEF),),)).start(fatiha)
    with pytest.raises(ContractViolation):
        PosteriorAligner(
            word_variants=lambda text: (*word_variant_ids(text), (LETTERS_V1.blank_index,))
        ).start(fatiha)


def _run_pronounced(word_variants) -> PosteriorRun:
    """Fatiha 1:1-1:2 'heard' with 1:1:3 said as pronounced (no wasla, sun lam, long a)."""
    fatiha = passage(1, 1, 1, 7)
    builder = FrameBuilder(frames_per_unit=2)
    run = PosteriorRun(fatiha, builder=builder)
    run.aligner = PosteriorAligner(None, LETTERS_V1, word_variants).start(fatiha)
    words = [w.display_text for w in fatiha.words]
    assert unicodedata.normalize("NFC", words[2]) == unicodedata.normalize("NFC", RAHMAN)
    rows = [r for text in words[:2] for r in builder.word(text)]
    rows += builder.units([LETTERS_V1.index(x) for x in u(0x631, 0x62D, 0x645, 0x627, 0x646)])
    rows += builder.blank(1)
    rows += builder.blank(1)
    rows += [r for text in words[3:8] for r in builder.word(text)]
    rows += builder.blank(40)
    run.send_rows(rows)
    return run


def test_a_pronounced_word_is_matched_with_variants() -> None:
    run = _run_pronounced(word_variant_ids)
    best = run.hypotheses[-1].candidates[0]
    assert 2 in best.covered_positions and best.end_position >= 6


def test_without_variants_the_pronounced_word_matches_worse() -> None:
    plain = _run_pronounced(None).hypotheses[-1].candidates[0]
    pv = _run_pronounced(word_variant_ids).hypotheses[-1].candidates[0]
    assert pv.score > plain.score
