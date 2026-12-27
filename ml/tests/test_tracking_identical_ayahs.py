"""A4: identical-Ayah index built from the frozen passage (``D-027``)."""

from __future__ import annotations

import pytest

from ml.data.quran_passages import AssembledPassage
from ml.tests.tracking_script import passage as assemble_passage
from ml.tracking.identical_ayahs import build_identical_ayah_index

DOCUMENTED_PAIRS = {("83:9", "83:20"), ("83:23", "83:35"), ("84:2", "84:5"), ("109:3", "109:5")}
MATCHING_TEXT_PAIRS = {("79:33", "80:32"), ("82:13", "83:22")}


@pytest.fixture(scope="module")
def juz30() -> AssembledPassage:
    return assemble_passage(78, 1, 114, 6)


def pairs(passage: AssembledPassage) -> set[tuple[str, ...]]:
    index = build_identical_ayah_index(passage)
    return {tuple(c.ayah_id for c in g.copies) for g in index.groups}


def test_juz30_groups_are_the_documented_pairs_plus_matching_text_pairs(
    juz30: AssembledPassage,
) -> None:
    assert pairs(juz30) == DOCUMENTED_PAIRS | MATCHING_TEXT_PAIRS


def test_documented_pairs_have_identical_canonical_text(juz30: AssembledPassage) -> None:
    def display(ayah_id: str) -> list[str]:
        return [w.display_text for w in juz30.words if w.ayah_id == ayah_id]

    for first, second in DOCUMENTED_PAIRS:
        assert display(first) == display(second)
    for first, second in MATCHING_TEXT_PAIRS:
        assert display(first) != display(second)  # differ only by a context-dependent mark


def test_al_fatiha_has_no_identical_ayahs() -> None:
    assert pairs(assemble_passage(1, 1, 1, 7)) == set()


def test_a_passage_with_one_copy_has_no_ambiguity() -> None:
    assert pairs(assemble_passage(84, 1, 84, 3)) == set()
    assert pairs(assemble_passage(84, 1, 84, 5)) == {("84:2", "84:5")}


def test_copy_lookup_and_positions(juz30: AssembledPassage) -> None:
    index = build_identical_ayah_index(juz30)
    for group in index.groups:
        for copy in group.copies:
            words = [w for w in juz30.words if w.ayah_id == copy.ayah_id]
            assert list(copy.positions) == [w.passage_word_index for w in words]
            assert all(index.copy_at(p) is not None for p in copy.positions)
    assert index.copy_at(0) is None


@pytest.mark.parametrize(
    ("copy", "following", "preceding"),
    [
        ("109:3", 1, 1),  # 109:4 vs 109:6 differ at once; 109:2 vs 109:4 end differently
        ("109:5", 1, 1),
        ("84:2", 1, 1),
        ("84:5", 1, 1),
        ("79:33", 3, 1),  # 79:34 and 80:33 share their first two words
        ("83:9", 1, 1),  # 83:8 and 83:19 share three words, but their last words differ
    ],
)
def test_distinguishing_offsets(
    juz30: AssembledPassage, copy: str, following: int, preceding: int
) -> None:
    index = build_identical_ayah_index(juz30)
    for g, group in enumerate(index.groups):
        for c, item in enumerate(group.copies):
            if item.ayah_id == copy:
                assert index.following_offset(g, c) == following
                assert index.preceding_offset(g, c) == preceding
                return
    pytest.fail(f"{copy} not found")


def test_no_following_evidence_when_the_passage_ends_at_the_copy() -> None:
    """Design §1.4 U6: words outside the passage are not used."""
    passage = assemble_passage(84, 1, 84, 5)
    index = build_identical_ayah_index(passage)
    (group,) = index.groups
    assert [c.ayah_id for c in group.copies] == ["84:2", "84:5"]
    assert index.following_offset(0, 1) is None
    assert index.following_offset(0, 0) == 1
