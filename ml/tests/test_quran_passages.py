"""Unit and integration tests for Quran passage assembly and position indexing."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ml.data.quran_parser import AyahRecord, parse_quran_file
from ml.data.quran_passages import (
    AssembledPassage,
    PassageWord,
    assemble_mvp_passages,
    assemble_passage,
    export_passages_jsonl,
    get_position_by_word_id,
    get_surah_final_ayahs,
    get_word_by_position,
    get_word_id_by_position,
    validate_passage,
)
from ml.data.quran_words import (
    AyahWordSegmentation,
    WordRecord,
    build_quran_word_corpus,
    extract_ayah_words,
)
from ml.preprocessing.arabic_text import normalize_arabic_text


@pytest.fixture(scope="module")
def corpus_data() -> tuple[
    list[AyahRecord],
    list[AyahWordSegmentation],
    list[WordRecord],
]:
    ayah_records, _ = parse_quran_file()
    segmentations, words = build_quran_word_corpus(ayah_records)
    return ayah_records, segmentations, words


def test_single_ayah_passage(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 1, 1, 1, segmentations=segmentations)

    assert passage.passage_id == "1:1-1:1"
    assert passage.total_ayahs == 1
    assert passage.total_words == 4
    assert [w.word_id for w in passage.words] == ["1:1:1", "1:1:2", "1:1:3", "1:1:4"]
    assert [w.passage_word_index for w in passage.words] == [0, 1, 2, 3]


def test_multi_ayah_passage_within_single_surah(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 2, 1, 5, segmentations=segmentations)

    assert passage.passage_id == "1:2-1:5"
    assert passage.total_ayahs == 4
    assert passage.total_words == 13
    assert passage.words[0].word_id == "1:2:1"
    assert passage.words[-1].word_id == "1:5:4"


def test_passage_spanning_two_surahs(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(113, 1, 114, 6, segmentations=segmentations)

    assert passage.start_surah == 113
    assert passage.start_ayah == 1
    assert passage.end_surah == 114
    assert passage.end_ayah == 6
    assert passage.total_ayahs == 11
    assert passage.words[0].word_id == "113:1:1"
    assert passage.words[-1].word_id == "114:6:3"

    last_113_pos = get_position_by_word_id(passage, "113:5:5")
    first_114_pos = get_position_by_word_id(passage, "114:1:1")
    assert first_114_pos == last_113_pos + 1


def test_passage_from_surah_one_to_later_surah(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 1, 2, 5, segmentations=segmentations)

    assert passage.total_ayahs == 12
    assert passage.words[0].word_id == "1:1:1"
    assert passage.words[28].word_id == "1:7:9"
    assert passage.words[29].word_id == "2:1:1"
    assert passage.words[-1].ayah_id == "2:5"


def test_zero_based_indexing_and_ayah_boundary_continuation(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 1, 1, 7, segmentations=segmentations)

    assert passage.total_ayahs == 7
    assert passage.total_words == 29
    assert [w.passage_word_index for w in passage.words] == list(range(29))

    # Ayah 1:1 ends at position 3 (1:1:4), Ayah 1:2 begins at position 4 (1:2:1)
    assert passage.words[3].word_id == "1:1:4"
    assert passage.words[3].word_index == 4
    assert passage.words[4].word_id == "1:2:1"
    assert passage.words[4].word_index == 1


def test_global_word_id_and_metadata_preservation(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, all_words = corpus_data
    passage = assemble_passage(78, 1, 78, 5, segmentations=segmentations)
    expected_words = [w for w in all_words if w.surah_number == 78 and 1 <= w.ayah_number <= 5]

    assert len(passage.words) == len(expected_words)
    for p_word, orig_word in zip(passage.words, expected_words, strict=True):
        assert p_word.word_id == orig_word.word_id
        assert p_word.surah_number == orig_word.surah_number
        assert p_word.ayah_number == orig_word.ayah_number
        assert p_word.word_index == orig_word.word_index
        assert p_word.start_offset == orig_word.start_offset
        assert p_word.end_offset == orig_word.end_offset


def test_forward_and_reverse_position_lookups(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 1, 1, 7, segmentations=segmentations)

    for expected_pos, expected_word in enumerate(passage.words):
        looked_up_word = get_word_by_position(passage, expected_pos)
        assert looked_up_word == expected_word
        assert get_word_id_by_position(passage, expected_pos) == expected_word.word_id
        assert get_position_by_word_id(passage, expected_word.word_id) == expected_pos


def test_repeated_normalized_words_retain_separate_occurrences(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 1, 1, 7, segmentations=segmentations)

    # "الرحيم" appears in 1:1:4 and 1:3:2; "عليهم" appears in 1:7:4 and 1:7:7
    rahim_norm = normalize_arabic_text(passage.words[3].display_text)
    rahim_occurrences = [w for w in passage.words if w.text_norm == rahim_norm]
    assert len(rahim_occurrences) == 2
    assert [w.word_id for w in rahim_occurrences] == ["1:1:4", "1:3:2"]
    assert [w.passage_word_index for w in rahim_occurrences] == [3, 9]
    assert [w.ayah_number for w in rahim_occurrences] == [1, 3]

    alayhim_norm = normalize_arabic_text(passage.words[23].display_text)
    alayhim_occurrences = [w for w in passage.words if w.text_norm == alayhim_norm]
    assert len(alayhim_occurrences) == 2
    assert [w.word_id for w in alayhim_occurrences] == ["1:7:4", "1:7:7"]
    assert [w.passage_word_index for w in alayhim_occurrences] == [23, 26]


def test_invalid_surah_selection_raises(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data

    with pytest.raises(ValueError, match="positive integer"):
        assemble_passage(0, 1, 1, 1, segmentations=segmentations)

    with pytest.raises(ValueError, match="starting Surah"):
        assemble_passage(115, 1, 115, 1, segmentations=segmentations)

    with pytest.raises(ValueError, match="ending Surah"):
        assemble_passage(1, 1, 115, 1, segmentations=segmentations)


def test_invalid_ayah_selection_raises(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data

    with pytest.raises(ValueError, match="positive integer"):
        assemble_passage(1, 0, 1, 7, segmentations=segmentations)

    with pytest.raises(ValueError, match="starting Ayah"):
        assemble_passage(1, 8, 1, 8, segmentations=segmentations)

    with pytest.raises(ValueError, match="ending Ayah"):
        assemble_passage(1, 1, 1, 8, segmentations=segmentations)

    with pytest.raises(ValueError, match="ending Ayah"):
        assemble_passage(114, 1, 114, 7, segmentations=segmentations)


def test_invalid_passage_range_and_gaps_raise(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data

    with pytest.raises(ValueError, match="Invalid passage range"):
        assemble_passage(1, 5, 1, 2, segmentations=segmentations)

    with pytest.raises(ValueError, match="Invalid passage range"):
        assemble_passage(2, 1, 1, 7, segmentations=segmentations)

    # Gap inside provided segmentations (1:1 followed directly by 1:3) must fail.
    gapped = [segmentations[0], segmentations[2]]
    with pytest.raises(ValueError, match="Missing Ayah"):
        assemble_passage(1, 1, 1, 3, segmentations=gapped)


def test_surah_final_ayahs_derived_from_verified_corpus(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    ayah_records, _, _ = corpus_data
    final_ayahs = get_surah_final_ayahs()

    expected: dict[int, int] = {}
    for record in ayah_records:
        expected[record.surah] = max(expected.get(record.surah, 0), record.ayah)
    assert dict(final_ayahs) == expected
    assert final_ayahs[1] == 7
    assert final_ayahs[114] == 6
    assert get_surah_final_ayahs() is final_ayahs


def test_missing_final_ayah_before_surah_transition_raises(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    by_coord = {(s.surah_number, s.ayah_number): s for s in segmentations}

    # 1:1 followed directly by 2:1 skips 1:2-1:7 and must be rejected.
    incomplete = [by_coord[(1, 1)], by_coord[(2, 1)]]
    with pytest.raises(ValueError, match=r"Incomplete Surah 1 .* ends at 1:7"):
        assemble_passage(1, 1, 2, 1, segmentations=incomplete)

    # Only the final Ayah (1:7) missing before the transition must also fail.
    missing_last = [by_coord[(1, a)] for a in range(1, 7)] + [by_coord[(2, 1)]]
    with pytest.raises(ValueError, match=r"Incomplete Surah 1 .* reaches 1:6"):
        assemble_passage(1, 1, 2, 1, segmentations=missing_last)


def test_complete_surah_transition_is_accepted(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    by_coord = {(s.surah_number, s.ayah_number): s for s in segmentations}

    subset = [by_coord[(1, a)] for a in range(1, 8)] + [by_coord[(2, 1)]]
    passage = assemble_passage(1, 1, 2, 1, segmentations=subset)

    assert passage.total_ayahs == 8
    assert passage.words[28].word_id == "1:7:9"
    assert passage.words[29].word_id == "2:1:1"


def test_passage_beginning_mid_surah_across_transition(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(113, 3, 114, 2, segmentations=segmentations)

    assert passage.start_surah == 113
    assert passage.start_ayah == 3
    assert passage.total_ayahs == 5
    assert passage.words[0].ayah_id == "113:3"
    assert passage.words[-1].ayah_id == "114:2"


def test_passage_ending_mid_surah_across_transition(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(112, 1, 113, 2, segmentations=segmentations)

    assert passage.end_surah == 113
    assert passage.end_ayah == 2
    assert passage.total_ayahs == 6
    assert passage.words[0].ayah_id == "112:1"
    assert passage.words[-1].ayah_id == "113:2"


def test_out_of_range_passage_position_raises(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 1, 1, 1, segmentations=segmentations)

    for bad_pos in (-1, passage.total_words, 999):
        with pytest.raises(IndexError, match="out of range"):
            get_word_by_position(passage, bad_pos)
        with pytest.raises(IndexError, match="out of range"):
            get_word_id_by_position(passage, bad_pos)

    with pytest.raises(TypeError, match="must be an int"):
        get_word_by_position(passage, True)


def test_word_id_not_in_selected_passage_raises(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 1, 1, 7, segmentations=segmentations)

    for outside_id in ("2:1:1", "114:6:3", "999:1:1"):
        with pytest.raises(KeyError, match="does not belong to passage"):
            get_position_by_word_id(passage, outside_id)


def test_empty_or_unavailable_passage_handling() -> None:
    with pytest.raises(ValueError, match="empty Ayah corpus"):
        assemble_passage(1, 1, 1, 1, segmentations=[])

    empty_ayah_seg = extract_ayah_words(1, 1, "   ")
    with pytest.raises(ValueError, match="contains no word records"):
        assemble_passage(1, 1, 1, 1, segmentations=[empty_ayah_seg])


def test_canonical_display_text_unchanged_and_norm_separate(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    ayah_records, segmentations, _ = corpus_data
    ayah_map = {(a.surah, a.ayah): a.text for a in ayah_records}
    passage = assemble_passage(1, 1, 2, 5, segmentations=segmentations)

    for word in passage.words:
        original_ayah_text = ayah_map[(word.surah_number, word.ayah_number)]
        assert word.display_text == original_ayah_text[word.start_offset : word.end_offset]
        assert word.text_norm == normalize_arabic_text(word.display_text)
        assert word.display_text != word.text_norm


def test_validate_passage_detects_corrupted_mappings(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
) -> None:
    _, segmentations, _ = corpus_data
    passage = assemble_passage(1, 1, 1, 1, segmentations=segmentations)

    bad_index_words = (
        passage.words[0],
        replace(passage.words[1], passage_word_index=99),
        *passage.words[2:],
    )
    corrupted = AssembledPassage(
        passage_id=passage.passage_id,
        start_surah=passage.start_surah,
        start_ayah=passage.start_ayah,
        end_surah=passage.end_surah,
        end_ayah=passage.end_ayah,
        total_ayahs=passage.total_ayahs,
        total_words=passage.total_words,
        words=bad_index_words,
        position_to_word_id=passage.position_to_word_id,
        word_id_to_position=passage.word_id_to_position,
    )
    with pytest.raises(ValueError, match="Non-sequential passage_word_index"):
        validate_passage(corrupted)


def test_mvp_passages_and_deterministic_jsonl_export(
    corpus_data: tuple[list[AyahRecord], list[AyahWordSegmentation], list[WordRecord]],
    tmp_path: Path,
) -> None:
    _, segmentations, _ = corpus_data
    mvp_passages = assemble_mvp_passages(segmentations=segmentations)

    assert len(mvp_passages) == 2
    assert mvp_passages[0].passage_id == "1:1-1:7"
    assert mvp_passages[0].total_ayahs == 7
    assert mvp_passages[0].total_words == 29
    assert mvp_passages[1].passage_id == "78:1-114:6"
    assert mvp_passages[1].total_ayahs == 564
    assert mvp_passages[1].total_words == 2456

    out_path = export_passages_jsonl(mvp_passages, tmp_path / "mvp_passages.jsonl")
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 29 + 2456

    first_row = json.loads(lines[0])
    assert first_row["passage_id"] == "1:1-1:7"
    assert first_row["passage_word_index"] == 0
    assert first_row["word_id"] == "1:1:1"
    assert isinstance(
        PassageWord(**{k: v for k, v in first_row.items() if k != "passage_id"}),
        PassageWord,
    )
