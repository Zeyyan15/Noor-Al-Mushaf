"""Unit tests for word-level Quran representation and exact reconstruction."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ml.data.quran_parser import parse_quran_file
from ml.data.quran_words import (
    MVP_SURAH_NUMBERS,
    AyahWordSegmentation,
    WordRecord,
    build_quran_word_corpus,
    export_word_records_jsonl,
    extract_ayah_words,
    filter_mvp_segmentations,
    filter_mvp_words,
    reconstruct_ayah_text,
    validate_ayah_segmentation,
)
from ml.preprocessing.arabic_text import normalize_arabic_text

AL_FATIHA_1_1_TEXT = (
    "\u0628\u0650\u0633\u0652\u0645\u0650 "
    "\u0671\u0644\u0644\u0651\u064e\u0647\u0650 "
    "\u0671\u0644\u0631\u0651\u064e\u062d\u0652\u0645\u064e\u0640\u0670\u0646\u0650 "
    "\u0671\u0644\u0631\u0651\u064e\u062d\u0650\u064a\u0645\u0650"
)


def test_word_extraction_simple_ayah() -> None:
    seg = extract_ayah_words(1, 1, AL_FATIHA_1_1_TEXT)

    assert seg.ayah_id == "1:1"
    assert len(seg.words) == 4
    assert seg.unclassified_tokens == ()


def test_stable_one_based_word_ids_and_ordering() -> None:
    seg = extract_ayah_words(1, 1, AL_FATIHA_1_1_TEXT)

    assert [word.word_index for word in seg.words] == [1, 2, 3, 4]
    assert [word.word_id for word in seg.words] == [
        "1:1:1",
        "1:1:2",
        "1:1:3",
        "1:1:4",
    ]


def test_exact_display_text_and_separate_normalized_text() -> None:
    seg = extract_ayah_words(1, 1, AL_FATIHA_1_1_TEXT)
    expected_tokens = AL_FATIHA_1_1_TEXT.split(" ")

    for word, expected_token in zip(seg.words, expected_tokens, strict=True):
        assert word.display_text == expected_token
        assert word.text_norm == normalize_arabic_text(expected_token)
        assert word.display_text != word.text_norm

    assert [word.text_norm for word in seg.words] == [
        "\u0628\u0633\u0645",
        "\u0627\u0644\u0644\u0647",
        "\u0627\u0644\u0631\u062d\u0645\u0646",
        "\u0627\u0644\u0631\u062d\u064a\u0645",
    ]


def test_character_offsets_use_unicode_codepoints() -> None:
    seg = extract_ayah_words(1, 1, AL_FATIHA_1_1_TEXT)

    for word in seg.words:
        assert AL_FATIHA_1_1_TEXT[word.start_offset : word.end_offset] == word.display_text
        # Confirm UTF-8 byte length differs from Unicode character length for Arabic text.
        assert len(word.display_text.encode("utf-8")) > (word.end_offset - word.start_offset)

    assert seg.words[0].start_offset == 0
    assert seg.words[0].end_offset == len(seg.words[0].display_text)
    assert seg.words[-1].end_offset == len(AL_FATIHA_1_1_TEXT)


def test_attached_quranic_marks_preserved_in_display_text() -> None:
    # Actual Tanzil source words carrying:
    # - U+06DF (2:5 أُو۟لَـٰٓئِكَ)
    # - U+06E0 (2:258 أَنَا۠)
    # - U+06E2 (2:10 أَلِيمٌۢ)
    # - U+06E3 (52:37 ٱلْمُصَۣيْطِرُونَ)
    # - U+06E5 (2:17 حَوْلَهُۥ)
    # - U+06E6 (2:22 بِهِۦ)
    # - U+06EC (41:44 ءَا۬عْجَمِىٌّۭ, also carries U+06ED)
    # - U+06ED (2:2 هُدًۭى)
    sample = (
        "\u0623\u064f\u0648\u06df\u0644\u064e\u0640\u0670\u0653\u0626\u0650\u0643\u064e "
        "\u0623\u064e\u0646\u064e\u0627\u06e0 "
        "\u0623\u064e\u0644\u0650\u064a\u0645\u064c\u06e2 "
        "\u0671\u0644\u0652\u0645\u064f\u0635\u06e3\u064e\u064a\u0652\u0637\u0650\u0631\u064f\u0648\u0646\u064e "
        "\u062d\u064e\u0648\u0652\u0644\u064e\u0647\u064f\u06e5 "
        "\u0628\u0650\u0647\u0650\u06e6 "
        "\u0621\u064e\u0627\u06ec\u0639\u0652\u062c\u064e\u0645\u0650\u0649\u0651\u064c\u06ed "
        "\u0647\u064f\u062f\u064b\u06ed\u0649"
    )
    seg = extract_ayah_words(99, 1, sample)

    assert len(seg.words) == 8
    expected_marks = [
        "\u06df",
        "\u06e0",
        "\u06e2",
        "\u06e3",
        "\u06e5",
        "\u06e6",
        "\u06ec",
        "\u06ed",
    ]
    for word, mark in zip(seg.words, expected_marks, strict=True):
        assert mark in word.display_text
        assert word.text_norm == normalize_arabic_text(word.display_text)

    # Marks removed by frozen normalization v1 disappear from text_norm
    # while remaining preserved in canonical display_text.
    for index, removed_mark in [
        (0, "\u06df"),
        (1, "\u06e0"),
        (2, "\u06e2"),
        (3, "\u06e3"),
        (6, "\u06ec"),
        (7, "\u06ed"),
    ]:
        assert removed_mark in seg.words[index].display_text
        assert removed_mark not in seg.words[index].text_norm

    # Preserved small Quranic letters (U+06E5, U+06E6) remain in both display_text and text_norm.
    assert "\u06e5" in seg.words[4].display_text and "\u06e5" in seg.words[4].text_norm
    assert "\u06e6" in seg.words[5].display_text and "\u06e6" in seg.words[5].text_norm

    assert reconstruct_ayah_text(seg) == sample


def test_standalone_pause_symbols_excluded_from_words_but_preserved() -> None:
    # Actual Tanzil 83:14 with standalone pause symbol ۖ (U+06D6) and saktah ۜ (U+06DC)
    ayah_83_14 = (
        "\u0643\u064e\u0644\u0651\u064e\u0627 \u06d6 "
        "\u0628\u064e\u0644\u0652 \u06dc "
        "\u0631\u064e\u0627\u0646\u064e "
        "\u0639\u064e\u0644\u064e\u0649\u0670 "
        "\u0642\u064f\u0644\u064f\u0648\u0628\u0650\u0647\u0650\u0645 "
        "\u0645\u0651\u064e\u0627 "
        "\u0643\u064e\u0627\u0646\u064f\u0648\u0627\u06df "
        "\u064a\u064e\u0643\u0652\u0633\u0650\u0628\u064f\u0648\u0646\u064e"
    )
    seg = extract_ayah_words(83, 14, ayah_83_14)

    assert len(seg.words) == 8
    assert all(w.display_text not in {"\u06d6", "\u06dc"} for w in seg.words)
    annotation_spans = [span for span in seg.non_word_spans if span.kind == "annotation"]
    assert [span.text for span in annotation_spans] == ["\u06d6", "\u06dc"]
    assert reconstruct_ayah_text(seg) == ayah_83_14


def test_empty_and_whitespace_only_input_handling() -> None:
    empty_seg = extract_ayah_words(1, 1, "")
    assert empty_seg.words == ()
    assert empty_seg.non_word_spans == ()
    assert reconstruct_ayah_text(empty_seg) == ""

    ws_seg = extract_ayah_words(1, 1, "   ")
    assert ws_seg.words == ()
    assert len(ws_seg.non_word_spans) == 1
    assert ws_seg.non_word_spans[0].kind == "whitespace"
    assert reconstruct_ayah_text(ws_seg) == "   "


def test_unclassified_non_word_tokens_are_recorded_not_dropped() -> None:
    sample = f"{AL_FATIHA_1_1_TEXT} [1]"
    seg = extract_ayah_words(1, 1, sample)

    assert len(seg.words) == 4
    assert [span.text for span in seg.unclassified_tokens] == ["[1]"]
    assert reconstruct_ayah_text(seg) == sample


def test_validation_rejects_overlapping_spans_and_corrupted_slices() -> None:
    seg = extract_ayah_words(1, 1, AL_FATIHA_1_1_TEXT)

    overlapping_word = replace(seg.words[1], start_offset=seg.words[0].end_offset - 1)
    bad_overlap = AyahWordSegmentation(
        surah_number=seg.surah_number,
        ayah_number=seg.ayah_number,
        ayah_id=seg.ayah_id,
        original_text=seg.original_text,
        words=(seg.words[0], overlapping_word, *seg.words[2:]),
        non_word_spans=seg.non_word_spans,
        unclassified_tokens=seg.unclassified_tokens,
    )
    with pytest.raises(ValueError, match="Overlapping"):
        validate_ayah_segmentation(bad_overlap)

    bad_display = AyahWordSegmentation(
        surah_number=seg.surah_number,
        ayah_number=seg.ayah_number,
        ayah_id=seg.ayah_id,
        original_text=seg.original_text,
        words=(replace(seg.words[0], display_text="WRONG"), *seg.words[1:]),
        non_word_spans=seg.non_word_spans,
        unclassified_tokens=seg.unclassified_tokens,
    )
    with pytest.raises(ValueError, match="display_text mismatch"):
        validate_ayah_segmentation(bad_display)


def test_validation_rejects_inconsistent_unclassified_tokens() -> None:
    seg = extract_ayah_words(1, 1, f"{AL_FATIHA_1_1_TEXT} [1]")
    assert len(seg.unclassified_tokens) == 1

    missing_unclassified = AyahWordSegmentation(
        surah_number=seg.surah_number,
        ayah_number=seg.ayah_number,
        ayah_id=seg.ayah_id,
        original_text=seg.original_text,
        words=seg.words,
        non_word_spans=seg.non_word_spans,
        unclassified_tokens=(),
    )
    with pytest.raises(ValueError, match="Unclassified token mismatch"):
        validate_ayah_segmentation(missing_unclassified)

    clean_seg = extract_ayah_words(1, 1, AL_FATIHA_1_1_TEXT)
    extra_unclassified = AyahWordSegmentation(
        surah_number=clean_seg.surah_number,
        ayah_number=clean_seg.ayah_number,
        ayah_id=clean_seg.ayah_id,
        original_text=clean_seg.original_text,
        words=clean_seg.words,
        non_word_spans=clean_seg.non_word_spans,
        unclassified_tokens=(clean_seg.non_word_spans[0],),
    )
    with pytest.raises(ValueError, match="Unclassified token mismatch"):
        validate_ayah_segmentation(extra_unclassified)


def test_al_fatiha_word_records() -> None:
    ayah_records, _ = parse_quran_file()
    fatiha_ayahs = [record for record in ayah_records if record.surah == 1]
    segs, words = build_quran_word_corpus(fatiha_ayahs)

    assert len(segs) == 7
    assert len(words) == 29
    assert words[0].word_id == "1:1:1"
    assert words[-1].word_id == "1:7:9"
    for seg in segs:
        assert reconstruct_ayah_text(seg) == seg.original_text


def test_mvp_scope_filtering() -> None:
    segs, words = build_quran_word_corpus()
    mvp_segs = filter_mvp_segmentations(segs)
    mvp_words = filter_mvp_words(words)

    assert {seg.surah_number for seg in mvp_segs} == MVP_SURAH_NUMBERS
    assert {word.surah_number for word in mvp_words} == MVP_SURAH_NUMBERS
    assert all(
        word.surah_number == 1 or 78 <= word.surah_number <= 114
        for word in mvp_words
    )
    assert len(mvp_segs) == 571
    assert len(mvp_words) > 0
    assert len(mvp_words) < len(words)


def test_full_source_word_extraction_integrity() -> None:
    ayah_records, _ = parse_quran_file()
    segs, words = build_quran_word_corpus(ayah_records)

    assert len(segs) == 6236
    assert len(words) > 0
    assert words[0].word_id == "1:1:1"
    assert words[-1].word_id == "114:6:3"

    # Unique word IDs and no overlapping spans across all 6,236 Ayahs.
    word_ids = [word.word_id for word in words]
    assert len(word_ids) == len(set(word_ids))

    for seg, ayah in zip(segs, ayah_records, strict=True):
        assert seg.unclassified_tokens == ()
        assert reconstruct_ayah_text(seg) == ayah.text
        for prev_word, curr_word in zip(seg.words, seg.words[1:], strict=False):
            assert prev_word.end_offset <= curr_word.start_offset


def test_export_word_records_jsonl(tmp_path: Path) -> None:
    seg = extract_ayah_words(1, 1, AL_FATIHA_1_1_TEXT)
    out_file = export_word_records_jsonl(seg.words, tmp_path / "words.jsonl")

    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    first_obj = json.loads(lines[0])
    assert first_obj["word_id"] == "1:1:1"
    assert first_obj["display_text"] == seg.words[0].display_text
    assert first_obj["text_norm"] == seg.words[0].text_norm
    assert isinstance(WordRecord(**first_obj), WordRecord)
