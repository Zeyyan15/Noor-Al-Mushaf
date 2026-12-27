"""Unit tests for conservative Arabic text normalization."""

from __future__ import annotations

import unicodedata

from ml.preprocessing.arabic_text import (
    QURANIC_ANNOTATION_MARKS_TO_REMOVE,
    normalize_arabic_text,
    remove_quranic_annotation_marks,
    remove_tashkeel,
    remove_tatweel,
)

EXPECTED_ANNOTATION_MARKS_TO_REMOVE: frozenset[str] = frozenset(
    {
        "\u06d6",
        "\u06d7",
        "\u06d8",
        "\u06d9",
        "\u06da",
        "\u06db",
        "\u06dc",
        "\u06dd",
        "\u06de",
        "\u06df",
        "\u06e0",
        "\u06e1",
        "\u06e2",
        "\u06e3",
        "\u06e4",
        "\u06e9",
        "\u06ea",
        "\u06eb",
        "\u06ec",
        "\u06ed",
    }
)


def test_nfc_normalization_applied() -> None:
    # Decomposed Alef + Hamza Above (\u0627\u0654) composes to أ (\u0623) in NFC
    # before Alef normalization turns it into ا (\u0627).
    # Decomposed Waw + Hamza Above (\u0648\u0654) and Yeh + Hamza Above (\u064a\u0654)
    # compose to precomposed ؤ (\u0624) and ئ (\u0626) and are preserved.
    decomposed = "\u0627\u0654\u0648\u0654\u064a\u0654 e\u0301"
    result = normalize_arabic_text(decomposed)

    assert result == "\u0627\u0624\u0626 \u00e9"
    assert unicodedata.is_normalized("NFC", result)


def test_remove_tashkeel_range_and_dagger_alef() -> None:
    tashkeel_chars = "".join(chr(cp) for cp in range(0x064B, 0x0660)) + "\u0670"
    sample = f"\u0643{tashkeel_chars}\u062a\u0627\u0628"

    assert remove_tashkeel(sample) == "\u0643\u062a\u0627\u0628"
    assert (
        normalize_arabic_text(
            "\u0628\u0650\u0633\u0652\u0645\u0650 "
            "\u0671\u0644\u0644\u0651\u064e\u0647\u0650 "
            "\u0671\u0644\u0631\u0651\u064e\u062d\u0652\u0645\u064e\u0640\u0670\u0646\u0650 "
            "\u0671\u0644\u0631\u0651\u064e\u062d\u0650\u064a\u0645\u0650"
        )
        == "\u0628\u0633\u0645 \u0627\u0644\u0644\u0647 \u0627\u0644\u0631\u062d\u0645\u0646 \u0627\u0644\u0631\u062d\u064a\u0645"
    )


def test_remove_quranic_annotation_marks_explicit_set() -> None:
    assert QURANIC_ANNOTATION_MARKS_TO_REMOVE == EXPECTED_ANNOTATION_MARKS_TO_REMOVE

    marks = "".join(sorted(EXPECTED_ANNOTATION_MARKS_TO_REMOVE))
    sample = f"\u0641\u064a\u0647{marks}\u0647\u062f\u0649"

    assert remove_quranic_annotation_marks(sample) == "\u0641\u064a\u0647\u0647\u062f\u0649"
    assert (
        normalize_arabic_text(
            "\u0631\u064e\u064a\u0652\u0628\u064e \u06db \u0641\u0650\u064a\u0647\u0650 \u06d6 \u0647\u064f\u062f\u064b\u06ed\u0649"
        )
        == "\u0631\u064a\u0628  \u0641\u064a\u0647  \u0647\u062f\u064a"
    )


def test_preserves_small_quranic_letters_during_normalization() -> None:
    small_letters = "\u06e5\u06e6\u06e7\u06e8"
    assert normalize_arabic_text(small_letters) == small_letters
    assert (
        normalize_arabic_text(
            "\u062f\u064e\u0627\u0648\u064f\u06e5\u062f\u064e "
            "\u0628\u0650\u0647\u0650\u06e6 "
            "\u0625\u0650\u0628\u0652\u0631\u064e\u0670\u0647\u0650\u0640\u06e7\u0645\u064e "
            "\u0646\u064f\u0640\u06e8\u062c\u0650\u0649"
        )
        == "\u062f\u0627\u0648\u06e5\u062f \u0628\u0647\u06e6 \u0627\u0628\u0631\u0647\u06e7\u0645 \u0646\u06e8\u062c\u064a"
    )


def test_annotation_removal_preserves_characters_outside_explicit_set() -> None:
    preserved = (
        "\u06d5"  # ARABIC LETTER AE (just below U+06D6)
        "\u06e5\u06e6\u06e7\u06e8"  # Small Quranic letters
        "\u06ee"  # ARABIC LETTER DAL WITH INVERTED V (just above U+06ED)
        "\u064e\u0640\u0629\u0647\u0624\u0626"
        " ABC123!"
    )
    mixed = f"\u06d6{preserved}\u06ed"

    assert set(QURANIC_ANNOTATION_MARKS_TO_REMOVE).isdisjoint(set(preserved))
    assert remove_quranic_annotation_marks(mixed) == preserved
    assert remove_quranic_annotation_marks(preserved) == preserved


def test_remove_tatweel() -> None:
    sample = "\u0627\u0644\u0631\u062d\u0645\u0640\u0640\u0646"
    assert remove_tatweel(sample) == "\u0627\u0644\u0631\u062d\u0645\u0646"
    assert normalize_arabic_text(sample) == "\u0627\u0644\u0631\u062d\u0645\u0646"


def test_alef_variant_normalization() -> None:
    assert normalize_arabic_text("\u0623\u0625\u0622\u0671\u0627") == "\u0627\u0627\u0627\u0627\u0627"
    assert normalize_arabic_text("\u0623\u0646\u0639\u0645\u062a \u0625\u064a\u0627\u0643 \u0622\u0645\u0646 \u0671\u0644\u0644\u0647") == "\u0627\u0646\u0639\u0645\u062a \u0627\u064a\u0627\u0643 \u0627\u0645\u0646 \u0627\u0644\u0644\u0647"


def test_alef_maksura_normalization() -> None:
    assert normalize_arabic_text("\u0639\u0644\u0649 \u0647\u062f\u0649 \u0645\u0648\u0633\u0649") == "\u0639\u0644\u064a \u0647\u062f\u064a \u0645\u0648\u0633\u064a"


def test_preserves_teh_marbuta_and_heh_distinction() -> None:
    assert normalize_arabic_text("\u0635\u0644\u0627\u0629 \u0627\u0644\u0644\u0647 \u0631\u062d\u0645\u0629 \u0647\u0648") == "\u0635\u0644\u0627\u0629 \u0627\u0644\u0644\u0647 \u0631\u062d\u0645\u0629 \u0647\u0648"
    assert normalize_arabic_text("\u0629") == "\u0629"
    assert normalize_arabic_text("\u0647") == "\u0647"


def test_preserves_hamza_on_waw_and_ya() -> None:
    assert normalize_arabic_text("\u064a\u0624\u0645\u0646\u0648\u0646 \u0623\u0648\u0644\u0626\u0643 \u0634\u064a\u0626") == "\u064a\u0624\u0645\u0646\u0648\u0646 \u0627\u0648\u0644\u0626\u0643 \u0634\u064a\u0626"
    assert normalize_arabic_text("\u0624\u0626") == "\u0624\u0626"


def test_empty_string_handling() -> None:
    assert normalize_arabic_text("") == ""
    assert remove_tashkeel("") == ""
    assert remove_quranic_annotation_marks("") == ""
    assert remove_tatweel("") == ""


def test_non_arabic_input_handling() -> None:
    sample = "Surah 1:1 - Al-Fatiha! (v1.1) Cafe\u0301"
    assert normalize_arabic_text(sample) == "Surah 1:1 - Al-Fatiha! (v1.1) Caf\u00e9"


def test_input_immutability() -> None:
    original = "\u0628\u0650\u0633\u0652\u0645\u0650 \u0671\u0644\u0644\u0651\u064e\u0647\u0650 \u0671\u0644\u0631\u0651\u064e\u062d\u0652\u0645\u064e\u0640\u0670\u0646\u0650"
    snapshot = "".join(original)

    normalized = normalize_arabic_text(original)

    assert original == snapshot
    assert normalized != original


def test_idempotence() -> None:
    samples = [
        "",
        "\u0628\u0650\u0633\u0652\u0645\u0650 \u0671\u0644\u0644\u0651\u064e\u0647\u0650 \u0671\u0644\u0631\u0651\u064e\u062d\u0652\u0645\u064e\u0640\u0670\u0646\u0650 \u0671\u0644\u0631\u0651\u064e\u062d\u0650\u064a\u0645\u0650",
        "\u0623\u064f\u0648\u06df\u0644\u064e\u0640\u0670\u0653\u0626\u0650\u0643\u064e \u0639\u064e\u0644\u064e\u0649\u0670 \u0647\u064f\u062f\u064b\u06ed\u0649 \u0645\u0651\u0650\u0646 \u0631\u0651\u064e\u0628\u0651\u0650\u0647\u0650\u0645\u0652 \u06d6",
        "\u064a\u0624\u0645\u0646\u0648\u0646 \u0628\u0627\u0644\u0635\u0644\u0627\u0629 \u0648\u0627\u0644\u0647\u062f\u0649",
    ]
    for sample in samples:
        once = normalize_arabic_text(sample)
        twice = normalize_arabic_text(once)
        assert twice == once
