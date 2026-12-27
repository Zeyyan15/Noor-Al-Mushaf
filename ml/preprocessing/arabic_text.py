"""Conservative Arabic text normalization for Quranic recitation matching.

This module produces derived matching strings from Arabic text while leaving
the canonical Tanzil Uthmani display text completely unchanged.

Orthographic design choices (v1):
- Preserve Teh Marbuta (ة) versus Heh (ه) without conflating them.
- Preserve Hamza on Waw (ؤ) and Hamza on Ya (ئ).
- Preserve small Quranic letters (U+06E5 ۥ, U+06E6 ۦ, U+06E7 ۧ, U+06E8 ۨ)
  and any character not explicitly listed in ``QURANIC_ANNOTATION_MARKS_TO_REMOVE``.
- Preserve all non-target Arabic letters, spaces, and punctuation.
- Do not translate text or mutate caller-supplied display strings.
"""

from __future__ import annotations

import re
import unicodedata

_TASHKEEL_PATTERN = re.compile(r"[\u064b-\u065f\u0670]")
_TATWEEL_CHAR = "\u0640"

# Explicit set of non-letter Quranic annotation, pause/waqf, tajwid, and
# structural marks approved for removal. Small Quranic letters (U+06E5 ۥ,
# U+06E6 ۦ, U+06E7 ۧ, U+06E8 ۨ) are intentionally excluded and preserved.
QURANIC_ANNOTATION_MARKS_TO_REMOVE: frozenset[str] = frozenset(
    {
        "\u06d6",  # ARABIC SMALL HIGH LIGATURE SAD WITH LAM WITH ALEF MAKSURA
        "\u06d7",  # ARABIC SMALL HIGH LIGATURE QAF WITH LAM WITH ALEF MAKSURA
        "\u06d8",  # ARABIC SMALL HIGH MEEM INITIAL FORM
        "\u06d9",  # ARABIC SMALL HIGH LAM ALEF
        "\u06da",  # ARABIC SMALL HIGH JEEM
        "\u06db",  # ARABIC SMALL HIGH THREE DOTS
        "\u06dc",  # ARABIC SMALL HIGH SEEN
        "\u06dd",  # ARABIC END OF AYAH
        "\u06de",  # ARABIC START OF RUB EL HIZB
        "\u06df",  # ARABIC SMALL HIGH ROUNDED ZERO
        "\u06e0",  # ARABIC SMALL HIGH UPRIGHT RECTANGULAR ZERO
        "\u06e1",  # ARABIC SMALL HIGH DOTLESS HEAD OF KHAH
        "\u06e2",  # ARABIC SMALL HIGH MEEM ISOLATED FORM
        "\u06e3",  # ARABIC SMALL LOW SEEN
        "\u06e4",  # ARABIC SMALL HIGH MADDA
        "\u06e9",  # ARABIC PLACE OF SAJDAH
        "\u06ea",  # ARABIC EMPTY CENTRE LOW STOP
        "\u06eb",  # ARABIC EMPTY CENTRE HIGH STOP
        "\u06ec",  # ARABIC ROUNDED HIGH STOP WITH FILLED CENTRE
        "\u06ed",  # ARABIC SMALL LOW MEEM
    }
)

_QURANIC_ANNOTATION_TRANSLATION = str.maketrans(
    {char: None for char in QURANIC_ANNOTATION_MARKS_TO_REMOVE}
)

_ALEF_VARIANT_MAP = str.maketrans(
    {
        "\u0623": "\u0627",  # أ -> ا
        "\u0625": "\u0627",  # إ -> ا
        "\u0622": "\u0627",  # آ -> ا
        "\u0671": "\u0627",  # ٱ -> ا
    }
)

_ALEF_MAKSURA_MAP = str.maketrans(
    {
        "\u0649": "\u064a",  # ى -> ي
    }
)


def remove_tashkeel(text: str) -> str:
    """Return a copy of ``text`` with Arabic tashkeel (U+064B-U+065F, U+0670) removed."""
    return _TASHKEEL_PATTERN.sub("", text)


def remove_quranic_annotation_marks(text: str) -> str:
    """Return a copy of ``text`` with only explicit annotation marks removed.

    Removes only the characters listed in ``QURANIC_ANNOTATION_MARKS_TO_REMOVE``
    (U+06D6-U+06E4 and U+06E9-U+06ED). Small Quranic letters (U+06E5, U+06E6,
    U+06E7, U+06E8) and all other characters outside the explicit set are
    preserved verbatim.
    """
    return text.translate(_QURANIC_ANNOTATION_TRANSLATION)


def remove_tatweel(text: str) -> str:
    """Return a copy of ``text`` with Arabic tatweel (U+0640) removed."""
    return text.replace(_TATWEEL_CHAR, "")


def normalize_arabic_text(text: str) -> str:
    """Produce a conservatively normalized matching string from Arabic ``text``.

    Applies these transformations in strict order without mutating ``text``:
    1. Unicode NFC normalization.
    2. Removal of Arabic tashkeel in U+064B-U+065F and U+0670.
    3. Removal of explicit Quranic annotation marks
       (``QURANIC_ANNOTATION_MARKS_TO_REMOVE``: U+06D6-U+06E4, U+06E9-U+06ED),
       while preserving small Quranic letters (U+06E5, U+06E6, U+06E7, U+06E8).
    4. Removal of tatweel (U+0640).
    5. Normalization of Alef variants (أ, إ, آ, ٱ -> ا).
    6. Normalization of Alef Maksura (ى -> ي).
    7. Final Unicode NFC normalization.

    Conservative orthographic rules intentionally preserve ة vs ه, ؤ, ئ,
    small Quranic letters (U+06E5-U+06E8), and any characters outside the
    explicit rules above.
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = remove_tashkeel(normalized)
    normalized = remove_quranic_annotation_marks(normalized)
    normalized = remove_tatweel(normalized)
    normalized = normalized.translate(_ALEF_VARIANT_MAP)
    normalized = normalized.translate(_ALEF_MAKSURA_MAP)
    return unicodedata.normalize("NFC", normalized)
