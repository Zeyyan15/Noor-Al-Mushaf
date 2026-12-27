"""Arabic letter units for the planned letter-based CTC model (Phase 2, task S1).

Design reference: ``docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`` §3.3, §4.2 item 5
and §4.4 step 1. Two versioned inventories are defined, for the E1 ablation
"letters only" vs "letters + diacritics":

``ar-letters-v1``
    ``<blank>``, the word separator ``|``, and the 36 letters left in the Tanzil
    Uthmani text after the frozen ``normalize_arabic_text`` (``D-011``, ``D-013``):
    32 base letters (hamza forms ؤ ئ ء and ة kept distinct; أ إ آ ٱ folded to ا;
    ى folded to ي by the frozen rules) plus the small Quranic letters U+06E5 ۥ,
    U+06E6 ۦ, U+06E7 ۧ and U+06E8 ۨ, which the normaliser keeps.

``ar-letters-diacritics-v1``
    The same, plus 11 diacritic units: U+064B-U+0652 (tanween, harakat, shadda,
    sukun), U+0653 maddah, U+0654 hamza above and U+0670 superscript alef.

Conversion rules (deterministic, no state):

- **Display text is never changed.** Every function returns new tuples; the
  canonical Tanzil string passed in is only read.
- **One word at a time.** ``word_units`` takes a single word. Whitespace inside it
  is an error, because word boundaries must come from the canonical word list,
  never from the text (design §4.4 step 2). ``text_units`` splits free text on
  whitespace and puts ``|`` between words (for transcripts and tests only).
- **Letters** come only from the frozen ``normalize_arabic_text``, so letter units
  always equal the characters of ``PassageWord.text_norm``.
- **Diacritics** (diacritic inventory only): the NFC text is cut into clusters (a
  base character and the combining marks after it). Each cluster gives its
  letters, from the frozen normaliser, then its diacritic marks in Unicode
  canonical (NFC) order, so the same word always gives the same units however
  its marks were typed (for example kasra before shadda, by combining class).
  A mark that NFC has already composed into a letter (for example U+0622 آ) is
  part of that letter, and the normaliser folds the letter, so it gives no
  separate unit. Removing the diacritic units always gives the letters-only
  sequence (checked over the whole corpus in the tests).
- **Dropped without a unit:** the Quranic annotation, pause and structural
  marks of the frozen ``QURANIC_ANNOTATION_MARKS_TO_REMOVE`` list (U+06D6-U+06E4,
  U+06E9-U+06ED, including U+06E1 and U+06E2) and tatweel (U+0640). In the
  letters-only inventory every tashkeel mark (U+064B-U+065F, U+0670) is dropped
  too, by the frozen normaliser.
- **Unsupported characters raise** ``UnsupportedCharacterError``: Latin
  letters, digits, punctuation (Arabic or ASCII), or any mark outside the lists
  above, such as U+0655-U+065F in the diacritic inventory. Nothing is silently
  skipped, so a change in the source text cannot change the units unnoticed.
- A word that yields no letter at all raises ``EmptyWordError``.

Open question (recorded in ``docs/PHASE2_READINESS_REVIEW.md``): whether U+06E2
(small high meem, iqlab) or other Uthmani signs should become units in a later
inventory version. Changing that needs a new inventory ID, never an edit of v1.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

from ml.preprocessing.arabic_text import (
    QURANIC_ANNOTATION_MARKS_TO_REMOVE,
    normalize_arabic_text,
)

BLANK = "<blank>"
SEPARATOR = "|"

LETTERS: tuple[str, ...] = (
    "\u0621",  # ء hamza
    "\u0624",  # ؤ waw with hamza above
    "\u0626",  # ئ yeh with hamza above
    "\u0627",  # ا alef (أ إ آ ٱ folded here by the frozen normaliser)
    "\u0628",  # ب
    "\u0629",  # ة teh marbuta
    "\u062a",  # ت
    "\u062b",  # ث
    "\u062c",  # ج
    "\u062d",  # ح
    "\u062e",  # خ
    "\u062f",  # د
    "\u0630",  # ذ
    "\u0631",  # ر
    "\u0632",  # ز
    "\u0633",  # س
    "\u0634",  # ش
    "\u0635",  # ص
    "\u0636",  # ض
    "\u0637",  # ط
    "\u0638",  # ظ
    "\u0639",  # ع
    "\u063a",  # غ
    "\u0641",  # ف
    "\u0642",  # ق
    "\u0643",  # ك
    "\u0644",  # ل
    "\u0645",  # م
    "\u0646",  # ن
    "\u0647",  # ه
    "\u0648",  # و
    "\u064a",  # ي (ى folded here by the frozen normaliser)
    "\u06e5",  # ۥ small waw
    "\u06e6",  # ۦ small yeh
    "\u06e7",  # ۧ small high yeh
    "\u06e8",  # ۨ small high noon
)

DIACRITICS: tuple[str, ...] = (
    "\u064b",  # fathatan
    "\u064c",  # dammatan
    "\u064d",  # kasratan
    "\u064e",  # fatha
    "\u064f",  # damma
    "\u0650",  # kasra
    "\u0651",  # shadda
    "\u0652",  # sukun
    "\u0653",  # maddah above
    "\u0654",  # hamza above
    "\u0670",  # superscript alef
)

_TASHKEEL_RANGE = frozenset(chr(c) for c in range(0x064B, 0x0660)) | {"\u0670"}
_TATWEEL = "\u0640"
_DROPPED_MARKS = frozenset(QURANIC_ANNOTATION_MARKS_TO_REMOVE) | {_TATWEEL}


class UnsupportedCharacterError(ValueError):
    """A character has no unit in the inventory and is not on a documented drop list."""

    def __init__(self, char: str, inventory_id: str) -> None:
        name = unicodedata.name(char, "UNNAMED")
        super().__init__(f"U+{ord(char):04X} ({name}) is not supported by {inventory_id}")
        self.char = char


class EmptyWordError(ValueError):
    """A word produced no letter unit."""


@dataclass(frozen=True, slots=True)
class LetterInventory:
    """A versioned CTC unit inventory: ``<blank>``, ``|``, letters, then any diacritics."""

    inventory_id: str
    units: tuple[str, ...]
    include_diacritics: bool
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(set(self.units)) != len(self.units):
            raise ValueError("inventory units must be unique")
        if self.units[:2] != (BLANK, SEPARATOR):
            raise ValueError("inventory must start with <blank> and the separator")
        object.__setattr__(self, "_index", {u: i for i, u in enumerate(self.units)})

    @property
    def blank_index(self) -> int:
        return 0

    @property
    def separator_index(self) -> int:
        return 1

    @property
    def size(self) -> int:
        return len(self.units)

    def index(self, unit: str) -> int:
        try:
            return self._index[unit]
        except KeyError:
            raise UnsupportedCharacterError(unit, self.inventory_id) from None

    def __contains__(self, unit: object) -> bool:
        return unit in self._index

    def is_letter(self, index: int) -> bool:
        return self.units[index] in _LETTER_SET

    def is_diacritic(self, index: int) -> bool:
        return self.units[index] in _DIACRITIC_SET


_LETTER_SET = frozenset(LETTERS)
_DIACRITIC_SET = frozenset(DIACRITICS)

LETTERS_V1 = LetterInventory(
    inventory_id="ar-letters-v1",
    units=(BLANK, SEPARATOR, *LETTERS),
    include_diacritics=False,
)
LETTERS_DIACRITICS_V1 = LetterInventory(
    inventory_id="ar-letters-diacritics-v1",
    units=(BLANK, SEPARATOR, *LETTERS, *DIACRITICS),
    include_diacritics=True,
)
INVENTORIES: dict[str, LetterInventory] = {
    inv.inventory_id: inv for inv in (LETTERS_V1, LETTERS_DIACRITICS_V1)
}


def _check_word(text: object) -> str:
    if not isinstance(text, str) or text == "":
        raise ValueError("a word must be a non-empty string")
    if any(ch.isspace() for ch in text):
        raise ValueError("word_units takes one word; word boundaries come from the word list")
    return text


def _letters(text: str, inventory: LetterInventory) -> list[str]:
    out = []
    for ch in normalize_arabic_text(text):
        if ch not in _LETTER_SET:
            raise UnsupportedCharacterError(ch, inventory.inventory_id)
        out.append(ch)
    return out


def _clusters(text: str) -> list[str]:
    clusters: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        if clusters and unicodedata.combining(ch):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def word_units(text: str, inventory: LetterInventory = LETTERS_V1) -> tuple[str, ...]:
    """The unit labels of one word (no blank, no separator). ``text`` is not modified."""
    word = _check_word(text)
    if not inventory.include_diacritics:
        units = _letters(word, inventory)
    else:
        units = []
        for cluster in _clusters(word):
            units.extend(_letters(cluster, inventory))
            for ch in cluster:
                if ch in _DIACRITIC_SET:
                    units.append(ch)
                elif ch in _TASHKEEL_RANGE:
                    raise UnsupportedCharacterError(ch, inventory.inventory_id)
    if not any(u in _LETTER_SET for u in units):
        raise EmptyWordError(f"{text!r} has no letter unit in {inventory.inventory_id}")
    return tuple(units)


def word_unit_ids(text: str, inventory: LetterInventory = LETTERS_V1) -> tuple[int, ...]:
    """Unit indices of one word in ``inventory``."""
    return tuple(inventory.index(u) for u in word_units(text, inventory))


def text_units(text: str, inventory: LetterInventory = LETTERS_V1) -> tuple[str, ...]:
    """Units of whitespace-separated text, with ``|`` between words (transcripts, tests)."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    out: list[str] = []
    for i, word in enumerate(text.split()):
        if i:
            out.append(SEPARATOR)
        out.extend(word_units(word, inventory))
    return tuple(out)


def units_to_words(units: tuple[str, ...] | list[str]) -> list[str]:
    """Split a unit sequence at separators into word strings (blanks ignored)."""
    words: list[str] = []
    current: list[str] = []
    for unit in units:
        if unit == BLANK:
            continue
        if unit == SEPARATOR:
            if current:
                words.append("".join(current))
            current = []
        else:
            current.append(unit)
    if current:
        words.append("".join(current))
    return words


def letters_only(units: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Drop diacritic units, keeping letters and separators."""
    return tuple(u for u in units if u not in _DIACRITIC_SET)


def is_dropped_mark(char: str) -> bool:
    """True for a documented mark that yields no unit (annotation marks, tatweel)."""
    return char in _DROPPED_MARKS
