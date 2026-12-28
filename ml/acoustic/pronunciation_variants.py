"""Pronunciation variants of a word's letter units (Issue 2, proposals P1 and P2, ``D-062``).

The S1 targets (``letter_units.word_units``) follow how a word is **written** in the Tanzil
Uthmani text. A letter-based CTC model outputs what it **hears**, and in recitation several
written forms are not said as written (``docs/ISSUE2_ROOT_CAUSES.md``, RC1 and RC2). This
module lists, for one word, the spelling plus a few pronounced letter sequences, so the
posterior aligner can accept whichever one the audio supports. It never changes display text,
word IDs, the frozen normaliser or the S1 inventory: every variant uses only ``ar-letters-v1``
letters, and the first variant is always the unchanged spelling.

Rules (each is optional: the spelling form is always kept beside it):

- ``WASLA``: an alef wasla (U+0671) is silent in connected speech, so it may be dropped.
- ``SHAMSI``: the unvowelled lam of the article before a letter with shadda (a sun letter) is
  assimilated, so it may be dropped (ٱلرَّحْمَٰنِ is said "ar-raḥmān").
- ``DAGGER``: a superscript alef (U+0670) is a long ā that the normaliser drops; an ا is added
  after its letter. On ى it replaces the letter (سَجَىٰ is said "sajā"); on و both "wā" and a
  silent و with ā are allowed (أَزْوَٰجًا, ٱلصَّلَوٰةَ).
- ``MAKSURA``: a final ى after a fatha is said ā, so ا may replace the ي it folds to.
- ``SILENT``: a letter carrying U+06DF (always silent, قَالُوا۟) or U+06E0 (silent when
  connected, أَنَا۠) may be dropped.
- ``TANWEEN``: tanween is said as a final ن when connected (م when marked for iqlab with
  U+06ED or U+06E2); the alef written after fathatan is then silent and may be dropped.
- ``IQLAB``: a nūn marked with a small meem (U+06E2) is said م.
- ``SMALL``: the small waw/yeh of a pronoun (ۥ ۦ ۧ) is said only when connected, so it may be
  dropped. Their evidence otherwise comes from و / ي through the ``SHARE`` vocabulary mapping
  (``SMALL_LETTER_SOURCES``, P1), because the model has no token for them.

A word gives at most ``MAX_VARIANTS`` sequences: the spelling, the form with every rule
applied, then forms with fewer rules applied (one change, two changes, ...), without
duplicates. If the per-cluster reading ever disagrees with ``word_units`` the word keeps its
spelling only, so a rule can never change the spelling itself.

These rules are a letters-only approximation of recitation; they are not a Tajweed checker and
say nothing about whether a reciter applied a rule correctly.
"""

from __future__ import annotations

import itertools
import unicodedata
from collections.abc import Sequence

from ml.acoustic.letter_units import LETTERS_V1, LetterInventory, word_units
from ml.preprocessing.arabic_text import normalize_arabic_text

VARIANTS_ID = "pv1"
MAX_VARIANTS = 8

ALEF = "\u0627"
NOON = "\u0646"
MEEM = "\u0645"
WAW = "\u0648"
YEH = "\u064a"
LAM = "\u0644"

_WASLA = "\u0671"
_MAKSURA = "\u0649"
_DAGGER = "\u0670"
_FATHA = "\u064e"
_SHADDA = "\u0651"
_TANWEEN = frozenset("\u064b\u064c\u064d")
_FATHATAN = "\u064b"
_SILENT_MARKS = frozenset("\u06df\u06e0")
_IQLAB_MARKS = frozenset("\u06e2\u06ed")
_SMALL_LETTERS = frozenset("\u06e5\u06e6\u06e7")

# P1: S1 letters the C1 model has no token for, and the letters whose evidence they share.
SMALL_LETTER_SOURCES: dict[str, tuple[str, ...]] = {
    "\u06e5": (WAW,),  # ۥ small waw   -> و
    "\u06e6": (YEH,),  # ۦ small yeh   -> ي
    "\u06e7": (YEH,),  # ۧ small high yeh -> ي
    "\u06e8": (NOON,),  # ۨ small high noon -> ن
}


def _clusters(text: str) -> list[str]:
    clusters: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        if clusters and unicodedata.combining(ch):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def _letters(cluster: str) -> tuple[str, ...]:
    return tuple(normalize_arabic_text(cluster))


def _options(clusters: list[str]) -> list[list[tuple[str, ...]]]:
    """Per cluster: the spelling letters first, then the pronounced alternatives."""
    options: list[list[tuple[str, ...]]] = []
    last = len(clusters) - 1
    for i, cluster in enumerate(clusters):
        base, marks = cluster[0], set(cluster[1:])
        spelling = _letters(cluster)
        alts: list[tuple[str, ...]] = []
        previous = clusters[i - 1] if i > 0 else ""
        following = clusters[i + 1] if i < last else ""
        if base == _WASLA:
            alts.append(())
        elif base == LAM and not marks and previous[:1] == _WASLA and _SHADDA in following:
            alts.append(())
        if _DAGGER in marks:
            if base == _MAKSURA:
                alts.append((ALEF,))
            elif base == WAW:
                alts.extend([(*spelling, ALEF), (ALEF,)])
            else:
                alts.append((*spelling, ALEF))
        elif base == _MAKSURA and i == last and _FATHA in previous:
            alts.append((ALEF,))
        if marks & _SILENT_MARKS:
            alts.append(())
        if marks & _TANWEEN:
            alts.append((*spelling, MEEM if marks & _IQLAB_MARKS else NOON))
        elif base == NOON and "\u06e2" in marks:
            alts.append((MEEM,))
        if (
            base in (ALEF, _MAKSURA)
            and i == last
            and not (marks - _IQLAB_MARKS)
            and _FATHATAN in previous
        ):
            alts.append(())
        if base in _SMALL_LETTERS:
            alts.append(())
        unique = [spelling]
        for alt in alts:
            if alt not in unique:
                unique.append(alt)
        options.append(unique)
    return options


def word_variant_units(
    text: str,
    inventory: LetterInventory = LETTERS_V1,
    *,
    max_variants: int = MAX_VARIANTS,
) -> tuple[tuple[str, ...], ...]:
    """Spelling first, then pronounced letter sequences of one word (``text`` is not changed)."""
    if inventory.include_diacritics:
        raise ValueError("pronunciation variants are defined for the letters-only inventory")
    if max_variants < 1:
        raise ValueError("max_variants must be >= 1")
    spelling = word_units(text, inventory)
    clusters = _clusters(text)
    options = _options(clusters)
    if tuple(u for opt in options for u in opt[0]) != spelling:
        return (spelling,)  # the per-cluster reading disagrees: never alter the spelling
    choices = [range(len(opt)) for opt in options]
    full = tuple(1 if len(opt) > 1 else 0 for opt in options)
    combos = sorted(
        itertools.product(*choices),
        key=lambda combo: (combo != full, sum(c > 0 for c in combo), combo),
    )
    combos.remove(tuple(0 for _ in options))
    out: list[tuple[str, ...]] = [spelling]
    for combo in combos:
        if len(out) >= max_variants:
            break
        units = tuple(u for opt, c in zip(options, combo, strict=True) for u in opt[c])
        if units and units not in out:
            out.append(units)
    return tuple(out)


def word_variant_ids(
    text: str,
    inventory: LetterInventory = LETTERS_V1,
    *,
    max_variants: int = MAX_VARIANTS,
) -> tuple[tuple[int, ...], ...]:
    """Unit indices of ``word_variant_units`` (the aligner's ``word_variants`` callable)."""
    return tuple(
        tuple(inventory.index(u) for u in units)
        for units in word_variant_units(text, inventory, max_variants=max_variants)
    )


def variant_counts(texts: Sequence[str]) -> dict[int, int]:
    """How many words have 1, 2, ... variants (for reports)."""
    counts: dict[int, int] = {}
    for text in texts:
        n = len(word_variant_units(text))
        counts[n] = counts.get(n, 0) + 1
    return dict(sorted(counts.items()))
