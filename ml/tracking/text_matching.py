"""Recognised-token handling and word similarity for the text-token aligner.

Implementation Phase 1, milestone A4 (``docs/PHASE1_APPLICATION_PLAN.md`` §3.4).

This module turns a provider's raw token stream into recognised words that can
be matched against a passage. It is model-independent: it reads only the
``Token`` and ``RecognitionResult`` contracts.

Matching text only:
- Token text is normalised with the frozen ``normalize_arabic_text`` (``D-011``,
  ``D-013``), the same function that produced every passage word's
  ``text_norm``. Canonical display text is never read or changed here.
- Spaces inside one recognised word are removed after normalisation.

Word boundaries by unit type:
- ``WORD``: every whitespace-separated piece of a token is one complete word.
- ``CHAR``: characters accumulate until a separator token (``|`` or whitespace)
  or a pause. The last word of the stream is incomplete until one arrives, so
  a half-heard word is never matched (design §4.4 step 4).
- ``SUBWORD``: a token starting with ``▁`` (U+2581) or whitespace starts a new
  word; the last word is incomplete until the next word starts or a pause.
- ``PHONEME`` streams cannot be matched against letters and are rejected.

Pauses: a recognised word has ``pause_before`` when a ``NO_SPEECH`` result, a
deliberate user pause (``AlignmentAnchor.pause_boundary``) or a timing gap of at
least ``pause_gap_ms`` separates it from the previous word. Pauses matter for
``D-027``: same-breath evidence never crosses one.
"""

from __future__ import annotations

from dataclasses import dataclass

from ml.preprocessing.arabic_text import normalize_arabic_text
from ml.tracking.contracts import ContractViolation, Token
from ml.tracking.vocabulary import UnitType

CHAR_WORD_SEPARATORS: frozenset[str] = frozenset({"|"})
SUBWORD_WORD_START = "▁"
MATCHABLE_UNIT_TYPES: frozenset[UnitType] = frozenset(
    {UnitType.WORD, UnitType.CHAR, UnitType.SUBWORD}
)


def normalize_for_matching(text: str) -> str:
    """Return the matching form of recognised text (frozen normalisation, no spaces)."""
    return "".join(normalize_arabic_text(text).split())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings (insert, delete, substitute: cost 1)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def similarity(a: str, b: str) -> float:
    """Letter-level similarity in [0, 1]: ``1 - distance / longer length``."""
    if not a or not b:
        return 0.0
    return 1.0 - edit_distance(a, b) / max(len(a), len(b))


@dataclass(frozen=True, slots=True)
class RecognisedWord:
    """One recognised word in matching form. Never shown to users."""

    norm: str
    complete: bool
    pause_before: bool
    confidence: float | None = None
    start_ms: int | None = None
    end_ms: int | None = None


@dataclass(slots=True)
class _WordBuilder:
    parts: list[str]
    confidences: list[float]
    start_ms: int | None
    end_ms: int | None
    pause_before: bool

    @classmethod
    def new(cls, pause_before: bool) -> _WordBuilder:
        return cls([], [], None, None, pause_before)

    def add(self, text: str, token: Token) -> None:
        self.parts.append(text)
        if token.confidence is not None:
            self.confidences.append(float(token.confidence))
        if token.start_ms is not None:
            if self.start_ms is None:
                self.start_ms = token.start_ms
            self.end_ms = token.end_ms

    def build(self, complete: bool) -> RecognisedWord:
        return RecognisedWord(
            norm=normalize_for_matching("".join(self.parts)),
            complete=complete,
            pause_before=self.pause_before,
            confidence=min(self.confidences) if self.confidences else None,
            start_ms=self.start_ms,
            end_ms=self.end_ms,
        )


class TokenStream:
    """Per-session buffer of provider tokens, with revisions and pause markers.

    Holds token text in memory only, for the life of one alignment session.
    """

    def __init__(self, unit_type: UnitType, pause_gap_ms: int) -> None:
        if unit_type not in MATCHABLE_UNIT_TYPES:
            raise ContractViolation(f"unit type {unit_type} cannot be matched against letters")
        self.unit_type = unit_type
        self.pause_gap_ms = pause_gap_ms
        self._tokens: list[Token] = []
        # A marker i means: a pause occurred before self._tokens[i] (i == len: after the last).
        self._pause_markers: set[int] = set()

    @property
    def token_count(self) -> int:
        return len(self._tokens)

    def mark_pause(self) -> None:
        """Record a pause after the tokens received so far."""
        self._pause_markers.add(len(self._tokens))

    def apply(self, tokens: tuple[Token, ...], replaces_from_ms: int | None) -> None:
        """Add one result's tokens, applying ``RecognitionResult`` revision semantics.

        With ``replaces_from_ms`` set, earlier tokens from that stream time on are
        replaced. Tokens without timing cannot be placed in time, so a revision
        also drops them and everything after them (conservative: context is
        lost, never invented).
        """
        for token in tokens:
            if token.unit_type is not self.unit_type:
                raise ContractViolation(
                    f"token unit type {token.unit_type} differs from the stream's {self.unit_type}"
                )
        if replaces_from_ms is not None:
            keep = 0
            for token in self._tokens:
                if token.start_ms is None or token.start_ms >= replaces_from_ms:
                    break
                keep += 1
            del self._tokens[keep:]
            self._pause_markers = {m for m in self._pause_markers if m <= keep}
        self._tokens.extend(tokens)

    def words(self) -> list[RecognisedWord]:
        """All recognised words of the stream, oldest first; empty-matching words dropped."""
        raw = self._build_words()
        words: list[RecognisedWord] = []
        carry_pause = False
        for word in raw:
            if not word.norm:
                # E.g. a token holding only a pause mark: not a word, but keep its pause.
                carry_pause = carry_pause or word.pause_before
                continue
            pause = word.pause_before or carry_pause
            carry_pause = False
            if words and not pause:
                previous = words[-1]
                if (
                    previous.end_ms is not None
                    and word.start_ms is not None
                    and word.start_ms - previous.end_ms >= self.pause_gap_ms
                ):
                    pause = True
            if pause != word.pause_before:
                word = RecognisedWord(
                    word.norm, word.complete, pause, word.confidence, word.start_ms, word.end_ms
                )
            words.append(word)
        return words

    def _build_words(self) -> list[RecognisedWord]:
        markers = self._pause_markers
        if self.unit_type is UnitType.WORD:
            words: list[RecognisedWord] = []
            for index, token in enumerate(self._tokens):
                for piece_number, piece in enumerate(token.text.split()):
                    builder = _WordBuilder.new(index in markers and piece_number == 0)
                    builder.add(piece, token)
                    words.append(builder.build(complete=True))
            return words

        words = []
        current: _WordBuilder | None = None
        pending_pause = False
        for index, token in enumerate(self._tokens):
            if index in markers:
                if current is not None and current.parts:
                    words.append(current.build(complete=True))
                current = None
                pending_pause = True
            text = token.text
            if self.unit_type is UnitType.CHAR:
                if text.strip() == "" or text in CHAR_WORD_SEPARATORS:
                    if current is not None and current.parts:
                        words.append(current.build(complete=True))
                    current = None
                    continue
            else:  # SUBWORD
                starts_word = text.startswith(SUBWORD_WORD_START) or text[:1].isspace()
                text = text.replace(SUBWORD_WORD_START, " ").strip()
                if starts_word and current is not None and current.parts:
                    words.append(current.build(complete=True))
                    current = None
                if not text:
                    continue
            if current is None:
                current = _WordBuilder.new(pending_pause)
                pending_pause = False
            current.add(text, token)
        if current is not None and current.parts:
            words.append(current.build(complete=len(self._tokens) in markers))
        return words
