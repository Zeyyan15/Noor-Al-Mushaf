"""Map an off-the-shelf CTC model's output vocabulary onto an S1 letter inventory (E0 prep).

Design: ``docs/E0_MODEL_READINESS_REVIEW.md`` §8. No audio, no model weights and no
I/O beyond what the caller passes in. The frozen normaliser and the S1 inventory are
used **read-only**.

Two outputs, kept apart on purpose:

1. **Posterior path** (``map_log_probs``), for the S3 ``PosteriorAligner``. A
   ``T x V`` matrix of log-probabilities over the *model's* tokens becomes a
   ``T x 38`` matrix over ``ar-letters-v1``:

   - **CTC blank: copied unchanged.** Column ``<blank>`` is the model's blank
     column, bit for bit. Nothing else is ever added to it, so a frame keeps exactly
     the blank evidence the model gave (``tests``: bitwise equality).
   - **Word separator:** copied unchanged from the model's word delimiter.
   - **Letters:** a model token whose single character the frozen
     ``normalize_arabic_text`` turns into an S1 letter maps to that letter. When
     several tokens fold onto one letter (أ إ آ → ا, ى → ي), their probabilities
     are added (log-sum-exp): they are the same S1 event.
   - **Everything else is excluded, not reassigned:** diacritics, tatweel, special
     tokens (``<s>``, ``</s>``, ``<unk>``) and unmapped symbols (``-``) contribute
     to **no** S1 column. Rows are **not** renormalised, so excluded mass is never
     spread over the blank or the letters. The excluded mass is returned per frame
     and per role (``MappingDiagnostics``) so it can be reported, not lost.
   - **S1 letters the model cannot emit** (for this model: ۥ ۦ ۧ ۨ) get a fixed,
     very low log-probability (``AbsentUnitPolicy.FLOOR``), so aligning a word that
     contains one costs a known, reported penalty. ``SHARE`` (copying an explicitly
     configured letter's evidence, never the blank's) exists only as a variant to
     be compared on validation audio; it is not a default.

   S3 scores each frame relative to the best of the 38 units, so rows that do not
   sum to one are valid input; the contract never required normalised rows.

2. **Token path** (``greedy_decode``), for transcript diagnostics (CER/LER/WER) and
   the E1-abl-style text route. Decoding happens **in the model's own vocabulary**
   with the standard CTC rule (argmax per frame, merge consecutive identical
   tokens, then drop the blank only), so the model's decoding semantics are
   untouched: a diacritic or tatweel between two identical letters separates them,
   exactly as the model's own decoder would. Every emitted symbol is kept: letters
   are mapped through the frozen normaliser; diacritics, special and unmapped
   symbols stay attached to their word, so a wrong or unreadable prediction remains
   visible as an error.

Known effect, documented and tested: folding distinct model tokens onto one S1
letter means two consecutive frames ``أ`` then ``ا`` (no blank between) are two
letters for the model but one ``ا`` when the S1 matrix is read as CTC. The token
path keeps the model's reading.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from ml.acoustic.letter_units import (
    BLANK,
    LETTERS,
    LETTERS_V1,
    SEPARATOR,
    LetterInventory,
)
from ml.preprocessing.arabic_text import normalize_arabic_text
from ml.tracking.contracts import FramePosteriors

# Tashkeel block plus superscript alef, as in S1 (letter_units._TASHKEEL_RANGE).
_TASHKEEL = frozenset(chr(c) for c in range(0x064B, 0x0660)) | {"\u0670"}
_LETTER_SET = frozenset(LETTERS)
DEFAULT_FLOOR_LOG_PROB = math.log(1e-12)  # ≈ -27.63; far below any real model output
_ROW_SUM_TOLERANCE = 1e-3


class TokenRole(StrEnum):
    """How one model token is treated."""

    BLANK = "BLANK"  # the CTC blank: copied unchanged
    SEPARATOR = "SEPARATOR"  # the word delimiter: copied unchanged
    LETTER = "LETTER"  # maps to one S1 letter
    DIACRITIC = "DIACRITIC"  # tashkeel: excluded from S1 columns, reported
    NON_LETTER = "NON_LETTER"  # removed by the frozen normaliser (e.g. tatweel)
    SPECIAL = "SPECIAL"  # <s>, </s>, <unk>: excluded, reported
    UNMAPPED = "UNMAPPED"  # anything else (e.g. "-"): excluded, reported


EXCLUDED_ROLES = frozenset(
    {TokenRole.DIACRITIC, TokenRole.NON_LETTER, TokenRole.SPECIAL, TokenRole.UNMAPPED}
)


class AbsentUnitPolicy(StrEnum):
    """What an S1 letter with no model token receives."""

    FLOOR = "FLOOR"  # a fixed very low log-probability (default)
    SHARE = "SHARE"  # a copy of explicitly configured source letters' evidence


class VocabularyError(ValueError):
    """The model vocabulary or the mapping request is not usable."""


@dataclass(frozen=True, slots=True)
class ModelVocabulary:
    """A CTC model's output tokens in column order, with its blank and delimiter."""

    vocabulary_id: str
    tokens: tuple[str, ...]
    blank_token: str
    word_delimiter: str
    special_tokens: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.vocabulary_id, str) or not self.vocabulary_id.strip():
            raise VocabularyError("vocabulary_id must be non-empty text")
        if not self.tokens or len(set(self.tokens)) != len(self.tokens):
            raise VocabularyError("tokens must be non-empty and unique")
        if any(not isinstance(t, str) or t == "" for t in self.tokens):
            raise VocabularyError("every token must be non-empty text")
        if self.blank_token not in self.tokens:
            raise VocabularyError("blank_token is not in the vocabulary")
        if self.word_delimiter not in self.tokens:
            raise VocabularyError("word_delimiter is not in the vocabulary")
        if self.blank_token == self.word_delimiter:
            raise VocabularyError("blank_token and word_delimiter must differ")
        if not self.special_tokens <= frozenset(self.tokens):
            raise VocabularyError("special_tokens must all be in the vocabulary")
        if {self.blank_token, self.word_delimiter} & self.special_tokens:
            raise VocabularyError("blank and delimiter must not be listed as special tokens")

    @classmethod
    def from_mapping(
        cls,
        vocabulary_id: str,
        mapping: Mapping[str, int],
        *,
        blank_token: str,
        word_delimiter: str,
        special_tokens: Sequence[str] = (),
    ) -> ModelVocabulary:
        """Build from a ``vocab.json``-style ``{token: id}`` mapping (ids 0..V-1, no gaps)."""
        ids = sorted(mapping.values())
        if ids != list(range(len(mapping))):
            raise VocabularyError("token ids must be exactly 0..V-1")
        tokens = tuple(sorted(mapping, key=mapping.__getitem__))
        return cls(vocabulary_id, tokens, blank_token, word_delimiter, frozenset(special_tokens))

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def blank_index(self) -> int:
        return self.tokens.index(self.blank_token)

    @property
    def delimiter_index(self) -> int:
        return self.tokens.index(self.word_delimiter)


@dataclass(frozen=True, slots=True)
class TokenMapping:
    index: int
    token: str
    role: TokenRole
    unit: str | None  # the S1 unit for BLANK / SEPARATOR / LETTER, else None


def classify_token(token: str, vocabulary: ModelVocabulary) -> TokenMapping:
    """Classify one token. Letters are decided by the frozen normaliser, never by hand."""
    index = vocabulary.tokens.index(token)
    if token == vocabulary.blank_token:
        return TokenMapping(index, token, TokenRole.BLANK, BLANK)
    if token == vocabulary.word_delimiter:
        return TokenMapping(index, token, TokenRole.SEPARATOR, SEPARATOR)
    if token in vocabulary.special_tokens:
        return TokenMapping(index, token, TokenRole.SPECIAL, None)
    if len(token) != 1:
        return TokenMapping(index, token, TokenRole.UNMAPPED, None)
    normalised = normalize_arabic_text(token)
    if len(normalised) == 1 and normalised in _LETTER_SET:
        return TokenMapping(index, token, TokenRole.LETTER, normalised)
    if normalised == "":
        role = TokenRole.DIACRITIC if token in _TASHKEEL else TokenRole.NON_LETTER
        return TokenMapping(index, token, role, None)
    return TokenMapping(index, token, TokenRole.UNMAPPED, None)


@dataclass(frozen=True, slots=True)
class VocabularyMapping:
    """A fixed, versioned mapping from one model vocabulary to one S1 inventory."""

    vocabulary: ModelVocabulary
    inventory: LetterInventory
    tokens: tuple[TokenMapping, ...]
    absent_units: tuple[str, ...]  # S1 letters with no source token
    absent_policy: AbsentUnitPolicy
    floor_log_prob: float
    shared_sources: Mapping[str, tuple[str, ...]]  # SHARE only: S1 unit -> source S1 letters
    _sources: tuple[tuple[int, ...], ...] = field(repr=False, compare=False)  # per S1 column
    _excluded: Mapping[TokenRole, tuple[int, ...]] = field(repr=False, compare=False)

    @property
    def mapping_id(self) -> str:
        """Stable identifier: changes whenever any mapping choice changes."""
        payload = {
            "vocabulary_id": self.vocabulary.vocabulary_id,
            "tokens": list(self.vocabulary.tokens),
            "inventory_id": self.inventory.inventory_id,
            "roles": [(t.token, t.role.value, t.unit) for t in self.tokens],
            "absent_policy": self.absent_policy.value,
            "floor_log_prob": round(self.floor_log_prob, 6),
            "shared_sources": {k: list(v) for k, v in sorted(self.shared_sources.items())},
        }
        digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        return f"{self.vocabulary.vocabulary_id}->{self.inventory.inventory_id}/{digest}"

    def role_of(self, index: int) -> TokenRole:
        return self.tokens[index].role

    def tokens_with_role(self, role: TokenRole) -> tuple[TokenMapping, ...]:
        return tuple(t for t in self.tokens if t.role is role)

    def source_indices(self, unit: str) -> tuple[int, ...]:
        """Model columns that feed one S1 unit (empty for an absent letter)."""
        return self._sources[self.inventory.index(unit)]


def build_vocabulary_mapping(
    vocabulary: ModelVocabulary,
    inventory: LetterInventory = LETTERS_V1,
    *,
    absent_policy: AbsentUnitPolicy = AbsentUnitPolicy.FLOOR,
    floor_log_prob: float = DEFAULT_FLOOR_LOG_PROB,
    shared_sources: Mapping[str, Sequence[str]] | None = None,
) -> VocabularyMapping:
    """Build the mapping. Only the letters-only inventory is supported (see the design)."""
    if inventory.include_diacritics:
        raise VocabularyError(
            "only a letters-only inventory is supported: a diacritic inventory would need "
            "target units the model may never emit (design §8.6)"
        )
    if not isinstance(absent_policy, AbsentUnitPolicy):
        raise VocabularyError("absent_policy must be an AbsentUnitPolicy")
    if not (math.isfinite(floor_log_prob) and floor_log_prob < 0):
        raise VocabularyError("floor_log_prob must be a finite negative number")

    mapped = tuple(classify_token(t, vocabulary) for t in vocabulary.tokens)
    sources: list[list[int]] = [[] for _ in inventory.units]
    for t in mapped:
        if t.unit is not None:
            sources[inventory.index(t.unit)].append(t.index)
    absent = tuple(
        u for i, u in enumerate(inventory.units) if i >= 2 and not sources[i]  # letters only
    )

    shared: dict[str, tuple[str, ...]] = {}
    if absent_policy is AbsentUnitPolicy.SHARE:
        if not shared_sources:
            raise VocabularyError("SHARE needs an explicit shared_sources map")
        for unit, srcs in shared_sources.items():
            if unit not in absent:
                raise VocabularyError(f"{unit!r} is not an absent unit; nothing to share")
            srcs = tuple(srcs)
            if not srcs or any(s not in _LETTER_SET or s in absent for s in srcs):
                raise VocabularyError(f"sources for {unit!r} must be present S1 letters")
            shared[unit] = srcs
        missing = [u for u in absent if u not in shared]
        if missing:
            raise VocabularyError(f"SHARE leaves absent units without a source: {missing}")
    elif shared_sources:
        raise VocabularyError("shared_sources is only used with AbsentUnitPolicy.SHARE")

    excluded = {
        role: tuple(t.index for t in mapped if t.role is role) for role in sorted(EXCLUDED_ROLES)
    }
    return VocabularyMapping(
        vocabulary=vocabulary,
        inventory=inventory,
        tokens=mapped,
        absent_units=absent,
        absent_policy=absent_policy,
        floor_log_prob=float(floor_log_prob),
        shared_sources=shared,
        _sources=tuple(tuple(s) for s in sources),
        _excluded=excluded,
    )


# -- posterior path ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MappingDiagnostics:
    """What the mapping left out, per frame, so it can be reported (never silently lost)."""

    excluded_log_mass: np.ndarray  # (T,) log of total probability on excluded tokens
    excluded_by_role: Mapping[TokenRole, np.ndarray]  # role -> (T,) log mass (-inf if none)
    argmax_role_counts: Mapping[TokenRole, int]  # frames whose model argmax has each role
    absent_units: tuple[str, ...]
    absent_policy: AbsentUnitPolicy

    @property
    def frames(self) -> int:
        return int(self.excluded_log_mass.shape[0])

    @property
    def mean_excluded_probability(self) -> float:
        return float(np.mean(np.exp(self.excluded_log_mass)))


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    if values.shape[axis] == 0:
        shape = list(values.shape)
        del shape[axis]
        return np.full(shape, -np.inf)
    peak = np.max(values, axis=axis, keepdims=True)
    safe = np.where(np.isfinite(peak), peak, 0.0)
    out = np.log(np.sum(np.exp(values - safe), axis=axis, keepdims=True)) + safe
    return np.squeeze(out, axis=axis)


def _check_log_probs(log_probs: object, vocabulary: ModelVocabulary) -> np.ndarray:
    if not isinstance(log_probs, np.ndarray):
        raise VocabularyError("log_probs must be a numpy array")
    if log_probs.ndim != 2 or log_probs.shape[0] < 1 or log_probs.shape[1] != vocabulary.size:
        raise VocabularyError("log_probs must be frames x model vocabulary size")
    array = log_probs.astype(np.float64)
    if not np.all(np.isfinite(array)):
        raise VocabularyError("log_probs must be finite")
    sums = _logsumexp(array, axis=1)
    if np.max(np.abs(sums)) > _ROW_SUM_TOLERANCE:
        raise VocabularyError(
            "rows must be log-probabilities (log-softmax), not raw logits: "
            f"max |logsumexp(row)| = {float(np.max(np.abs(sums))):.4f}"
        )
    return array


def map_log_probs(
    mapping: VocabularyMapping,
    log_probs: np.ndarray,
    *,
    frame_shift_ms: float,
    start_ms: int,
) -> tuple[FramePosteriors, MappingDiagnostics]:
    """Model-vocabulary log-probabilities -> S1 ``FramePosteriors`` plus diagnostics."""
    array = _check_log_probs(log_probs, mapping.vocabulary)
    inventory = mapping.inventory
    frames = array.shape[0]
    out = np.empty((frames, inventory.size), dtype=np.float64)

    for col, unit in enumerate(inventory.units):
        src = mapping._sources[col]
        if col in (inventory.blank_index, inventory.separator_index):
            # Exactly one source each (blank token, delimiter token): a plain copy.
            (only,) = src
            out[:, col] = array[:, only]
        elif src:
            out[:, col] = array[:, src[0]] if len(src) == 1 else _logsumexp(array[:, src], 1)
        elif mapping.absent_policy is AbsentUnitPolicy.SHARE:
            shared_cols = [
                i for s in mapping.shared_sources[unit] for i in mapping.source_indices(s)
            ]
            out[:, col] = _logsumexp(array[:, shared_cols], 1)
        else:
            out[:, col] = mapping.floor_log_prob

    by_role = {role: _logsumexp(array[:, list(idx)], 1) for role, idx in mapping._excluded.items()}
    all_excluded = [i for idx in mapping._excluded.values() for i in idx]
    excluded_mass = _logsumexp(array[:, all_excluded], 1)
    best = array.argmax(axis=1)
    counts = {role: 0 for role in TokenRole}
    for b in best:
        counts[mapping.tokens[int(b)].role] += 1

    posteriors = FramePosteriors(
        unit_inventory_id=inventory.inventory_id,
        unit_inventory=inventory.units,
        blank_index=inventory.blank_index,
        frame_shift_ms=frame_shift_ms,
        start_ms=start_ms,
        log_probs=out.astype(np.float32),
    )
    # The blank column must be the model's blank column (float32 round trip).
    blank_in = log_probs[:, mapping.vocabulary.blank_index].astype(np.float32)
    if not np.array_equal(posteriors.log_probs[:, inventory.blank_index], blank_in):
        raise AssertionError("blank column changed by the mapping")  # pragma: no cover
    diagnostics = MappingDiagnostics(
        excluded_log_mass=excluded_mass,
        excluded_by_role=by_role,
        argmax_role_counts=counts,
        absent_units=mapping.absent_units,
        absent_policy=mapping.absent_policy,
    )
    return posteriors, diagnostics


# -- token path -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EmittedSymbol:
    """One symbol of the collapsed CTC best path, in the model's vocabulary."""

    token: str
    role: TokenRole
    unit: str | None
    first_frame: int
    last_frame: int
    log_prob: float  # mean argmax log-probability over its frames


@dataclass(frozen=True, slots=True)
class DecodedWord:
    raw: str  # every emitted symbol of the word, in the model's spelling
    letters: tuple[str, ...]  # S1 letter units (frozen normaliser)
    diacritics: tuple[str, ...]
    non_letters: tuple[str, ...]  # removed by the frozen normaliser, e.g. tatweel (harmless)
    unreadable: tuple[str, ...]  # special and unmapped tokens: kept as visible errors
    first_frame: int
    last_frame: int
    confidence: float  # exp(mean log-prob of the word's symbols)

    @property
    def has_unreadable(self) -> bool:
        """True if the word contains a special or unmapped token (a visible error)."""
        return bool(self.unreadable)

    @property
    def letters_text(self) -> str:
        return "".join(self.letters)


@dataclass(frozen=True, slots=True)
class DecodedTranscript:
    mapping_id: str
    frames: int
    symbols: tuple[EmittedSymbol, ...]
    words: tuple[DecodedWord, ...]

    def letter_units(self) -> tuple[str, ...]:
        """S1 letters with ``|`` between words, for S4 ``unit_error_rate``/``transcript_quality``.

        Words with no letter at all (only unreadable symbols) become no letter units;
        they stay visible in ``words`` and in ``unreadable_words``.
        """
        out: list[str] = []
        for word in self.words:
            if not word.letters:
                continue
            if out:
                out.append(SEPARATOR)
            out.extend(word.letters)
        return tuple(out)

    @property
    def unreadable_words(self) -> int:
        return sum(1 for w in self.words if w.has_unreadable)

    @property
    def diacritics_emitted(self) -> int:
        return sum(len(w.diacritics) for w in self.words)


def greedy_decode(mapping: VocabularyMapping, log_probs: np.ndarray) -> DecodedTranscript:
    """Best-path CTC decoding in the model's own vocabulary (standard rule, blank kept intact)."""
    array = _check_log_probs(log_probs, mapping.vocabulary)
    best = array.argmax(axis=1)
    blank = mapping.vocabulary.blank_index

    symbols: list[EmittedSymbol] = []
    t = 0
    frames = array.shape[0]
    while t < frames:
        index = int(best[t])
        end = t
        while end + 1 < frames and int(best[end + 1]) == index:
            end += 1
        if index != blank:
            tm = mapping.tokens[index]
            mean_lp = float(np.mean(array[t : end + 1, index]))
            symbols.append(EmittedSymbol(tm.token, tm.role, tm.unit, t, end, mean_lp))
        t = end + 1

    words: list[DecodedWord] = []
    current: list[EmittedSymbol] = []

    def flush() -> None:
        if not current:
            return
        raw = "".join(s.token for s in current)
        letters = tuple(s.unit for s in current if s.role is TokenRole.LETTER)
        diacritics = tuple(s.token for s in current if s.role is TokenRole.DIACRITIC)
        non_letters = tuple(s.token for s in current if s.role is TokenRole.NON_LETTER)
        unreadable = tuple(
            s.token for s in current if s.role in (TokenRole.SPECIAL, TokenRole.UNMAPPED)
        )
        confidence = math.exp(sum(s.log_prob for s in current) / len(current))
        words.append(
            DecodedWord(
                raw,
                letters,
                diacritics,
                non_letters,
                unreadable,
                current[0].first_frame,
                current[-1].last_frame,
                confidence,
            )
        )
        current.clear()

    for symbol in symbols:
        if symbol.role is TokenRole.SEPARATOR:
            flush()
        else:
            current.append(symbol)
    flush()
    return DecodedTranscript(mapping.mapping_id, frames, tuple(symbols), tuple(words))


# -- the provisional E0 candidate's vocabulary (text from its public vocab.json) -----------------

#: ``jonatasgrosman/wav2vec2-large-xlsr-53-arabic`` ``vocab.json`` at revision
#: ``af46c2d8531b8dcbb5e23b952f739b372c2e5d2d``, read from the Hub on 2026-12-25 (text only;
#: no weights). The model is **provisional** and not registered; this constant lets the
#: mapping be tested on the real token list before any download.
JONATASGROSMAN_XLSR53_AR_VOCAB: dict[str, int] = {
    "<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "-": 5,
    "\u0621": 6, "\u0622": 7, "\u0623": 8, "\u0624": 9, "\u0625": 10, "\u0626": 11,
    "\u0627": 12, "\u0628": 13, "\u0629": 14, "\u062a": 15, "\u062b": 16, "\u062c": 17,
    "\u062d": 18, "\u062e": 19, "\u062f": 20, "\u0630": 21, "\u0631": 22, "\u0632": 23,
    "\u0633": 24, "\u0634": 25, "\u0635": 26, "\u0636": 27, "\u0637": 28, "\u0638": 29,
    "\u0639": 30, "\u063a": 31, "\u0640": 32, "\u0641": 33, "\u0642": 34, "\u0643": 35,
    "\u0644": 36, "\u0645": 37, "\u0646": 38, "\u0647": 39, "\u0648": 40, "\u0649": 41,
    "\u064a": 42, "\u064b": 43, "\u064c": 44, "\u064d": 45, "\u064e": 46, "\u064f": 47,
    "\u0650": 48, "\u0651": 49, "\u0652": 50,
}  # fmt: skip


def jonatasgrosman_vocabulary() -> ModelVocabulary:
    """The provisional E0 candidate's vocabulary: ``<pad>`` is the CTC blank, ``|`` the delimiter."""
    return ModelVocabulary.from_mapping(
        "jonatasgrosman-xlsr53-ar@af46c2d8",
        JONATASGROSMAN_XLSR53_AR_VOCAB,
        blank_token="<pad>",
        word_delimiter="|",
        special_tokens=("<s>", "</s>", "<unk>"),
    )
