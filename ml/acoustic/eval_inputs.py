"""Evaluation input builders from the frozen split manifest (Implementation Phase 2, task S5).

Design reference: ``docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md`` §4.2 and §5.2-5.3;
split rules ``D-021`` to ``D-024`` (``docs/MUALEM_SPLIT_DESIGN.md``).

**Metadata only.** The builders read manifest rows (``mualem_split_v1.jsonl``),
optionally the manifest summary and the quarantine list, and the frozen Tanzil
corpus through the Phase 1 passage API. They never open, decode or reference an
audio file: a record points at a clip only by its ``segment_uid``.

Three kinds of input are built:

- **T1 clip records** (``ClipInput``): one per accepted manifest row, the clip
  located in a reference passage (by default its own Surah), with its
  zero-based passage positions, stable word IDs, the S2 CTC target of exactly
  those words, and the flags evaluation needs (identical-Ayah copy, first words
  after an unvoiced Basmala, MVP or not).
- **T2 stream specs** (``StreamSpec``): a reciter's clips of one Surah in one
  Mushaf, in recitation order, with the reference position at every clip
  boundary and the relation between successive clips. Variants drop, substitute
  or repeat one clip, chosen deterministically from a seed.
- **T3 off-passage specs** (``OffPassageInput``): a clip paired with a different
  MVP passage that does not contain the clip's matching text.

**Nothing is dropped silently.** Every manifest row ends up either as a record
or as an ``Exclusion`` with a fixed reason code; the report checks
``rows_read == included + excluded``.

**Split integrity.** A row is kept only when its reciter belongs to its split
under the frozen allocation (``ml.data.mualem_split.SPLIT_RECITERS``); after the
build, ``verify_split_integrity`` re-checks that no reciter, Mushaf or
``segment_uid`` is in two splits, and that T2 streams and T3 pairs never mix
splits. The split manifest is never written.

**Scoring rules.** Basmala words ``S:1:1``-``S:1:4`` of Surahs other than 1 and 9
(``D-022``) and the words of 109:1 (``D-023``) stay in the reference passage but
are listed as *unscored*; a manifest row mapped onto them is excluded. Results
built from these inputs are inputs, not accuracy figures: the licence status of
the source dataset (``NOT_APPROVED``) is carried on every record.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

from ml.acoustic.ctc_targets import build_ctc_target
from ml.acoustic.letter_units import LETTERS_V1, LetterInventory
from ml.data.mualem_adapter import (
    DATASET_ID,
    DATASET_REVISION,
    LICENSE_STATUS,
    basmala_word_offset,
)
from ml.data.mualem_split import SPLIT_RECITERS, SPLITS, UNAVAILABLE_MVP_AYAHS
from ml.data.quran_passages import AssembledPassage, assemble_passage
from ml.data.quran_words import AyahWordSegmentation, build_quran_word_corpus, is_mvp_surah
from ml.tracking.identical_ayahs import build_identical_ayah_index

EVAL_INPUTS_VERSION = "s5-eval-inputs-v1"

# Reported, never used to exclude: duration_s and source_time_s are separate dataset fields.
TIMING_DISCREPANCY_TOLERANCE_S = 0.01

JUZ30_FIRST_SURAH = 78
JUZ30_LAST_SURAH = 114

REQUIRED_ROW_FIELDS: tuple[str, ...] = (
    "split",
    "segment_uid",
    "source_line",
    "dataset_id",
    "dataset_revision",
    "moshaf_id",
    "segment_index",
    "reciter_id",
    "surah_number",
    "ayah_number",
    "start_word_id",
    "end_word_id",
    "word_ids",
    "source_time_s",
    "duration_s",
    "text_verification",
    "license_status",
)


class ExclusionReason(str, Enum):
    """Why a manifest row did not become a T1 record. Checked in this order."""

    MALFORMED_RECORD = "malformed_record"
    DUPLICATE_SEGMENT_UID = "duplicate_segment_uid"
    PROVENANCE_MISMATCH = "provenance_mismatch"
    UNKNOWN_SPLIT = "unknown_split"
    UNKNOWN_RECITER = "unknown_reciter"
    SPLIT_MISMATCH = "split_mismatch"
    QUARANTINED = "quarantined"
    TEXT_NOT_VERIFIED = "text_not_verified"
    INVALID_TIMING = "invalid_timing"
    NO_WORD_IDS = "no_word_ids"
    UNKNOWN_WORD_ID = "unknown_word_id"
    START_END_MISMATCH = "start_end_mismatch"
    WORDS_OUTSIDE_AYAH = "words_outside_ayah"
    UNSCORED_WORDS = "unscored_words"
    OUTSIDE_SCOPE = "outside_scope"
    UNSUPPORTED_PASSAGE = "unsupported_passage"
    NON_CONTIGUOUS_WORDS = "non_contiguous_words"
    TARGET_BUILD_FAILED = "target_build_failed"


SPLIT_INTEGRITY_REASONS: frozenset[ExclusionReason] = frozenset(
    {
        ExclusionReason.UNKNOWN_SPLIT,
        ExclusionReason.UNKNOWN_RECITER,
        ExclusionReason.SPLIT_MISMATCH,
        ExclusionReason.DUPLICATE_SEGMENT_UID,
    }
)


class Scope(str, Enum):
    """Which Surahs are kept. ``ALL`` keeps non-MVP clips, flagged ``is_mvp=False``."""

    ALL = "all"
    MVP = "mvp"


class PassageMode(str, Enum):
    """The reference passage a T1 clip is located in (design §5.2)."""

    SURAH = "surah"  # MVP passage: the clip's own Surah
    JUZ30 = "juz30"  # secondary: the whole of Juz 30 (78:1-114:6)


class ExpectedOutcome(str, Enum):
    """What a correct tracker must do with a T1 clip."""

    POSITION = "POSITION_AVAILABLE"
    # Clip entirely inside one copy of an identical-Ayah group: a lone clip gives
    # no following-Ayah or same-breath evidence, so D-027 requires UNCERTAIN.
    UNCERTAIN_IDENTICAL_AYAH = "UNCERTAIN_IDENTICAL_AYAH"


class EvalInputError(ValueError):
    """Raised for bad builder arguments or a broken split-integrity invariant."""


class SplitIntegrityError(EvalInputError):
    """Raised when records would leak a reciter, Mushaf or clip across splits."""


# --------------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class Exclusion:
    """A manifest row that was not turned into a record, and why."""

    split: str
    segment_uid: str
    source_line: int | None
    reason: ExclusionReason
    detail: str


@dataclass(frozen=True, slots=True)
class PassageInfo:
    """A reference passage and its scoring rules."""

    passage_id: str
    start_surah: int
    end_surah: int
    total_words: int
    unscored_positions: tuple[int, ...]
    unscored_reasons: Mapping[int, str]
    optional_prefix_positions: tuple[int, ...]  # unvoiced Basmala words a tracker may skip
    identical_ayah_groups: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class ClipInput:
    """T1: one clip located in its reference passage. Holds no audio."""

    split: str
    segment_uid: str
    source_line: int
    reciter_id: int
    moshaf_id: str
    segment_index: str
    surah_number: int
    ayah_number: int
    is_mvp: bool
    passage_id: str
    word_ids: tuple[str, ...]
    positions: tuple[int, ...]
    start_position: int
    end_position: int
    start_word_id: str
    end_word_id: str
    source_time_s: tuple[float, float]
    duration_s: float
    inventory_id: str
    unit_ids: tuple[int, ...]
    unit_positions: tuple[int, ...]
    min_frames: int
    timing_discrepancy_s: float  # |(end - start) - duration_s|, from two dataset fields
    follows_unvoiced_basmala: bool
    identical_copy_ayahs: tuple[str, ...]
    expected_outcome: ExpectedOutcome
    license_status: str

    @property
    def sort_key(self) -> tuple[Any, ...]:
        return (
            SPLITS.index(self.split),
            self.reciter_id,
            self.moshaf_id,
            self.surah_number,
            self.ayah_number,
            self.start_position,
            self.segment_index,
            self.segment_uid,
        )

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["expected_outcome"] = self.expected_outcome.value
        return data


class BoundaryRelation(str, Enum):
    """How a clip relates to the previous clip of a stream, in passage positions."""

    FIRST = "first"
    CONTIGUOUS = "contiguous"  # starts right after the previous clip
    GAP = "gap"  # words between the two clips have no clip
    OVERLAP = "overlap"  # starts inside the previous clip: a restart
    BACKWARD = "backward"  # starts before the previous clip: a substituted or repeated clip


@dataclass(frozen=True, slots=True)
class StreamClip:
    segment_uid: str
    start_position: int
    end_position: int
    relation: BoundaryRelation
    gap_words: int  # words skipped before this clip (GAP only); 0 otherwise


class StreamVariant(str, Enum):
    BASE = "T2"
    SKIP = "T2-skip"
    SUBSTITUTE = "T2-sub"
    RESTART = "T2-restart"


@dataclass(frozen=True, slots=True)
class StreamSpec:
    """T2: a simulated continuous recitation. Truth is known only at clip boundaries."""

    variant: StreamVariant
    split: str
    reciter_id: int
    moshaf_id: str
    surah_number: int
    passage_id: str
    clips: tuple[StreamClip, ...]
    boundary_reference_positions: tuple[int, ...]  # end position after each clip
    edited_index: int | None  # clip index changed by the variant, if any
    edit_detail: str

    @property
    def segment_uids(self) -> tuple[str, ...]:
        return tuple(clip.segment_uid for clip in self.clips)


@dataclass(frozen=True, slots=True)
class OffPassageInput:
    """T3: a clip fed with a wrong MVP passage; it must never be confirmed."""

    split: str
    segment_uid: str
    reciter_id: int
    true_passage_id: str
    negative_passage_id: str
    expected: str = "NOT_POSITION_AVAILABLE"


@dataclass(frozen=True, slots=True)
class OffPassageSkip:
    """A clip for which no safe negative passage exists."""

    split: str
    segment_uid: str
    reason: str


@dataclass(slots=True)
class EvalInputReport:
    """Counts and checks for one T1 build."""

    version: str
    inventory_id: str
    scope: Scope
    passage_mode: PassageMode
    rows_read: int = 0
    included: Counter[str] = field(default_factory=Counter)
    included_mvp: Counter[str] = field(default_factory=Counter)
    expected_uncertain: Counter[str] = field(default_factory=Counter)
    follows_unvoiced_basmala: Counter[str] = field(default_factory=Counter)
    timing_discrepancy_over_tolerance: Counter[str] = field(default_factory=Counter)
    max_timing_discrepancy_s: float = 0.0
    excluded: Counter[tuple[str, str]] = field(default_factory=Counter)
    reciters: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    mushafs: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    digest: str = ""

    @property
    def total_included(self) -> int:
        return sum(self.included.values())

    @property
    def total_excluded(self) -> int:
        return sum(self.excluded.values())

    def excluded_by_reason(self) -> dict[str, int]:
        totals: Counter[str] = Counter()
        for (_, reason), count in self.excluded.items():
            totals[reason] += count
        return dict(sorted(totals.items()))

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "inventory_id": self.inventory_id,
            "scope": self.scope.value,
            "passage_mode": self.passage_mode.value,
            "rows_read": self.rows_read,
            "included": {s: self.included[s] for s in SPLITS},
            "included_mvp": {s: self.included_mvp[s] for s in SPLITS},
            "expected_uncertain_identical_ayah": {s: self.expected_uncertain[s] for s in SPLITS},
            "follows_unvoiced_basmala": {s: self.follows_unvoiced_basmala[s] for s in SPLITS},
            "timing_discrepancy_over_tolerance": {
                s: self.timing_discrepancy_over_tolerance[s] for s in SPLITS
            },
            "timing_discrepancy_tolerance_s": TIMING_DISCREPANCY_TOLERANCE_S,
            "max_timing_discrepancy_s": self.max_timing_discrepancy_s,
            "excluded": {
                f"{split}/{reason}": count
                for (split, reason), count in sorted(self.excluded.items())
            },
            "excluded_by_reason": self.excluded_by_reason(),
            "reciters": {s: sorted(self.reciters.get(s, ())) for s in SPLITS},
            "mushafs": {s: sorted(self.mushafs.get(s, ())) for s in SPLITS},
            "digest": self.digest,
            "license_status": LICENSE_STATUS,
            "note": "Evaluation inputs built from manifest metadata only; no audio read; "
            "not an accuracy result.",
        }


@dataclass(frozen=True, slots=True)
class EvalInputBuild:
    records: tuple[ClipInput, ...]
    exclusions: tuple[Exclusion, ...]
    report: EvalInputReport
    passages: Mapping[str, PassageInfo]


# --------------------------------------------------------------------------- loading


def iter_manifest_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Yield manifest rows (JSON objects) in file order. Reads text metadata only."""
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                yield {"_malformed": f"line {line_number}: invalid JSON ({error.msg})"}
                continue
            yield (
                row
                if isinstance(row, dict)
                else {"_malformed": f"line {line_number}: not an object"}
            )


def load_quarantined_uids(path: Path) -> frozenset[str]:
    """``segment_uid`` values listed in the adapter's quarantine file (metadata only)."""
    uids: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                uid = json.loads(line).get("segment_uid")
                if isinstance(uid, str):
                    uids.add(uid)
    return frozenset(uids)


def load_and_check_allocation(summary_path: Path) -> Mapping[str, tuple[int, ...]]:
    """Return the frozen allocation after checking the manifest summary agrees with it."""
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    allocation = {split: tuple(summary["allocation"][split]) for split in SPLITS}
    frozen = {split: tuple(SPLIT_RECITERS[split]) for split in SPLITS}
    if allocation != frozen:
        raise SplitIntegrityError(
            f"manifest summary allocation {allocation} differs from the frozen allocation {frozen}"
        )
    return frozen


# --------------------------------------------------------------------------- passages


@lru_cache(maxsize=1)
def _default_segmentations() -> tuple[AyahWordSegmentation, ...]:
    return tuple(build_quran_word_corpus()[0])


class PassageCatalog:
    """Builds and caches reference passages and their scoring rules from the frozen corpus."""

    def __init__(self, segmentations: Sequence[AyahWordSegmentation] | None = None) -> None:
        self._segmentations = (
            tuple(segmentations) if segmentations is not None else _default_segmentations()
        )
        self._final_ayahs: dict[int, int] = {}
        for seg in self._segmentations:
            self._final_ayahs[seg.surah_number] = max(
                self._final_ayahs.get(seg.surah_number, 0), seg.ayah_number
            )
        self._passages: dict[str, AssembledPassage] = {}
        self._infos: dict[str, PassageInfo] = {}
        self._identical: dict[str, Any] = {}
        self._word_ids = frozenset(
            word.word_id for seg in self._segmentations for word in seg.words
        )
        self._norm_sequences: dict[str, tuple[str, ...]] = {}

    @property
    def known_word_ids(self) -> frozenset[str]:
        return self._word_ids

    def has_surah(self, surah: int) -> bool:
        return surah in self._final_ayahs

    def surah_passage_id(self, surah: int) -> str:
        return f"{surah}:1-{surah}:{self._final_ayahs[surah]}"

    def juz30_passage_id(self) -> str:
        return f"{JUZ30_FIRST_SURAH}:1-{JUZ30_LAST_SURAH}:{self._final_ayahs[JUZ30_LAST_SURAH]}"

    def passage_for(self, surah: int, mode: PassageMode) -> AssembledPassage | None:
        """The reference passage for a clip of ``surah``, or ``None`` if unsupported."""
        if not self.has_surah(surah):
            return None
        if mode is PassageMode.SURAH:
            return self._get(surah, surah)
        if JUZ30_FIRST_SURAH <= surah <= JUZ30_LAST_SURAH and self.has_surah(JUZ30_LAST_SURAH):
            return self._get(JUZ30_FIRST_SURAH, JUZ30_LAST_SURAH)
        return None

    def surah_passage(self, surah: int) -> AssembledPassage:
        return self._get(surah, surah)

    def _get(self, first: int, last: int) -> AssembledPassage:
        passage_id = f"{first}:1-{last}:{self._final_ayahs[last]}"
        if passage_id not in self._passages:
            passage = assemble_passage(
                first, 1, last, self._final_ayahs[last], segmentations=self._segmentations
            )
            self._passages[passage_id] = passage
            self._identical[passage_id] = build_identical_ayah_index(passage)
            self._infos[passage_id] = self._info(passage)
            self._norm_sequences[passage_id] = tuple(w.text_norm for w in passage.words)
        return self._passages[passage_id]

    def info(self, passage_id: str) -> PassageInfo:
        return self._infos[passage_id]

    def identical_index(self, passage_id: str) -> Any:
        return self._identical[passage_id]

    def norm_sequence(self, passage_id: str) -> tuple[str, ...]:
        return self._norm_sequences[passage_id]

    def infos(self) -> Mapping[str, PassageInfo]:
        return dict(sorted(self._infos.items()))

    def _info(self, passage: AssembledPassage) -> PassageInfo:
        reasons: dict[int, str] = {}
        prefix: list[int] = []
        for word in passage.words:
            if word.word_index <= basmala_word_offset(word.surah_number, word.ayah_number):
                reasons[word.passage_word_index] = "basmala_no_audio (D-022)"
                prefix.append(word.passage_word_index)
            elif word.ayah_id in UNAVAILABLE_MVP_AYAHS:
                reasons[word.passage_word_index] = "unavailable_ayah (D-019, D-023)"
        index = self._identical[passage.passage_id]
        groups = tuple(tuple(copy.ayah_id for copy in group.copies) for group in index.groups)
        return PassageInfo(
            passage_id=passage.passage_id,
            start_surah=passage.start_surah,
            end_surah=passage.end_surah,
            total_words=passage.total_words,
            unscored_positions=tuple(sorted(reasons)),
            unscored_reasons=dict(sorted(reasons.items())),
            optional_prefix_positions=tuple(prefix),
            identical_ayah_groups=groups,
        )


# --------------------------------------------------------------------------- T1 builder


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _malformed(row: Mapping[str, Any]) -> str | None:
    if "_malformed" in row:
        return str(row["_malformed"])
    missing = [name for name in REQUIRED_ROW_FIELDS if name not in row]
    if missing:
        return f"missing fields {missing}"
    for name in ("split", "segment_uid", "moshaf_id", "segment_index", "dataset_id"):
        if not isinstance(row[name], str):
            return f"{name} is not a string"
    for name in ("source_line", "reciter_id", "surah_number", "ayah_number"):
        if not _is_int(row[name]):
            return f"{name} is not an integer"
    if not isinstance(row["word_ids"], list) or not all(
        isinstance(w, str) for w in row["word_ids"]
    ):
        return "word_ids is not a list of strings"
    return None


def _timing_problem(row: Mapping[str, Any]) -> str | None:
    times = row["source_time_s"]
    duration = row["duration_s"]
    if (
        not isinstance(times, list | tuple)
        or len(times) != 2
        or not all(isinstance(t, int | float) and not isinstance(t, bool) for t in times)
    ):
        return "source_time_s is not a [start, end] pair"
    if not isinstance(duration, int | float) or isinstance(duration, bool):
        return "duration_s is not a number"
    start, end = float(times[0]), float(times[1])
    if start < 0 or end <= start:
        return f"source_time_s {times} is not an increasing non-negative interval"
    if duration <= 0:
        return f"duration_s {duration} is not positive"
    # duration_s and source_time_s are separate dataset fields; a small
    # disagreement is recorded on the record (timing_discrepancy_s), not excluded.
    return None


class _T1Builder:
    def __init__(
        self,
        catalog: PassageCatalog,
        inventory: LetterInventory,
        scope: Scope,
        passage_mode: PassageMode,
        quarantined_uids: frozenset[str],
        allocation: Mapping[str, Sequence[int]],
    ) -> None:
        self.catalog = catalog
        self.inventory = inventory
        self.scope = scope
        self.mode = passage_mode
        self.quarantined = quarantined_uids
        self.reciter_split = {r: s for s, rs in allocation.items() for r in rs}
        if len(self.reciter_split) != sum(len(rs) for rs in allocation.values()):
            raise SplitIntegrityError("the allocation assigns a reciter to more than one split")
        self.seen: set[str] = set()

    def build(self, row: Mapping[str, Any]) -> ClipInput | Exclusion:
        split = row.get("split") if isinstance(row.get("split"), str) else "?"
        uid = row.get("segment_uid") if isinstance(row.get("segment_uid"), str) else "?"
        line = row.get("source_line") if _is_int(row.get("source_line")) else None

        def exclude(reason: ExclusionReason, detail: str) -> Exclusion:
            return Exclusion(split, uid, line, reason, detail)

        problem = _malformed(row)
        if problem:
            return exclude(ExclusionReason.MALFORMED_RECORD, problem)
        if uid in self.seen:
            return exclude(ExclusionReason.DUPLICATE_SEGMENT_UID, "segment_uid already used")
        self.seen.add(uid)
        if (
            row["dataset_id"] != DATASET_ID
            or row["dataset_revision"] != DATASET_REVISION
            or row["license_status"] != LICENSE_STATUS
            or uid != f"{DATASET_ID}@{DATASET_REVISION}:{row['moshaf_id']}:{row['segment_index']}"
        ):
            return exclude(
                ExclusionReason.PROVENANCE_MISMATCH,
                "dataset, revision, licence status or segment_uid differs from the frozen manifest",
            )
        if split not in SPLITS:
            return exclude(ExclusionReason.UNKNOWN_SPLIT, f"split {split!r}")
        reciter = row["reciter_id"]
        if reciter not in self.reciter_split:
            return exclude(ExclusionReason.UNKNOWN_RECITER, f"reciter {reciter} is not allocated")
        if self.reciter_split[reciter] != split:
            return exclude(
                ExclusionReason.SPLIT_MISMATCH,
                f"reciter {reciter} belongs to {self.reciter_split[reciter]!r}, row says {split!r}",
            )
        if uid in self.quarantined:
            return exclude(ExclusionReason.QUARANTINED, "listed in the adapter quarantine file")
        if row["text_verification"] != "exact_match":
            return exclude(
                ExclusionReason.TEXT_NOT_VERIFIED, f"text_verification {row['text_verification']!r}"
            )
        timing = _timing_problem(row)
        if timing:
            return exclude(ExclusionReason.INVALID_TIMING, timing)
        word_ids: list[str] = row["word_ids"]
        if not word_ids:
            return exclude(ExclusionReason.NO_WORD_IDS, "empty word_ids")
        unknown = [w for w in word_ids if w not in self.catalog.known_word_ids]
        if unknown:
            return exclude(
                ExclusionReason.UNKNOWN_WORD_ID, f"not in the frozen corpus: {unknown[:3]}"
            )
        if (word_ids[0], word_ids[-1]) != (row["start_word_id"], row["end_word_id"]):
            return exclude(ExclusionReason.START_END_MISMATCH, "start/end differ from word_ids")
        surah, ayah = row["surah_number"], row["ayah_number"]
        prefix = f"{surah}:{ayah}:"
        if any(not w.startswith(prefix) for w in word_ids):
            return exclude(
                ExclusionReason.WORDS_OUTSIDE_AYAH, f"word IDs outside Ayah {surah}:{ayah}"
            )
        basmala = basmala_word_offset(surah, ayah)
        if basmala and any(int(w.rsplit(":", 1)[1]) <= basmala for w in word_ids):
            return exclude(ExclusionReason.UNSCORED_WORDS, "mapped onto Basmala words (D-022)")
        if f"{surah}:{ayah}" in UNAVAILABLE_MVP_AYAHS:
            return exclude(
                ExclusionReason.UNSCORED_WORDS, f"Ayah {surah}:{ayah} is unavailable (D-023)"
            )
        mvp = is_mvp_surah(surah)
        if self.scope is Scope.MVP and not mvp:
            return exclude(ExclusionReason.OUTSIDE_SCOPE, f"Surah {surah} is not an MVP Surah")
        passage = self.catalog.passage_for(surah, self.mode)
        if passage is None:
            return exclude(
                ExclusionReason.UNSUPPORTED_PASSAGE,
                f"no {self.mode.value} passage holds Surah {surah}",
            )
        positions = [passage.word_id_to_position.get(w) for w in word_ids]
        if any(p is None for p in positions):
            return exclude(
                ExclusionReason.UNSUPPORTED_PASSAGE, f"words not in {passage.passage_id}"
            )
        ordered = [p for p in positions if p is not None]
        if any(b != a + 1 for a, b in zip(ordered, ordered[1:], strict=False)):
            return exclude(
                ExclusionReason.NON_CONTIGUOUS_WORDS, "word_ids are not consecutive words"
            )
        try:
            target = build_ctc_target(passage, self.inventory, positions=ordered)
        except ValueError as error:  # includes UnsupportedCharacterError and EmptyWordError
            return exclude(ExclusionReason.TARGET_BUILD_FAILED, type(error).__name__)
        info = self.catalog.info(passage.passage_id)
        index = self.catalog.identical_index(passage.passage_id)
        copies: tuple[str, ...] = ()
        outcome = ExpectedOutcome.POSITION
        located = {index.copy_at(p) for p in ordered}
        if len(located) == 1 and None not in located:
            group_index, _ = next(iter(located))  # type: ignore[misc]
            copies = tuple(copy.ayah_id for copy in index.groups[group_index].copies)
            outcome = ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH
        first_after_prefix = bool(basmala) and ordered[0] - 1 in info.optional_prefix_positions
        return ClipInput(
            split=split,
            segment_uid=uid,
            source_line=row["source_line"],
            reciter_id=reciter,
            moshaf_id=row["moshaf_id"],
            segment_index=row["segment_index"],
            surah_number=surah,
            ayah_number=ayah,
            is_mvp=mvp,
            passage_id=passage.passage_id,
            word_ids=tuple(word_ids),
            positions=tuple(ordered),
            start_position=ordered[0],
            end_position=ordered[-1],
            start_word_id=word_ids[0],
            end_word_id=word_ids[-1],
            source_time_s=(float(row["source_time_s"][0]), float(row["source_time_s"][1])),
            duration_s=float(row["duration_s"]),
            inventory_id=self.inventory.inventory_id,
            unit_ids=target.unit_ids,
            unit_positions=target.unit_positions,
            min_frames=target.min_frames,
            timing_discrepancy_s=round(
                abs(
                    (float(row["source_time_s"][1]) - float(row["source_time_s"][0]))
                    - float(row["duration_s"])
                ),
                6,
            ),
            follows_unvoiced_basmala=first_after_prefix,
            identical_copy_ayahs=copies,
            expected_outcome=outcome,
            license_status=row["license_status"],
        )


def _record_hash(record: ClipInput) -> str:
    payload = json.dumps(record.to_json_dict(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_t1_inputs(
    rows: Iterable[Mapping[str, Any]],
    *,
    inventory: LetterInventory = LETTERS_V1,
    scope: Scope = Scope.ALL,
    passage_mode: PassageMode = PassageMode.SURAH,
    quarantined_uids: Iterable[str] = (),
    allocation: Mapping[str, Sequence[int]] = SPLIT_RECITERS,
    catalog: PassageCatalog | None = None,
    keep_records: bool = True,
    on_record: Callable[[ClipInput], None] | None = None,
) -> EvalInputBuild:
    """Turn manifest rows into T1 clip records plus explicit exclusions.

    Output order and the report digest do not depend on input order. With
    ``keep_records=False`` only the report (and exclusions) are kept, for a full
    manifest pass on a small machine; ``on_record`` still sees every record.
    """
    catalog = catalog if catalog is not None else PassageCatalog()
    builder = _T1Builder(
        catalog,
        inventory,
        Scope(scope),
        PassageMode(passage_mode),
        frozenset(quarantined_uids),
        allocation,
    )
    report = EvalInputReport(
        EVAL_INPUTS_VERSION, inventory.inventory_id, Scope(scope), PassageMode(passage_mode)
    )
    records: list[ClipInput] = []
    exclusions: list[Exclusion] = []
    hashes: list[tuple[tuple[Any, ...], str]] = []
    for row in rows:
        report.rows_read += 1
        outcome = builder.build(row)
        if isinstance(outcome, Exclusion):
            exclusions.append(outcome)
            report.excluded[(outcome.split, outcome.reason.value)] += 1
            continue
        report.included[outcome.split] += 1
        if outcome.is_mvp:
            report.included_mvp[outcome.split] += 1
        if outcome.expected_outcome is ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH:
            report.expected_uncertain[outcome.split] += 1
        if outcome.follows_unvoiced_basmala:
            report.follows_unvoiced_basmala[outcome.split] += 1
        if outcome.timing_discrepancy_s > TIMING_DISCREPANCY_TOLERANCE_S:
            report.timing_discrepancy_over_tolerance[outcome.split] += 1
        report.max_timing_discrepancy_s = max(
            report.max_timing_discrepancy_s, outcome.timing_discrepancy_s
        )
        report.reciters[outcome.split].add(outcome.reciter_id)
        report.mushafs[outcome.split].add(outcome.moshaf_id)
        hashes.append((outcome.sort_key, _record_hash(outcome)))
        if on_record is not None:
            on_record(outcome)
        if keep_records:
            records.append(outcome)
    if report.rows_read != report.total_included + report.total_excluded:
        raise EvalInputError("row accounting failed: rows_read != included + excluded")
    digest = hashlib.sha256()
    digest.update(
        f"{EVAL_INPUTS_VERSION}|{inventory.inventory_id}|{scope}|{passage_mode}\n".encode()
    )
    for _, record_hash in sorted(hashes):
        digest.update(record_hash.encode())
    exclusion_lines = sorted(f"{e.split}|{e.segment_uid}|{e.reason.value}" for e in exclusions)
    for line in exclusion_lines:
        digest.update(line.encode("utf-8"))
    report.digest = digest.hexdigest()
    records.sort(key=lambda r: r.sort_key)
    exclusions.sort(key=lambda e: (e.split, e.segment_uid, e.reason.value, e.source_line or -1))
    verify_split_integrity(records, allocation=allocation)
    verify_report_integrity(report, allocation=allocation)
    return EvalInputBuild(tuple(records), tuple(exclusions), report, catalog.infos())


# --------------------------------------------------------------------------- split integrity


def verify_report_integrity(
    report: EvalInputReport, *, allocation: Mapping[str, Sequence[int]] = SPLIT_RECITERS
) -> None:
    """Check the per-split reciter and Mushaf sets of a build, even with records not kept."""
    problems: list[str] = []
    seen_reciters: dict[int, str] = {}
    seen_mushafs: dict[str, str] = {}
    for split in SPLITS:
        extra = report.reciters.get(split, set()) - set(allocation[split])
        if extra:
            problems.append(f"split {split} holds reciters outside its allocation: {sorted(extra)}")
        for reciter in report.reciters.get(split, ()):
            if seen_reciters.setdefault(reciter, split) != split:
                problems.append(f"reciter {reciter} in {seen_reciters[reciter]} and {split}")
        for moshaf in report.mushafs.get(split, ()):
            if seen_mushafs.setdefault(moshaf, split) != split:
                problems.append(f"Mushaf {moshaf} in {seen_mushafs[moshaf]} and {split}")
    if problems:
        raise SplitIntegrityError("; ".join(problems))


def verify_split_integrity(
    records: Iterable[ClipInput],
    *,
    streams: Iterable[StreamSpec] = (),
    off_passage: Iterable[OffPassageInput] = (),
    allocation: Mapping[str, Sequence[int]] = SPLIT_RECITERS,
) -> None:
    """Raise :class:`SplitIntegrityError` on any cross-split leakage."""
    reciter_split = {r: s for s, rs in allocation.items() for r in rs}
    problems: list[str] = []
    uid_split: dict[str, str] = {}
    moshaf_split: dict[str, str] = {}
    reciter_seen: dict[int, str] = {}
    for record in records:
        if reciter_split.get(record.reciter_id) != record.split:
            problems.append(
                f"{record.segment_uid}: reciter {record.reciter_id} not in {record.split}"
            )
        if record.segment_uid in uid_split:
            problems.append(f"{record.segment_uid}: appears more than once")
        uid_split[record.segment_uid] = record.split
        if moshaf_split.setdefault(record.moshaf_id, record.split) != record.split:
            problems.append(f"Mushaf {record.moshaf_id} in two splits")
        if reciter_seen.setdefault(record.reciter_id, record.split) != record.split:
            problems.append(f"reciter {record.reciter_id} in two splits")
        if len(problems) > 50:
            break
    for stream in streams:
        for uid in stream.segment_uids:
            if uid in uid_split and uid_split[uid] != stream.split:
                problems.append(
                    f"stream {stream.variant.value} {stream.split} uses {uid} from {uid_split[uid]}"
                )
        if reciter_split.get(stream.reciter_id) != stream.split:
            problems.append(f"stream reciter {stream.reciter_id} not in {stream.split}")
    for pair in off_passage:
        if uid_split.get(pair.segment_uid, pair.split) != pair.split:
            problems.append(f"T3 {pair.segment_uid}: split mismatch")
        if reciter_split.get(pair.reciter_id) != pair.split:
            problems.append(f"T3 reciter {pair.reciter_id} not in {pair.split}")
    if problems:
        raise SplitIntegrityError("; ".join(problems[:50]))


# --------------------------------------------------------------------------- T2 streams


def _relation(previous: StreamClip | None, start: int) -> tuple[BoundaryRelation, int]:
    if previous is None:
        return BoundaryRelation.FIRST, 0
    if start == previous.end_position + 1:
        return BoundaryRelation.CONTIGUOUS, 0
    if start > previous.end_position + 1:
        return BoundaryRelation.GAP, start - previous.end_position - 1
    if start >= previous.start_position:
        return BoundaryRelation.OVERLAP, 0
    return BoundaryRelation.BACKWARD, 0


def _make_stream(
    variant: StreamVariant,
    head: ClipInput,
    clips: Sequence[ClipInput],
    edited_index: int | None,
    detail: str,
) -> StreamSpec:
    built: list[StreamClip] = []
    for clip in clips:
        previous = built[-1] if built else None
        relation, gap = _relation(previous, clip.start_position)
        built.append(
            StreamClip(clip.segment_uid, clip.start_position, clip.end_position, relation, gap)
        )
    return StreamSpec(
        variant=variant,
        split=head.split,
        reciter_id=head.reciter_id,
        moshaf_id=head.moshaf_id,
        surah_number=head.surah_number,
        passage_id=head.passage_id,
        clips=tuple(built),
        boundary_reference_positions=tuple(c.end_position for c in clips),
        edited_index=edited_index,
        edit_detail=detail,
    )


def group_stream_clips(
    records: Iterable[ClipInput],
) -> dict[tuple[str, int, str, int], list[ClipInput]]:
    """Group T1 records by (split, reciter, Mushaf, Surah), each in recitation order."""
    groups: dict[tuple[str, int, str, int], list[ClipInput]] = defaultdict(list)
    for record in records:
        groups[(record.split, record.reciter_id, record.moshaf_id, record.surah_number)].append(
            record
        )
    for clips in groups.values():
        clips.sort(key=lambda c: (c.start_position, c.end_position, c.segment_index, c.segment_uid))
    return dict(sorted(groups.items(), key=lambda item: (SPLITS.index(item[0][0]), *item[0][1:])))


def build_t2_streams(records: Iterable[ClipInput], *, min_clips: int = 2) -> list[StreamSpec]:
    """Base T2 streams; groups with fewer than ``min_clips`` clips give no stream."""
    streams = []
    for clips in group_stream_clips(records).values():
        if len(clips) >= min_clips:
            streams.append(_make_stream(StreamVariant.BASE, clips[0], clips, None, ""))
    return streams


@dataclass(frozen=True, slots=True)
class VariantSkip:
    """A stream group that could not give one variant, and why."""

    split: str
    reciter_id: int
    moshaf_id: str
    surah_number: int
    variant: StreamVariant
    reason: str


def build_t2_variants(
    records: Iterable[ClipInput], *, seed: int, min_clips: int = 3
) -> tuple[list[StreamSpec], list[VariantSkip]]:
    """T2-skip, T2-sub and T2-restart streams, one of each per eligible group.

    Choices come from ``random.Random(seed)`` advanced in a fixed group order, so
    the same records and seed always give the same streams.

    - T2-skip drops one inner clip (never the first or last).
    - T2-sub replaces one clip by a clip of a *different Ayah of the same Surah*
      from the same reciter and Mushaf (so the same split), excluding the Ayahs
      of the replaced clip and its neighbours. The boundary reference is what was
      actually recited: the substitute's own end position.
    - T2-restart repeats the previous clip after one clip.

    Groups too small, or with no usable substitute, are reported as skips.
    """
    rng = random.Random(seed)
    variants: list[StreamSpec] = []
    skips: list[VariantSkip] = []
    for key, clips in group_stream_clips(records).items():

        def skip(variant: StreamVariant, reason: str, key: tuple[str, int, str, int] = key) -> None:
            skips.append(VariantSkip(*key, variant, reason))

        if len(clips) < min_clips:
            for variant in (StreamVariant.SKIP, StreamVariant.SUBSTITUTE, StreamVariant.RESTART):
                skip(variant, f"fewer than {min_clips} clips")
            continue
        head = clips[0]
        skip_at = rng.randrange(1, len(clips) - 1)
        kept = clips[:skip_at] + clips[skip_at + 1 :]
        variants.append(
            _make_stream(
                StreamVariant.SKIP, head, kept, skip_at, f"dropped {clips[skip_at].segment_uid}"
            )
        )
        sub_at = rng.randrange(1, len(clips))
        neighbours = {clips[sub_at].ayah_number, clips[sub_at - 1].ayah_number}
        if sub_at + 1 < len(clips):
            neighbours.add(clips[sub_at + 1].ayah_number)
        pool = [c for c in clips if c.ayah_number not in neighbours]
        if pool:
            substitute = pool[rng.randrange(len(pool))]
            substituted = list(clips)
            substituted[sub_at] = substitute
            variants.append(
                _make_stream(
                    StreamVariant.SUBSTITUTE,
                    head,
                    substituted,
                    sub_at,
                    f"replaced {clips[sub_at].segment_uid} with {substitute.segment_uid} "
                    f"(Ayah {substitute.ayah_number})",
                )
            )
        else:
            skip(StreamVariant.SUBSTITUTE, "no clip of a non-neighbouring Ayah")
        restart_at = rng.randrange(1, len(clips))
        repeated = clips[: restart_at + 1] + [clips[restart_at - 1]] + clips[restart_at + 1 :]
        variants.append(
            _make_stream(
                StreamVariant.RESTART,
                head,
                repeated,
                restart_at + 1,
                f"repeated {clips[restart_at - 1].segment_uid} after {clips[restart_at].segment_uid}",
            )
        )
    return variants, skips


# --------------------------------------------------------------------------- T3 off-passage


def _contains_run(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    first = needle[0]
    width = len(needle)
    for start in range(len(haystack) - width + 1):
        if haystack[start] == first and tuple(haystack[start : start + width]) == tuple(needle):
            return True
    return False


def build_t3_inputs(
    records: Iterable[ClipInput],
    *,
    catalog: PassageCatalog,
    candidate_surahs: Sequence[int] | None = None,
) -> tuple[list[OffPassageInput], list[OffPassageSkip]]:
    """Pair each MVP clip with a wrong MVP Surah passage that cannot contain it.

    The starting candidate is picked from the ``segment_uid`` hash, then the next
    candidates in order; a candidate is rejected when the clip's matching text
    occurs in it as consecutive words (for example 79:33 inside Surah 80). Clips
    with no safe candidate are reported, not dropped.
    """
    surahs = (
        sorted(candidate_surahs)
        if candidate_surahs is not None
        else sorted(s for s in range(1, 115) if is_mvp_surah(s) and catalog.has_surah(s))
    )
    pairs: list[OffPassageInput] = []
    skips: list[OffPassageSkip] = []
    for record in records:
        if not record.is_mvp:
            skips.append(OffPassageSkip(record.split, record.segment_uid, "not an MVP clip"))
            continue
        true_passage = catalog.surah_passage(record.surah_number)
        clip_norms = [
            true_passage.words[true_passage.word_id_to_position[w]].text_norm
            for w in record.word_ids
        ]
        others = [s for s in surahs if s != record.surah_number]
        if not others:
            skips.append(OffPassageSkip(record.split, record.segment_uid, "no other MVP passage"))
            continue
        offset = int(hashlib.sha256(record.segment_uid.encode("utf-8")).hexdigest(), 16) % len(
            others
        )
        chosen = None
        for step in range(len(others)):
            surah = others[(offset + step) % len(others)]
            passage = catalog.surah_passage(surah)
            if not _contains_run(catalog.norm_sequence(passage.passage_id), clip_norms):
                chosen = passage.passage_id
                break
        if chosen is None:
            skips.append(
                OffPassageSkip(
                    record.split, record.segment_uid, "clip text occurs in every candidate"
                )
            )
            continue
        pairs.append(
            OffPassageInput(
                split=record.split,
                segment_uid=record.segment_uid,
                reciter_id=record.reciter_id,
                true_passage_id=catalog.surah_passage_id(record.surah_number),
                negative_passage_id=chosen,
            )
        )
    return pairs, skips


# --------------------------------------------------------------------------- CLI


def summarise_manifest(
    manifest_path: Path,
    summary_path: Path,
    *,
    quarantine_path: Path | None = None,
    inventory: LetterInventory = LETTERS_V1,
    scope: Scope = Scope.ALL,
    passage_mode: PassageMode = PassageMode.SURAH,
) -> EvalInputReport:
    """Full manifest pass, metadata only, keeping only the report."""
    allocation = load_and_check_allocation(summary_path)
    quarantined = load_quarantined_uids(quarantine_path) if quarantine_path else frozenset()
    build = build_t1_inputs(
        iter_manifest_rows(manifest_path),
        inventory=inventory,
        scope=scope,
        passage_mode=passage_mode,
        quarantined_uids=quarantined,
        allocation=allocation,
        keep_records=False,
    )
    return build.report


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from ml.data.mualem_adapter import DEFAULT_OUTPUT_DIR
    from ml.data.mualem_split import MANIFEST_FILENAME, SUMMARY_FILENAME

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_OUTPUT_DIR / MANIFEST_FILENAME)
    parser.add_argument("--summary", type=Path, default=DEFAULT_OUTPUT_DIR / SUMMARY_FILENAME)
    parser.add_argument("--quarantine", type=Path, default=DEFAULT_OUTPUT_DIR / "quarantine.jsonl")
    parser.add_argument("--scope", choices=[s.value for s in Scope], default=Scope.ALL.value)
    parser.add_argument(
        "--passage-mode", choices=[m.value for m in PassageMode], default=PassageMode.SURAH.value
    )
    parser.add_argument("--output", type=Path, help="write the report JSON here (not under data/)")
    args = parser.parse_args(argv)
    report = summarise_manifest(
        args.manifest,
        args.summary,
        quarantine_path=args.quarantine if args.quarantine.exists() else None,
        scope=Scope(args.scope),
        passage_mode=PassageMode(args.passage_mode),
    )
    text = json.dumps(report.to_json_dict(), ensure_ascii=False, indent=1)
    if args.output:
        if "data" in args.output.resolve().parts:
            raise SystemExit("refusing to write evaluation reports under data/")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
