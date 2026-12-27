"""Annotation tooling for manual word references (E0-3; ``docs/E0_MANUAL_ANNOTATION_PROTOCOL.md``).

Four pieces, all **metadata and label files only**. Nothing here reads, plays or exports audio:

1. ``validate_label_record``: the protocol §6.4 checks on one clip's label record (§9.1 format).
2. ``load_reference_file``: reads a JSON Lines reference file, refuses it if any record fails,
   and returns ``ReferenceTrack`` objects for the scoring-point classifier (E0-1), the flagged
   clips with their reasons, and the file's SHA-256.
3. ``compare_annotators``: the protocol §7.2 agreement measures for one clip pair.
4. ``select_annotation_clips``: the seeded, stratified selection of protocol §4, from S5
   ``ClipInput`` metadata.

**The protocol is not approved yet (A-1 to A-7).** Every value it proposes is therefore a
required argument with no default here: the time resolution and minimum pause (§5.1), the
duration tolerance, the protocol version, the stratum quotas and overlap sizes (§3, §4, §7.1),
the timing-discrepancy cut-off for unreliable clips (S5 §4), the scoring schedule used for
agreement (A-7 / S6 Q1a) and the agreement acceptance levels (A-5). Running the selection on
the real manifest waits for A-1.

``MERGED`` boundaries (§5.2) are stored as ``"merged_with_next": true`` on the earlier word's
interval: the earlier word is merged with the word that follows it (decision A-8, approved
2026-12-26; protocol §9.1).

Access: references of **test** reciters are refused unless the caller's ``ClipAccessGuard`` is
a registered ``FROZEN_TEST`` run (test annotation itself needs G19). Selection takes
validation reciters only.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from statistics import median

from ml.acoustic.eval_inputs import ClipInput
from ml.acoustic.protocol_stats import nearest_rank_percentile
from ml.acoustic.run_guard import ClipAccessGuard
from ml.acoustic.scoring_points import (
    PAUSE_LABEL,
    ReferenceInterval,
    ReferenceTrack,
    ScheduleSpec,
)
from ml.data.mualem_split import RECITER_SPLIT
from ml.data.quran_passages import AssembledPassage
from ml.tracking.identical_ayahs import IdenticalAyahIndex, build_identical_ayah_index

CLIP_FLAGS = frozenset({"TEXT_MISMATCH", "REPEAT_IN_CLIP", "UNCLEAR_AUDIO", "CUT_WORD"})
HEADLINE_EXCLUDING_FLAGS = frozenset({"TEXT_MISMATCH", "UNCLEAR_AUDIO", "CUT_WORD"})
SMALL_LETTERS = frozenset("\u06e5\u06e6\u06e7\u06e8")  # ۥ ۦ ۧ ۨ: absent from the E0 vocabulary
_RECORD_KEYS = frozenset(
    {
        "segment_uid",
        "reciter_id",
        "duration_s",
        "intervals",
        "flags",
        "annotator",
        "reviewed_by",
        "protocol_version",
    }
)
_INTERVAL_KEYS = frozenset({"start", "end", "label", "merged_with_next"})
_PSEUDONYM = re.compile(r"^(ANN-\d+|ADJ)$")
_WORD_ID = re.compile(r"^\d{1,3}:\d{1,3}:\d{1,3}$")


class AnnotationError(ValueError):
    """A reference file or selection request that can't be accepted."""


@dataclass(frozen=True, slots=True)
class AnnotationRules:
    """Protocol values awaiting approval (A-1); passed explicitly, never defaulted."""

    protocol_version: str
    resolution_ms: int  # proposed: 10
    min_inner_pause_ms: int  # proposed: 150
    duration_tolerance_ms: int  # label duration vs. the clip's metadata duration

    def __post_init__(self) -> None:
        if not self.protocol_version:
            raise AnnotationError("protocol_version is required")
        for name in ("resolution_ms", "min_inner_pause_ms"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise AnnotationError(f"{name} must be a positive integer")
        if not isinstance(self.duration_tolerance_ms, int) or self.duration_tolerance_ms < 0:
            raise AnnotationError("duration_tolerance_ms must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class ExpectedClip:
    """What a clip's labels must match: its ID, reciter, word range and metadata duration."""

    segment_uid: str
    reciter_id: int | str
    word_ids: tuple[str, ...]
    duration_s: float

    @classmethod
    def from_clip_input(cls, clip: ClipInput) -> ExpectedClip:
        return cls(clip.segment_uid, clip.reciter_id, tuple(clip.word_ids), clip.duration_s)


# -- 1. validation -----------------------------------------------------------------------------


def _to_ms(value: object, rules: AnnotationRules, what: str, issues: list[str]) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        issues.append(f"{what} must be a number of seconds")
        return None
    ms = round(float(value) * 1000)
    if abs(float(value) * 1000 - ms) > 1e-6 * max(1.0, abs(ms)) + 1e-6:
        issues.append(f"{what} is finer than 1 ms")
        return None
    if ms % rules.resolution_ms:
        issues.append(f"{what} is not on the {rules.resolution_ms} ms grid")
    return ms


def validate_label_record(
    record: Mapping[str, object], expected: ExpectedClip, rules: AnnotationRules
) -> list[str]:
    """Return every §6.4 problem with one label record (empty list: the record passes)."""
    issues: list[str] = []
    extra = set(record) - _RECORD_KEYS
    if extra:
        issues.append(f"unexpected fields {sorted(extra)}: records hold IDs, times and flags only")
    if record.get("segment_uid") != expected.segment_uid:
        issues.append("segment_uid does not match the selected clip")
    if record.get("reciter_id") != expected.reciter_id:
        issues.append("reciter_id does not match the selected clip")
    if record.get("protocol_version") != rules.protocol_version:
        issues.append(f"protocol_version must be {rules.protocol_version!r}")
    annotator = record.get("annotator")
    if not isinstance(annotator, str) or not _PSEUDONYM.match(annotator):
        issues.append("annotator must be a role pseudonym (ANN-n or ADJ), never a name")
    reviewer = record.get("reviewed_by")
    if reviewer is not None and (not isinstance(reviewer, str) or not _PSEUDONYM.match(reviewer)):
        issues.append("reviewed_by must be null or a role pseudonym (ANN-n or ADJ)")

    flags = record.get("flags")
    if not isinstance(flags, list) or any(f not in CLIP_FLAGS for f in flags):
        issues.append(f"flags must be a list drawn from {sorted(CLIP_FLAGS)}")
        flags = []
    if len(set(flags)) != len(flags):
        issues.append("flags must not repeat")

    duration_ms = _to_ms(record.get("duration_s"), rules, "duration_s", issues)
    if duration_ms is not None:
        if duration_ms <= 0:
            issues.append("duration_s must be positive")
        elif abs(duration_ms - expected.duration_s * 1000) > rules.duration_tolerance_ms:
            issues.append("duration_s differs from the clip's metadata duration beyond tolerance")

    intervals = record.get("intervals")
    if not isinstance(intervals, list) or not intervals:
        issues.append("intervals must be a non-empty list")
        return issues

    allowed = set(expected.word_ids)
    cursor = 0
    words: list[str] = []
    labels: list[str] = []
    for n, item in enumerate(intervals):
        where = f"interval {n}"
        if not isinstance(item, Mapping) or set(item) - _INTERVAL_KEYS:
            issues.append(f"{where}: must have start, end, label (and optional merged_with_next)")
            continue
        label = item.get("label")
        if label != PAUSE_LABEL and label not in allowed:
            issues.append(f"{where}: label must be a word ID of this clip or {PAUSE_LABEL}")
        merged = item.get("merged_with_next", False)
        if not isinstance(merged, bool):
            issues.append(f"{where}: merged_with_next must be true or false")
        elif merged and (label == PAUSE_LABEL or n == len(intervals) - 1):
            issues.append(f"{where}: MERGED marks a boundary between two words")
        start = _to_ms(item.get("start"), rules, f"{where} start", issues)
        end = _to_ms(item.get("end"), rules, f"{where} end", issues)
        if start is None or end is None:
            continue
        if start != cursor:
            issues.append(f"{where}: starts at {start} ms; expected {cursor} ms (gap or overlap)")
        if end <= start:
            issues.append(f"{where}: must have positive length")
        if duration_ms is not None and end > duration_ms:
            issues.append(f"{where}: extends beyond the clip duration")
        if label == PAUSE_LABEL and 0 < n < len(intervals) - 1:
            if end - start < rules.min_inner_pause_ms:
                issues.append(
                    f"{where}: a PAUSE between words must last >= " f"{rules.min_inner_pause_ms} ms"
                )
        if label == PAUSE_LABEL and labels and labels[-1] == PAUSE_LABEL:
            issues.append(f"{where}: two PAUSE intervals in a row")
        if isinstance(label, str):
            labels.append(label)
            if label != PAUSE_LABEL:
                words.append(label)
        cursor = end
    if duration_ms is not None and cursor != duration_ms:
        issues.append("intervals must cover the clip from 0 to its duration without gaps")

    if not set(flags) & {"TEXT_MISMATCH", "CUT_WORD"}:
        if "REPEAT_IN_CLIP" in flags:
            firsts = list(dict.fromkeys(words))
            if firsts != list(expected.word_ids):
                issues.append("every voiced word must appear, first occurrences in order")
        elif words != list(expected.word_ids):
            issues.append("every voiced word must appear exactly once, in order")
    return issues


# -- 2. loading --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnnotationSet:
    """A checked reference file: tracks usable for the headline, and the flagged clips."""

    file_sha256: str
    protocol_version: str
    references: Mapping[str, ReferenceTrack]  # usable for scoring
    flagged: Mapping[str, tuple[str, ...]]  # excluded from the headline, with reasons
    repeat_in_clip: frozenset[str]  # scored, but reported (protocol §5.5)
    merged_boundaries: Mapping[str, tuple[int, ...]]  # boundary times (ms) flagged MERGED


def _track(record: Mapping[str, object]) -> tuple[ReferenceTrack, tuple[int, ...]]:
    intervals = []
    merged = []
    for item in record["intervals"]:  # type: ignore[union-attr]
        start = round(float(item["start"]) * 1000)
        end = round(float(item["end"]) * 1000)
        intervals.append(ReferenceInterval(start, end, item["label"]))
        if item.get("merged_with_next", False):
            merged.append(end)
    duration = round(float(record["duration_s"]) * 1000)  # type: ignore[arg-type]
    return ReferenceTrack(str(record["segment_uid"]), duration, tuple(intervals)), tuple(merged)


def load_reference_file(
    path: Path,
    expected: Mapping[str, ExpectedClip],
    *,
    rules: AnnotationRules,
    guard: ClipAccessGuard,
) -> AnnotationSet:
    """Read and check a JSON Lines reference file. Any problem refuses the whole file."""
    raw = Path(path).read_bytes()
    problems: list[str] = []
    seen: set[str] = set()
    references: dict[str, ReferenceTrack] = {}
    flagged: dict[str, tuple[str, ...]] = {}
    repeats: set[str] = set()
    merged: dict[str, tuple[int, ...]] = {}
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"line {line_no}: not JSON ({exc.msg})")
            continue
        if not isinstance(record, dict):
            problems.append(f"line {line_no}: a record must be a JSON object")
            continue
        uid = record.get("segment_uid")
        if not isinstance(uid, str) or uid not in expected:
            problems.append(f"line {line_no}: segment_uid is not a selected clip")
            continue
        if uid in seen:
            problems.append(f"line {line_no}: {uid} appears twice")
            continue
        seen.add(uid)
        guard.check(expected[uid].reciter_id)
        issues = validate_label_record(record, expected[uid], rules)
        if issues:
            problems.extend(f"line {line_no} ({uid}): {issue}" for issue in issues)
            continue
        flags = tuple(record["flags"])
        excluding = tuple(f for f in flags if f in HEADLINE_EXCLUDING_FLAGS)
        if excluding:
            flagged[uid] = excluding
            continue
        if "REPEAT_IN_CLIP" in flags:
            repeats.add(uid)
        references[uid], merged[uid] = _track(record)
    missing = sorted(set(expected) - seen)
    if missing:
        problems.append(f"{len(missing)} selected clip(s) have no record: {missing[:5]}")
    if problems:
        raise AnnotationError("reference file refused:\n" + "\n".join(problems))
    return AnnotationSet(
        file_sha256=hashlib.sha256(raw).hexdigest(),
        protocol_version=rules.protocol_version,
        references=references,
        flagged=flagged,
        repeat_in_clip=frozenset(repeats),
        merged_boundaries=merged,
    )


# -- 3. agreement ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Agreement:
    clip_id: str
    points: int
    points_agreeing: int
    boundary_diffs_ms: tuple[int, ...]  # all matching word boundaries
    boundary_diffs_unmerged_ms: tuple[int, ...]  # excluding MERGED boundaries
    pauses_a: int
    pauses_both: int  # A's inner pauses overlapped by one of B's inner pauses
    flags_equal: bool

    @property
    def point_agreement(self) -> float | None:
        return self.points_agreeing / self.points if self.points else None

    @staticmethod
    def boundary_summary(diffs: Sequence[int]) -> dict[str, float] | None:
        """Median, nearest-rank p90 and max of absolute boundary differences (ms)."""
        if not diffs:
            return None
        return {
            "median": float(median(diffs)),
            "p90_nearest_rank": nearest_rank_percentile(list(diffs), 90),
            "max": float(max(diffs)),
        }


def _boundaries(track: ReferenceTrack) -> dict[tuple[str, str], int]:
    """Word start and end times, keyed by (word ID, 'start'|'end'); first occurrence only."""
    out: dict[tuple[str, str], int] = {}
    for i in track.intervals:
        if i.label == PAUSE_LABEL:
            continue
        out.setdefault((i.label, "start"), i.start_ms)
        out.setdefault((i.label, "end"), i.end_ms)
    return out


def _inner_pauses(track: ReferenceTrack) -> list[ReferenceInterval]:
    return [i for i in track.intervals[1:-1] if i.label == PAUSE_LABEL]


def compare_annotators(
    a: ReferenceTrack,
    b: ReferenceTrack,
    *,
    schedule: ScheduleSpec,
    flags_a: Sequence[str],
    flags_b: Sequence[str],
    merged_a: Sequence[int] = (),
    merged_b: Sequence[int] = (),
) -> Agreement:
    """Protocol §7.2 measures for one clip. Scoring times come from ``schedule`` on track A."""
    if a.clip_id != b.clip_id:
        raise AnnotationError("both tracks must describe the same clip")
    times = [t for t in schedule.times_ms(a) if t < b.duration_ms]
    agreeing = sum(1 for t in times if a.label_at(t) == b.label_at(t))
    ba, bb = _boundaries(a), _boundaries(b)
    merged = set(merged_a) | set(merged_b)
    diffs, unmerged = [], []
    for key in sorted(set(ba) & set(bb)):
        d = abs(ba[key] - bb[key])
        diffs.append(d)
        if ba[key] not in merged and bb[key] not in merged:
            unmerged.append(d)
    pa, pb = _inner_pauses(a), _inner_pauses(b)
    both = sum(1 for p in pa if any(q.start_ms < p.end_ms and p.start_ms < q.end_ms for q in pb))
    return Agreement(
        a.clip_id,
        len(times),
        agreeing,
        tuple(diffs),
        tuple(unmerged),
        len(pa),
        both,
        set(flags_a) == set(flags_b),
    )


def agreement_meets(
    agreements: Sequence[Agreement], *, min_point_agreement: float, max_median_boundary_ms: float
) -> dict[str, object]:
    """Pooled check against acceptance levels the user sets (A-5); none are assumed here."""
    points = sum(a.points for a in agreements)
    agreeing = sum(a.points_agreeing for a in agreements)
    diffs = [d for a in agreements for d in a.boundary_diffs_ms]
    pooled = agreeing / points if points else None
    med = float(median(diffs)) if diffs else None
    return {
        "points": points,
        "point_agreement": pooled,
        "median_boundary_ms": med,
        "meets_point_level": pooled is not None and pooled >= min_point_agreement,
        "meets_boundary_level": med is not None and med <= max_median_boundary_ms,
    }


# -- 4. selection ------------------------------------------------------------------------------


class Stratum(StrEnum):
    IDENTICAL_AYAH = "IDENTICAL_AYAH"
    FOLLOWS_UNVOICED_BASMALA = "FOLLOWS_UNVOICED_BASMALA"
    REPEATED_END_WORD = "REPEATED_END_WORD"
    SMALL_LETTER = "SMALL_LETTER"
    DURATION_SHORT = "DURATION_SHORT"
    DURATION_MEDIUM = "DURATION_MEDIUM"
    DURATION_LONG = "DURATION_LONG"


_STRATUM_ORDER = tuple(Stratum)
_DURATION_STRATA = (Stratum.DURATION_SHORT, Stratum.DURATION_MEDIUM, Stratum.DURATION_LONG)


@dataclass(frozen=True, slots=True)
class SelectionQuotas:
    """Per-reciter clip counts per stratum and the overlap subset sizes (protocol §4, §7.1)."""

    per_stratum: Mapping[Stratum, int]
    overlap_identical: int
    overlap_other: int

    def __post_init__(self) -> None:
        if set(self.per_stratum) != set(Stratum):
            raise AnnotationError("give a quota for every stratum (0 is allowed)")
        if any(not isinstance(n, int) or n < 0 for n in self.per_stratum.values()):
            raise AnnotationError("quotas must be non-negative integers")
        if self.overlap_identical < 0 or self.overlap_other < 0:
            raise AnnotationError("overlap sizes must be non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "per_stratum": {s.value: self.per_stratum[s] for s in _STRATUM_ORDER},
            "overlap_identical": self.overlap_identical,
            "overlap_other": self.overlap_other,
        }


@dataclass(frozen=True, slots=True)
class SelectedClip:
    segment_uid: str
    reciter_id: int
    stratum: Stratum
    overlap: bool  # also labelled by the second annotator


@dataclass(frozen=True, slots=True)
class SelectionManifest:
    seed: int
    manifest_sha256: str
    approval_ref: str
    quotas: Mapping[str, object]
    max_timing_discrepancy_s: float
    clips: tuple[SelectedClip, ...]
    shortfalls: Mapping[str, int]  # "reciter/stratum" -> clips missing from the quota
    skipped: Mapping[str, int] = field(default_factory=dict)  # reason -> count

    def to_json_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "manifest_sha256": self.manifest_sha256,
            "approval_ref": self.approval_ref,
            "quotas": self.quotas,
            "max_timing_discrepancy_s": self.max_timing_discrepancy_s,
            "clips": [
                {
                    "segment_uid": c.segment_uid,
                    "reciter_id": c.reciter_id,
                    "stratum": c.stratum.value,
                    "overlap": c.overlap,
                }
                for c in self.clips
            ],
            "shortfalls": dict(self.shortfalls),
            "skipped": dict(self.skipped),
        }

    @property
    def digest(self) -> str:
        canonical = json.dumps(self.to_json_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _stratum_of(
    clip: ClipInput,
    words: Mapping[str, object],
    norm_counts: Mapping[str, int],
    identical: IdenticalAyahIndex,
) -> Stratum | None:
    located = {identical.copy_at(words[w].passage_word_index) for w in clip.word_ids}  # type: ignore[attr-defined]
    if len(located) == 1 and None not in located:  # whole clip inside one Juz 30 copy
        return Stratum.IDENTICAL_AYAH
    if clip.follows_unvoiced_basmala:
        return Stratum.FOLLOWS_UNVOICED_BASMALA
    end = words[clip.end_word_id]
    if norm_counts[end.text_norm] > 1:  # type: ignore[attr-defined]
        return Stratum.REPEATED_END_WORD
    if any(set(words[w].display_text) & SMALL_LETTERS for w in clip.word_ids):  # type: ignore[attr-defined]
        return Stratum.SMALL_LETTER
    return None


def _tertile(value: float, cuts: tuple[float, float]) -> Stratum:
    if value <= cuts[0]:
        return Stratum.DURATION_SHORT
    if value <= cuts[1]:
        return Stratum.DURATION_MEDIUM
    return Stratum.DURATION_LONG


def select_annotation_clips(
    clips: Sequence[ClipInput],
    juz30: AssembledPassage,
    *,
    quotas: SelectionQuotas,
    seed: int,
    manifest_sha256: str,
    max_timing_discrepancy_s: float,
    approval_ref: str,
) -> SelectionManifest:
    """Seeded, stratified selection from metadata only (protocol §4). Validation reciters only.

    Strata are disjoint, in protocol order. Short strata are recorded as shortfalls, never
    filled from another stratum. Duration tertiles are cut per reciter over the clips left after
    the first four strata. Identical-Ayah membership uses the Juz 30 passage, so all six
    ``D-027`` pairs count whatever passage mode the S5 inputs were built in.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise AnnotationError("seed must be an integer")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest_sha256 or ""):
        raise AnnotationError("manifest_sha256 must be a SHA-256")
    if not approval_ref or not approval_ref.strip():
        raise AnnotationError("approval_ref is required (the approval the selection rests on)")
    if max_timing_discrepancy_s < 0:
        raise AnnotationError("max_timing_discrepancy_s must be >= 0")
    words = {w.word_id: w for w in juz30.words}
    identical = build_identical_ayah_index(juz30)
    norm_counts: dict[str, int] = {}
    for w in juz30.words:
        norm_counts[w.text_norm] = norm_counts.get(w.text_norm, 0) + 1

    skipped: dict[str, int] = {}
    by_reciter: dict[int, list[ClipInput]] = {}
    for clip in sorted(clips, key=lambda c: c.sort_key):
        if RECITER_SPLIT.get(clip.reciter_id) != "validation" or clip.split != "validation":
            raise AnnotationError(
                f"clip {clip.segment_uid}: only validation reciters are selected (test needs G19)"
            )
        if clip.timing_discrepancy_s > max_timing_discrepancy_s:
            skipped["unreliable_timestamps"] = skipped.get("unreliable_timestamps", 0) + 1
            continue
        if any(w not in words for w in clip.word_ids):
            skipped["outside_juz30"] = skipped.get("outside_juz30", 0) + 1
            continue
        by_reciter.setdefault(clip.reciter_id, []).append(clip)

    selected: list[SelectedClip] = []
    shortfalls: dict[str, int] = {}
    for reciter in sorted(by_reciter):
        pools: dict[Stratum, list[ClipInput]] = {s: [] for s in Stratum}
        rest: list[ClipInput] = []
        for clip in by_reciter[reciter]:
            stratum = _stratum_of(clip, words, norm_counts, identical)
            (pools[stratum] if stratum else rest).append(clip)
        if rest:
            durations = sorted(c.duration_s for c in rest)
            n = len(durations)
            cuts = (durations[(n - 1) // 3], durations[(2 * (n - 1)) // 3])
            for clip in rest:
                pools[_tertile(clip.duration_s, cuts)].append(clip)
        chosen: list[SelectedClip] = []
        for stratum in _STRATUM_ORDER:
            quota = quotas.per_stratum[stratum]
            pool = pools[stratum]
            rng = random.Random(f"{seed}:{reciter}:{stratum.value}")
            picks = rng.sample(pool, min(quota, len(pool)))
            if len(picks) < quota:
                shortfalls[f"{reciter}/{stratum.value}"] = quota - len(picks)
            picks.sort(key=lambda c: c.sort_key)
            chosen.extend(SelectedClip(c.segment_uid, reciter, stratum, False) for c in picks)
        rng = random.Random(f"{seed}:{reciter}:overlap")
        same = [c for c in chosen if c.stratum is Stratum.IDENTICAL_AYAH]
        other = [c for c in chosen if c.stratum is not Stratum.IDENTICAL_AYAH]
        overlap = {
            c.segment_uid for c in rng.sample(same, min(quotas.overlap_identical, len(same)))
        }
        overlap |= {c.segment_uid for c in rng.sample(other, min(quotas.overlap_other, len(other)))}
        selected.extend(
            SelectedClip(c.segment_uid, c.reciter_id, c.stratum, c.segment_uid in overlap)
            for c in chosen
        )
    return SelectionManifest(
        seed=seed,
        manifest_sha256=manifest_sha256,
        approval_ref=approval_ref.strip(),
        quotas=quotas.to_dict(),
        max_timing_discrepancy_s=max_timing_discrepancy_s,
        clips=tuple(selected),
        shortfalls=shortfalls,
        skipped=skipped,
    )


def write_selection_manifest(selection: SelectionManifest, path: Path) -> str:
    """Write the selection (no audio) as JSON; refuses to overwrite. Returns its digest."""
    path = Path(path)
    if path.exists():
        raise AnnotationError(f"{path} exists; a selection is never rewritten after listening")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**selection.to_json_dict(), "digest": selection.digest}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return selection.digest
