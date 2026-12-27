"""Text-only adapter from Muaalem Annotated v3 segment rows to Noor-Al-Mushaf word IDs.

The adapter maps the dataset's per-clip Ayah/word spans onto the frozen Phase 1 Quran word
corpus (``surah:ayah:word`` IDs) and quarantines every row it cannot map exactly. It never
reads, decodes or copies audio; audio is referenced only by dataset, revision, Mushaf and
segment index. Canonical Quran text always comes from the frozen Tanzil corpus; dataset text is
used only to verify a span.

Approved rules (``docs/DECISIONS.md``):

* ``D-017``: for Ayah 1 of every Surah except 1 and 9, add 4 (the Basmala words Tanzil places
  at the start of that Ayah) to the dataset's ``uthmani`` word offsets.
* ``D-018``: strip leading and trailing whitespace from the dataset text before comparing it,
  exactly, with the Tanzil ``display_text`` words joined by single spaces.
* ``D-019``: quarantine rows that fail validation, with a saved reason; never correct them.
* ``D-020``: accept single-Ayah spans only; two-Ayah spans are quarantined pending separate
  validation (see :func:`verify_two_ayah_span`), and spans of three or more Ayahs are excluded.

Licensing: the dataset is NOT approved for commercial training (``docs/DATASETS.md``). Every
record carries ``license_status = "NOT_APPROVED"``.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from ml.data.quran_passages import AssembledPassage, get_position_by_word_id
from ml.data.quran_words import PROJECT_ROOT, WordRecord, build_quran_word_corpus

DATASET_ID = "obadx/muaalem-annotated-v3"
DATASET_REVISION = "8e3fe50ec5efcc4beab054acdbd0178bc690c246"
LICENSE_STATUS = "NOT_APPROVED"

BASMALA_WORD_COUNT = 4
SURAHS_WITHOUT_BASMALA_PREFIX: frozenset[int] = frozenset({1, 9})

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "muaalem"

REQUIRED_FIELDS: tuple[str, ...] = (
    "segment_index",
    "moshaf_id",
    "reciter_id",
    "duration_seconds",
    "timestamp_seconds",
    "uthmani",
    "has_quran",
    "has_istiaatha",
    "has_bismillah",
    "has_sadaka",
    "start_span",
    "end_span",
)

QuarantineReason = Literal[
    "malformed_row",
    "span_missing",
    "span_unexpected",
    "cross_surah_span",
    "unknown_ayah",
    "word_offset_out_of_range",
    "text_mismatch",
    "two_ayah_pending_validation",
    "multi_ayah_unsupported",
]

AyahWordIndex = Mapping[tuple[int, int], tuple[WordRecord, ...]]


@dataclass(frozen=True, slots=True)
class SpanEndpoint:
    """One end of a dataset span: Surah, Ayah and 0-based Uthmani word offset."""

    surah: int
    ayah: int
    uthmani: int
    imlaey: int


@dataclass(frozen=True, slots=True)
class AudioReference:
    """Pointer to a clip in the external dataset. The audio itself is never copied."""

    dataset_id: str
    dataset_revision: str
    moshaf_id: str
    segment_index: str


@dataclass(frozen=True, slots=True)
class SegmentAnnotations:
    """Dataset annotations kept apart from canonical text. ``asr_transcript`` is model output."""

    dataset_uthmani: str
    phonemes: str | None
    sifat: tuple[Mapping[str, Any], ...]
    asr_transcript: str | None
    match_ratio: float | None


@dataclass(frozen=True, slots=True)
class NoorSegmentRecord:
    """A dataset clip mapped onto canonical Quran word IDs (or marked non-Quran)."""

    segment_uid: str
    audio_ref: AudioReference
    reciter_id: int
    moshaf_id: str
    segment_kind: Literal["quran", "non_quran"]
    non_quran_flags: Mapping[str, bool]
    surah_number: int | None
    ayah_number: int | None
    start_word_id: str | None
    end_word_id: str | None
    word_ids: tuple[str, ...]
    basmala_offset: int
    source_time_s: tuple[float, float]
    duration_s: float
    text_verification: Literal["exact_match", "not_applicable"]
    annotations: SegmentAnnotations
    license_status: str = LICENSE_STATUS
    word_timing: None = None


@dataclass(frozen=True, slots=True)
class QuarantineRecord:
    """A row that could not be mapped exactly, with the reason it was set aside."""

    segment_uid: str
    moshaf_id: str | None
    segment_index: str | None
    reason: QuarantineReason
    detail: str


@dataclass(slots=True)
class AdapterResult:
    """Accepted records, quarantined rows and per-outcome counts."""

    records: list[NoorSegmentRecord] = field(default_factory=list)
    quarantined: list[QuarantineRecord] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)


class MalformedRowError(ValueError):
    """Raised when a dataset row lacks a required field or has the wrong type."""


@lru_cache(maxsize=1)
def get_ayah_word_index() -> AyahWordIndex:
    """Return the frozen Phase 1 words grouped by ``(surah, ayah)``, built once per process."""
    _, words = build_quran_word_corpus()
    grouped: dict[tuple[int, int], list[WordRecord]] = {}
    for word in words:
        grouped.setdefault((word.surah_number, word.ayah_number), []).append(word)
    return MappingProxyType({key: tuple(value) for key, value in grouped.items()})


def basmala_word_offset(surah_number: int, ayah_number: int) -> int:
    """Return the word offset to add to dataset offsets for this Ayah (``D-017``)."""
    if ayah_number == 1 and surah_number not in SURAHS_WITHOUT_BASMALA_PREFIX:
        return BASMALA_WORD_COUNT
    return 0


def make_segment_uid(moshaf_id: str, segment_index: str, revision: str = DATASET_REVISION) -> str:
    """Return the stable identifier ``dataset@revision:moshaf_id:segment_index``."""
    return f"{DATASET_ID}@{revision}:{moshaf_id}:{segment_index}"


def _require(row: Mapping[str, Any], name: str, expected: type | tuple[type, ...]) -> Any:
    if name not in row:
        raise MalformedRowError(f"missing field {name!r}")
    value = row[name]
    if isinstance(value, bool) and expected in (int, float, (int, float)):
        raise MalformedRowError(f"field {name!r} must be numeric, got bool")
    if not isinstance(value, expected):
        raise MalformedRowError(f"field {name!r} has type {type(value).__name__}")
    return value


def _parse_endpoint(raw: Any, name: str) -> SpanEndpoint | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise MalformedRowError(f"field {name!r} must be an object or null")
    values = {}
    for key in ("sura_idx", "aya_idx", "uthmani", "imlaey"):
        value = raw.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise MalformedRowError(f"field {name}.{key} must be an integer")
        values[key] = value
    return SpanEndpoint(
        surah=values["sura_idx"],
        ayah=values["aya_idx"],
        uthmani=values["uthmani"],
        imlaey=values["imlaey"],
    )


def _covered_words(
    ayah_words: AyahWordIndex, surah: int, ayah: int, start: int, end: int | None
) -> tuple[WordRecord, ...] | str:
    """Return the Tanzil words for dataset offsets ``[start, end)`` or a failure reason."""
    words = ayah_words.get((surah, ayah))
    if words is None:
        return "unknown_ayah"
    offset = basmala_word_offset(surah, ayah)
    available = len(words) - offset
    stop = available if end is None else end
    if not 0 <= start < stop <= available:
        return "word_offset_out_of_range"
    return words[start + offset : stop + offset]


def _join_display(words: Iterable[WordRecord]) -> str:
    return " ".join(word.display_text for word in words)


def _texts_match(dataset_text: str, words: Iterable[WordRecord]) -> bool:
    """Exact comparison after stripping surrounding whitespace from the dataset text (``D-018``)."""
    return dataset_text.strip() == _join_display(words)


def _annotations(row: Mapping[str, Any], uthmani: str) -> SegmentAnnotations:
    transcript = row.get("tarteel_transcript")
    if isinstance(transcript, list):
        transcript = " ".join(str(part) for part in transcript) if transcript else None
    sifat = row.get("sifat") or []
    match_ratio = row.get("match_ratio")
    return SegmentAnnotations(
        dataset_uthmani=uthmani,
        phonemes=row.get("phonemes"),
        sifat=tuple(dict(item) for item in sifat),
        asr_transcript=transcript if isinstance(transcript, str) else None,
        match_ratio=float(match_ratio) if isinstance(match_ratio, (int, float)) else None,
    )


def adapt_segment_row(
    row: Mapping[str, Any],
    *,
    ayah_words: AyahWordIndex | None = None,
    revision: str = DATASET_REVISION,
) -> NoorSegmentRecord | QuarantineRecord:
    """Map one dataset row (audio column ignored) to a record, or quarantine it."""
    moshaf_id = row.get("moshaf_id") if isinstance(row.get("moshaf_id"), str) else None
    segment_index = row.get("segment_index") if isinstance(row.get("segment_index"), str) else None
    uid = make_segment_uid(moshaf_id or "?", segment_index or "?", revision)

    def quarantine(reason: QuarantineReason, detail: str) -> QuarantineRecord:
        return QuarantineRecord(uid, moshaf_id, segment_index, reason, detail)

    try:
        for name in REQUIRED_FIELDS:
            if name not in row:
                raise MalformedRowError(f"missing field {name!r}")
        segment_index = _require(row, "segment_index", str)
        moshaf_id = _require(row, "moshaf_id", str)
        reciter_id = _require(row, "reciter_id", int)
        duration = float(_require(row, "duration_seconds", (int, float)))
        timestamps = _require(row, "timestamp_seconds", list)
        if len(timestamps) != 2 or not all(
            isinstance(t, (int, float)) and not isinstance(t, bool) for t in timestamps
        ):
            raise MalformedRowError("field 'timestamp_seconds' must be [start, end]")
        uthmani = _require(row, "uthmani", str)
        flags = {name: _require(row, name, bool) for name in ("has_quran", "has_istiaatha")}
        flags.update({name: _require(row, name, bool) for name in ("has_bismillah", "has_sadaka")})
        start = _parse_endpoint(row["start_span"], "start_span")
        end = _parse_endpoint(row["end_span"], "end_span")
    except MalformedRowError as exc:
        return quarantine("malformed_row", str(exc))

    common = {
        "segment_uid": uid,
        "audio_ref": AudioReference(DATASET_ID, revision, moshaf_id, segment_index),
        "reciter_id": reciter_id,
        "moshaf_id": moshaf_id,
        "non_quran_flags": MappingProxyType(
            {
                "istiaatha": flags["has_istiaatha"],
                "bismillah": flags["has_bismillah"],
                "sadaka": flags["has_sadaka"],
            }
        ),
        "source_time_s": (float(timestamps[0]), float(timestamps[1])),
        "duration_s": duration,
        "annotations": _annotations(row, uthmani),
    }

    if not flags["has_quran"]:
        if start is not None or end is not None:
            return quarantine("span_unexpected", "has_quran is false but a span is present")
        return NoorSegmentRecord(
            segment_kind="non_quran",
            surah_number=None,
            ayah_number=None,
            start_word_id=None,
            end_word_id=None,
            word_ids=(),
            basmala_offset=0,
            text_verification="not_applicable",
            **common,
        )

    if start is None or end is None:
        return quarantine("span_missing", "has_quran is true but start_span/end_span is null")
    if start.surah != end.surah:
        return quarantine(
            "cross_surah_span", f"span {start.surah}:{start.ayah} -> {end.surah}:{end.ayah}"
        )
    words_index = get_ayah_word_index() if ayah_words is None else ayah_words
    span_label = (
        f"{start.surah}:{start.ayah}[{start.uthmani}] -> {end.surah}:{end.ayah}[{end.uthmani}]"
    )
    if end.ayah == start.ayah + 1:
        return quarantine("two_ayah_pending_validation", f"two-Ayah span {span_label} (D-020)")
    if end.ayah != start.ayah:
        return quarantine("multi_ayah_unsupported", f"span {span_label} (D-020)")

    covered = _covered_words(words_index, start.surah, start.ayah, start.uthmani, end.uthmani)
    if covered == "unknown_ayah":
        return quarantine("unknown_ayah", f"Ayah {start.surah}:{start.ayah} not in Tanzil corpus")
    if covered == "word_offset_out_of_range":
        words = words_index[(start.surah, start.ayah)]
        offset = basmala_word_offset(start.surah, start.ayah)
        return quarantine(
            "word_offset_out_of_range",
            f"span {span_label}; Ayah has {len(words) - offset} words after Basmala offset {offset}",
        )
    assert not isinstance(covered, str)
    if not _texts_match(uthmani, covered):
        return quarantine(
            "text_mismatch",
            f"span {span_label}; dataset {uthmani.strip()!r} != Tanzil {_join_display(covered)!r}",
        )
    return NoorSegmentRecord(
        segment_kind="quran",
        surah_number=start.surah,
        ayah_number=start.ayah,
        start_word_id=covered[0].word_id,
        end_word_id=covered[-1].word_id,
        word_ids=tuple(word.word_id for word in covered),
        basmala_offset=basmala_word_offset(start.surah, start.ayah),
        text_verification="exact_match",
        **common,
    )


def verify_two_ayah_span(
    row: Mapping[str, Any], *, ayah_words: AyahWordIndex | None = None
) -> tuple[bool, tuple[str, ...], str]:
    """Check a two-Ayah span against Tanzil for investigation only (``D-020``).

    Returns ``(matches, word_ids, detail)``. The adapter still quarantines these rows; this
    function only reports whether the span would map exactly.
    """
    start = _parse_endpoint(row.get("start_span"), "start_span")
    end = _parse_endpoint(row.get("end_span"), "end_span")
    if start is None or end is None or start.surah != end.surah or end.ayah != start.ayah + 1:
        raise ValueError("row does not have a two-Ayah span within one Surah")
    index = get_ayah_word_index() if ayah_words is None else ayah_words
    first = _covered_words(index, start.surah, start.ayah, start.uthmani, None)
    second = _covered_words(index, end.surah, end.ayah, 0, end.uthmani)
    if isinstance(first, str) or isinstance(second, str):
        reason = first if isinstance(first, str) else second
        return False, (), str(reason)
    covered = first + second
    word_ids = tuple(word.word_id for word in covered)
    if _texts_match(str(row.get("uthmani", "")), covered):
        return True, word_ids, "exact_match"
    return False, word_ids, "text_mismatch"


def adapt_segment_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    ayah_words: AyahWordIndex | None = None,
    revision: str = DATASET_REVISION,
) -> AdapterResult:
    """Adapt many rows, collecting accepted records, quarantined rows and counts."""
    index = get_ayah_word_index() if ayah_words is None else ayah_words
    result = AdapterResult()
    for row in rows:
        outcome = adapt_segment_row(row, ayah_words=index, revision=revision)
        result.counts["rows"] += 1
        if isinstance(outcome, QuarantineRecord):
            result.quarantined.append(outcome)
            result.counts[f"quarantined:{outcome.reason}"] += 1
        else:
            result.records.append(outcome)
            result.counts[f"accepted:{outcome.segment_kind}"] += 1
    return result


def segment_passage_positions(
    record: NoorSegmentRecord, passage: AssembledPassage
) -> tuple[int, ...]:
    """Return the zero-based passage positions of a Quran segment's words.

    Raises ``ValueError`` for non-Quran segments and ``KeyError`` if a word is outside the
    passage. Positions depend on the passage, so they are resolved at use time, not stored.
    """
    if record.segment_kind != "quran":
        raise ValueError(f"{record.segment_uid} is not a Quran segment")
    return tuple(get_position_by_word_id(passage, word_id) for word_id in record.word_ids)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


PHONETIC_ANNOTATION_FIELDS: tuple[str, ...] = ("phonemes", "sifat")


def record_to_dict(
    record: NoorSegmentRecord | QuarantineRecord, *, include_phonetics: bool = True
) -> dict[str, Any]:
    """Return a JSON-serialisable dict for a record.

    With ``include_phonetics=False`` the bulky ``phonemes``/``sifat`` annotations are left out
    (they stay retrievable from the dataset through ``audio_ref``).
    """
    if isinstance(record, NoorSegmentRecord):
        payload = {name: getattr(record, name) for name in record.__dataclass_fields__}
        payload["audio_ref"] = asdict(record.audio_ref)
        payload["annotations"] = {
            name: getattr(record.annotations, name)
            for name in record.annotations.__dataclass_fields__
            if include_phonetics or name not in PHONETIC_ANNOTATION_FIELDS
        }
        return _jsonable(payload)
    return asdict(record)


def write_jsonl(
    records: Iterable[NoorSegmentRecord | QuarantineRecord],
    path: Path,
    *,
    include_phonetics: bool = True,
) -> Path:
    """Write records deterministically as UTF-8 JSON Lines."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            payload = record_to_dict(record, include_phonetics=include_phonetics)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return resolved


def stream_adapt_to_jsonl(
    rows: Iterable[Mapping[str, Any]],
    output_dir: Path,
    *,
    include_phonetics: bool = False,
    ayah_words: AyahWordIndex | None = None,
) -> Counter[str]:
    """Adapt rows one at a time, writing ``segments.jsonl`` and ``quarantine.jsonl`` as it goes.

    Nothing is accumulated in memory except the counts, so the full dataset can be processed.
    """
    index = get_ayah_word_index() if ayah_words is None else ayah_words
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    with (
        (out / "segments.jsonl").open("w", encoding="utf-8", newline="\n") as records_handle,
        (out / "quarantine.jsonl").open("w", encoding="utf-8", newline="\n") as quarantine_handle,
    ):
        for row in rows:
            outcome = adapt_segment_row(row, ayah_words=index)
            counts["rows"] += 1
            if isinstance(outcome, QuarantineRecord):
                counts[f"quarantined:{outcome.reason}"] += 1
                handle = quarantine_handle
            else:
                counts[f"accepted:{outcome.segment_kind}"] += 1
                handle = records_handle
            payload = record_to_dict(outcome, include_phonetics=include_phonetics)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return counts


def iter_saved_api_rows(responses_dir: Path) -> Iterable[dict[str, Any]]:
    """Yield rows from saved Dataset Viewer ``/rows`` pages (``<config>/<offset>.json.gz``).

    Only ``moshaf_<id>`` configs are read; the audio column is dropped unread.
    """
    for config_dir in sorted(Path(responses_dir).iterdir(), key=lambda p: p.name):
        if not config_dir.is_dir() or not config_dir.name.startswith("moshaf_"):
            continue
        if config_dir.name == "moshaf_metadata":
            continue
        for page in sorted(config_dir.glob("*.json.gz")):
            with gzip.open(page, "rt", encoding="utf-8") as handle:
                payload = json.load(handle)
            for item in payload["rows"]:
                row = dict(item["row"])
                row.pop("audio", None)
                yield row


def main(argv: Sequence[str] | None = None) -> int:
    """Adapt saved Dataset Viewer rows and write accepted and quarantined records."""
    parser = argparse.ArgumentParser(
        description="Map Muaalem Annotated v3 segment rows to Noor-Al-Mushaf word IDs (text only)."
    )
    parser.add_argument(
        "--responses-dir",
        type=Path,
        required=True,
        help="Directory of saved /rows pages, e.g. reports/eda/muaalem/api_analysis/responses/rows",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--include-phonetics",
        action="store_true",
        help="Also write phonemes/sifat (about 13 KB per clip; ~3.7 GB for the full dataset).",
    )
    args = parser.parse_args(argv)

    counts = stream_adapt_to_jsonl(
        iter_saved_api_rows(args.responses_dir),
        args.output_dir,
        include_phonetics=args.include_phonetics,
    )
    records_path = args.output_dir / "segments.jsonl"
    quarantine_path = args.output_dir / "quarantine.jsonl"
    summary = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license_status": LICENSE_STATUS,
        "counts": dict(sorted(counts.items())),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    for key, value in summary["counts"].items():
        print(f"{key}: {value}")
    print(f"Wrote {records_path}, {quarantine_path}, {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
