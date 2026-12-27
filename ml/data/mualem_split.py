"""Fixed reciter-disjoint train/validation/test split manifest for Muaalem Annotated v3.

Implements the approved split (``docs/DECISIONS.md`` D-021 to D-024, ``docs/MUALEM_SPLIT_DESIGN.md``):

* Allocation A: whole reciters (all their Mushafs) are assigned to one split.
* Only accepted Quran clips from the adapter output are included. Non-Quran clips (Isti'adha,
  separate Basmala, Sadaqa) and quarantined rows are excluded. Basmala clips are not mapped to
  Quran word IDs.
* Ayah 109:1 is recorded as unavailable for MVP evaluation.
* A fixed validation set; no k-fold.

The manifest references adapter records by ``segment_uid`` and source line; it holds no audio,
dataset text, phonemes or sifat. Generation is deterministic: entries are ordered by split, then
``segment_uid``, and no timestamps are written.

Licensing: the dataset is NOT approved for commercial training; this manifest does not change that.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ml.data.mualem_adapter import (
    DATASET_ID,
    DATASET_REVISION,
    DEFAULT_OUTPUT_DIR,
    LICENSE_STATUS,
    AyahWordIndex,
    basmala_word_offset,
    get_ayah_word_index,
)

MANIFEST_VERSION = "mualem_split_v1"
MANIFEST_FILENAME = f"{MANIFEST_VERSION}.jsonl"
SUMMARY_FILENAME = f"{MANIFEST_VERSION}.summary.json"

SPLITS: tuple[str, ...] = ("train", "validation", "test")

SPLIT_RECITERS: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {
        "train": (0, 2, 3, 6, 7, 9, 11, 13, 19, 22, 25, 26, 28, 29, 30),
        "validation": (4, 12, 27),
        "test": (1, 5, 8, 24),
    }
)
RECITER_SPLIT: Mapping[int, str] = MappingProxyType(
    {reciter: split for split, reciters in SPLIT_RECITERS.items() for reciter in reciters}
)

UNAVAILABLE_MVP_AYAHS: tuple[str, ...] = ("109:1",)
UNAVAILABLE_MVP_REASON = (
    "No accepted clip covers 109:1 in any Mushaf: the dataset's word offsets for this Ayah are out "
    "of range (D-019); no correction or substitute audio is applied (D-023)."
)
BASMALA_POLICY = (
    "Separate Basmala clips are non-Quran and excluded; they are not mapped to Quran word IDs. "
    "Tanzil Basmala words S:1:1-S:1:4 (Ayah 1 of Surahs other than 1 and 9) have no clip (D-022)."
)

MANIFEST_FIELDS: tuple[str, ...] = (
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


class ManifestError(ValueError):
    """Raised when adapter records or a manifest violate the approved split rules."""


@dataclass(frozen=True, slots=True)
class ManifestBuild:
    """Manifest entries plus the counts of excluded adapter records."""

    entries: tuple[dict[str, Any], ...]
    excluded: Mapping[str, int]


def iter_adapter_records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line_number, record)`` from an adapter JSONL file (1-based line numbers)."""
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            yield number, json.loads(line)


def manifest_entry(record: Mapping[str, Any], source_line: int) -> dict[str, Any]:
    """Return the manifest entry for one accepted Quran record."""
    reciter_id = record["reciter_id"]
    if reciter_id not in RECITER_SPLIT:
        raise ManifestError(
            f"reciter {reciter_id!r} has no approved split ({record['segment_uid']})"
        )
    audio_ref = record["audio_ref"]
    if audio_ref["moshaf_id"] != record["moshaf_id"]:
        raise ManifestError(f"moshaf_id mismatch in {record['segment_uid']}")
    return {
        "split": RECITER_SPLIT[reciter_id],
        "segment_uid": record["segment_uid"],
        "source_line": source_line,
        "dataset_id": audio_ref["dataset_id"],
        "dataset_revision": audio_ref["dataset_revision"],
        "moshaf_id": record["moshaf_id"],
        "segment_index": audio_ref["segment_index"],
        "reciter_id": reciter_id,
        "surah_number": record["surah_number"],
        "ayah_number": record["ayah_number"],
        "start_word_id": record["start_word_id"],
        "end_word_id": record["end_word_id"],
        "word_ids": list(record["word_ids"]),
        "source_time_s": list(record["source_time_s"]),
        "duration_s": record["duration_s"],
        "text_verification": record["text_verification"],
        "license_status": record["license_status"],
    }


def build_manifest(records: Iterable[tuple[int, Mapping[str, Any]]]) -> ManifestBuild:
    """Build sorted manifest entries from ``(source_line, adapter record)`` pairs."""
    entries: list[dict[str, Any]] = []
    excluded: Counter[str] = Counter()
    for source_line, record in records:
        kind = record.get("segment_kind")
        if kind == "non_quran":
            excluded["non_quran"] += 1
            continue
        if kind != "quran":
            raise ManifestError(f"unexpected segment_kind {kind!r} at line {source_line}")
        entries.append(manifest_entry(record, source_line))
    order = {split: position for position, split in enumerate(SPLITS)}
    entries.sort(key=lambda entry: (order[entry["split"]], entry["segment_uid"]))
    return ManifestBuild(tuple(entries), MappingProxyType(dict(excluded)))


def _basmala_word_ids(ayah_words: AyahWordIndex) -> frozenset[str]:
    return frozenset(
        word.word_id
        for (surah, ayah), words in ayah_words.items()
        for word in words[: basmala_word_offset(surah, ayah)]
    )


def validate_manifest(
    entries: Sequence[Mapping[str, Any]],
    *,
    accepted_quran_uids: Mapping[str, int] | None = None,
    quarantined_uids: Iterable[str] = (),
    ayah_words: AyahWordIndex | None = None,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Check every split rule; raise :class:`ManifestError` listing all problems found.

    ``accepted_quran_uids`` maps each accepted Quran ``segment_uid`` to its source line. Returns the
    per-split counts.
    """
    index = get_ayah_word_index() if ayah_words is None else ayah_words
    all_word_ids = {word.word_id for words in index.values() for word in words}
    basmala_ids = _basmala_word_ids(index)
    quarantined = set(quarantined_uids)
    problems: list[str] = []

    def problem(message: str) -> None:
        if len(problems) < 50:
            problems.append(message)

    counts: Counter[str] = Counter()
    seen: set[str] = set()
    reciter_splits: dict[int, set[str]] = {}
    moshaf_splits: dict[str, set[str]] = {}
    for entry in entries:
        uid = entry["segment_uid"]
        split = entry["split"]
        counts[split] += 1
        if uid in seen:
            problem(f"{uid}: appears more than once")
        seen.add(uid)
        if split not in SPLITS:
            problem(f"{uid}: unknown split {split!r}")
        if RECITER_SPLIT.get(entry["reciter_id"]) != split:
            problem(f"{uid}: reciter {entry['reciter_id']} not assigned to {split!r}")
        reciter_splits.setdefault(entry["reciter_id"], set()).add(split)
        moshaf_splits.setdefault(entry["moshaf_id"], set()).add(split)
        if entry["dataset_id"] != DATASET_ID or entry["dataset_revision"] != DATASET_REVISION:
            problem(f"{uid}: dataset/revision is not {DATASET_ID}@{DATASET_REVISION}")
        if uid != f"{DATASET_ID}@{DATASET_REVISION}:{entry['moshaf_id']}:{entry['segment_index']}":
            problem(f"{uid}: segment_uid does not match its dataset reference")
        if uid in quarantined:
            problem(f"{uid}: quarantined record in manifest")
        if accepted_quran_uids is not None and accepted_quran_uids.get(uid) != entry["source_line"]:
            problem(f"{uid}: not an accepted Quran record at line {entry['source_line']}")
        word_ids = entry["word_ids"]
        if not word_ids:
            problem(f"{uid}: no Quran word IDs")
        unknown = [w for w in word_ids if w not in all_word_ids]
        if unknown:
            problem(f"{uid}: word IDs not in the Phase 1 corpus: {unknown[:3]}")
        if basmala_ids.intersection(word_ids):
            problem(f"{uid}: mapped to Basmala word IDs")
        if word_ids and (word_ids[0], word_ids[-1]) != (
            entry["start_word_id"],
            entry["end_word_id"],
        ):
            problem(f"{uid}: start/end word IDs do not match word_ids")
        ayah_prefix = f"{entry['surah_number']}:{entry['ayah_number']}:"
        if any(not w.startswith(ayah_prefix) for w in word_ids):
            problem(f"{uid}: word IDs outside Ayah {ayah_prefix[:-1]}")
        if entry["license_status"] != LICENSE_STATUS:
            problem(f"{uid}: license_status is not {LICENSE_STATUS}")

    for reciter, splits in sorted(reciter_splits.items()):
        if len(splits) > 1:
            problem(f"reciter {reciter} appears in several splits: {sorted(splits)}")
    for moshaf, splits in sorted(moshaf_splits.items()):
        if len(splits) > 1:
            problem(f"Mushaf {moshaf} appears in several splits: {sorted(splits)}")
    if accepted_quran_uids is not None:
        missing = len(set(accepted_quran_uids) - seen)
        if missing:
            problem(f"{missing} accepted Quran records are missing from the manifest")
    if expected_counts is not None:
        for split in SPLITS:
            if counts[split] != expected_counts.get(split):
                problem(
                    f"split {split}: {counts[split]} entries, expected {expected_counts.get(split)}"
                )
    if problems:
        raise ManifestError("; ".join(problems))
    return {split: counts[split] for split in SPLITS}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(entries: Iterable[Mapping[str, Any]], path: Path) -> Path:
    """Write entries as UTF-8 JSON Lines with a fixed field order."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            payload = {name: entry[name] for name in MANIFEST_FIELDS}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return resolved


def build_summary(
    build: ManifestBuild,
    counts: Mapping[str, int],
    *,
    segments_path: Path,
    quarantine_path: Path,
    quarantined_count: int,
    manifest_path: Path,
) -> dict[str, Any]:
    """Return the manifest summary (no timestamps, so it is deterministic)."""
    per_split: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        rows = [entry for entry in build.entries if entry["split"] == split]
        per_split[split] = {
            "entries": counts[split],
            "reciters": sorted({entry["reciter_id"] for entry in rows}),
            "mushafs": sorted({entry["moshaf_id"] for entry in rows}, key=float),
            "hours": round(sum(entry["duration_s"] for entry in rows) / 3600, 2),
        }
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license_status": LICENSE_STATUS,
        "allocation": {split: list(SPLIT_RECITERS[split]) for split in SPLITS},
        "splits": per_split,
        "total_entries": sum(counts.values()),
        "excluded": {**dict(build.excluded), "quarantined": quarantined_count},
        "unavailable_mvp_ayahs": [
            {"ayah": ayah, "reason": UNAVAILABLE_MVP_REASON} for ayah in UNAVAILABLE_MVP_AYAHS
        ],
        "basmala_policy": BASMALA_POLICY,
        "sources": {
            "segments": {"file": segments_path.name, "sha256": sha256_file(segments_path)},
            "quarantine": {"file": quarantine_path.name, "sha256": sha256_file(quarantine_path)},
        },
        "manifest": {"file": manifest_path.name, "sha256": sha256_file(manifest_path)},
        "fields": list(MANIFEST_FIELDS),
    }


def generate(
    segments_path: Path,
    quarantine_path: Path,
    output_dir: Path,
    *,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build, validate and write the manifest and its summary; return the summary."""
    build = build_manifest(iter_adapter_records(segments_path))
    accepted = {
        record["segment_uid"]: line
        for line, record in iter_adapter_records(segments_path)
        if record.get("segment_kind") == "quran"
    }
    quarantined = [record["segment_uid"] for _, record in iter_adapter_records(quarantine_path)]
    counts = validate_manifest(
        build.entries,
        accepted_quran_uids=accepted,
        quarantined_uids=quarantined,
        expected_counts=expected_counts,
    )
    manifest_path = write_manifest(build.entries, Path(output_dir) / MANIFEST_FILENAME)
    summary = build_summary(
        build,
        counts,
        segments_path=Path(segments_path),
        quarantine_path=Path(quarantine_path),
        quarantined_count=len(quarantined),
        manifest_path=manifest_path,
    )
    summary_path = Path(output_dir) / SUMMARY_FILENAME
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Generate the fixed Muaalem split manifest from the adapter output."""
    parser = argparse.ArgumentParser(description="Generate the fixed Muaalem split manifest.")
    parser.add_argument("--segments", type=Path, default=DEFAULT_OUTPUT_DIR / "segments.jsonl")
    parser.add_argument("--quarantine", type=Path, default=DEFAULT_OUTPUT_DIR / "quarantine.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--expect",
        nargs=3,
        type=int,
        metavar=("TRAIN", "VALIDATION", "TEST"),
        help="Fail unless the split counts equal these values.",
    )
    args = parser.parse_args(argv)
    expected = dict(zip(SPLITS, args.expect, strict=True)) if args.expect else None
    summary = generate(args.segments, args.quarantine, args.output_dir, expected_counts=expected)
    for split in SPLITS:
        info = summary["splits"][split]
        print(f"{split}: {info['entries']} entries, reciters {info['reciters']}, {info['hours']} h")
    print(f"excluded: {summary['excluded']}")
    print(f"manifest sha256: {summary['manifest']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
