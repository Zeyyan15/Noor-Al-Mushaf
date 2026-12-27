"""Muaalem shard locator and in-memory audio reader (F-10; ``D-042``, ``D-043``, ``D-048``).

One ``MuaalemShardReader`` serves one local Parquet shard of ``obadx/muaalem-annotated-v3``.

Order of checks, before any audio byte is read:

1. **Access guard first.** The shard's reciter comes from the frozen split manifest
   (``moshaf_reciters``), and ``ClipAccessGuard.check`` runs on it *before the file is opened*.
   A test-reciter shard (1, 5, 8, 24) is therefore never opened outside a registered frozen
   test run.
2. **Storage manifest.** The shard must have a ``D-042`` storage entry. Its size, then its
   SHA-256, must match the entry (``verify=True``, the default).
3. **Metadata columns only** (``segment_index``, ``reciter_id``, ``moshaf_id``, ``sample_rate``)
   build the row index. Every row must belong to the expected reciter and Mushaf.

Audio is then read **one row group at a time, only for requested segments**, and decoded in
memory (``soundfile`` on a ``BytesIO``). Nothing is written to disk and nothing is logged; the
caller gets a float32 mono array at 16 kHz. A clip at any other rate, or with more than one
channel, is refused rather than silently converted.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from ml.acoustic.run_guard import ClipAccessGuard
from ml.data.audio_storage import StorageManifest, sha256_of

SAMPLE_RATE_HZ = 16_000
METADATA_COLUMNS = ("segment_index", "reciter_id", "moshaf_id", "sample_rate")


class ShardAudioError(ValueError):
    """A shard or clip that does not satisfy the reader's checks."""


def moshaf_reciters(manifest_path: Path) -> dict[str, int]:
    """Mushaf ID -> reciter ID from the frozen split manifest (each Mushaf has one reciter)."""
    out: dict[str, int] = {}
    with Path(manifest_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            moshaf, reciter = str(row["moshaf_id"]), int(row["reciter_id"])
            if out.setdefault(moshaf, reciter) != reciter:
                raise ShardAudioError(f"Mushaf {moshaf} has more than one reciter in the manifest")
    return out


class MuaalemShardReader:
    """Reads requested clips of one local shard. Construct only through the checks above."""

    def __init__(
        self,
        shard_path: Path,
        *,
        moshaf_id: str,
        reciters: Mapping[str, int],
        guard: ClipAccessGuard,
        storage: StorageManifest,
        project_root: Path,
        verify: bool = True,
    ) -> None:
        if not isinstance(guard, ClipAccessGuard):
            raise TypeError("guard must be a ClipAccessGuard")
        if moshaf_id not in reciters:
            raise ShardAudioError(f"Mushaf {moshaf_id} is not in the split manifest")
        self.moshaf_id = moshaf_id
        self.reciter_id = int(reciters[moshaf_id])
        guard.check(self.reciter_id)  # (1) before the file is opened

        path = Path(shard_path)
        if path.parent.name != f"moshaf_{moshaf_id}":
            # The guard checked moshaf_id's reciter, so the file must be that Mushaf's shard;
            # otherwise a test shard could be opened under a training Mushaf's name.
            raise ShardAudioError(f"{path.name} is not in the moshaf_{moshaf_id} folder")
        rel = path.resolve().relative_to(Path(project_root).resolve()).as_posix()
        entry = next((e for e in storage.entries() if e.path == rel), None)
        if entry is None:
            raise ShardAudioError(f"{rel} has no storage-manifest entry (D-042)")
        if path.stat().st_size != entry.size_bytes:  # (2) size, then hash
            raise ShardAudioError(f"{rel}: size differs from the storage manifest")
        if verify and sha256_of(path) != entry.sha256:
            raise ShardAudioError(f"{rel}: SHA-256 differs from the storage manifest")
        self.path = path
        self.storage_entry = entry

        import pyarrow.parquet as pq  # noqa: PLC0415 - optional dependency

        self._file = pq.ParquetFile(path)
        names = set(self._file.schema_arrow.names)
        missing = [c for c in (*METADATA_COLUMNS, "audio") if c not in names]
        if missing:
            raise ShardAudioError(f"{rel}: missing columns {missing}")
        self._index: dict[str, tuple[int, int]] = {}
        for group in range(self._file.num_row_groups):  # (3) metadata columns only
            table = self._file.read_row_group(group, columns=list(METADATA_COLUMNS))
            for row, record in enumerate(table.to_pylist()):
                if int(record["reciter_id"]) != self.reciter_id:
                    raise ShardAudioError(f"{rel}: a row belongs to another reciter")
                if str(record["moshaf_id"]) != moshaf_id:
                    raise ShardAudioError(f"{rel}: a row belongs to another Mushaf")
                if int(record["sample_rate"]) != SAMPLE_RATE_HZ:
                    raise ShardAudioError(f"{rel}: a row is not 16 kHz")
                key = str(record["segment_index"])
                if key in self._index:
                    raise ShardAudioError(f"{rel}: duplicate segment_index {key}")
                self._index[key] = (group, row)
        self._cached_group: int | None = None
        self._cached_audio: list[object] = []

    @property
    def segment_indexes(self) -> frozenset[str]:
        return frozenset(self._index)

    def missing(self, segment_indexes: Iterable[str]) -> list[str]:
        return sorted(s for s in segment_indexes if s not in self._index)

    def samples(self, segment_index: str) -> np.ndarray:
        """Decoded float32 mono samples at 16 kHz, in memory only."""
        if segment_index not in self._index:
            raise ShardAudioError(f"segment {segment_index} is not in {self.path.name}")
        group, row = self._index[segment_index]
        if self._cached_group != group:
            self._cached_audio = (
                self._file.read_row_group(group, columns=["audio"]).column("audio").to_pylist()
            )
            self._cached_group = group
        cell = self._cached_audio[row]
        data = cell.get("bytes") if isinstance(cell, dict) else None
        if not data:
            raise ShardAudioError(f"segment {segment_index}: no audio bytes")
        import soundfile as sf  # noqa: PLC0415 - optional dependency

        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        if rate != SAMPLE_RATE_HZ:
            raise ShardAudioError(f"segment {segment_index}: {rate} Hz, expected 16 kHz")
        if audio.shape[1] != 1:
            raise ShardAudioError(f"segment {segment_index}: {audio.shape[1]} channels")
        if audio.shape[0] == 0:
            raise ShardAudioError(f"segment {segment_index}: empty audio")
        return np.ascontiguousarray(audio[:, 0])

    def release(self) -> None:
        self._cached_audio = []
        self._cached_group = None
