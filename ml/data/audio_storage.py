"""Dataset-audio storage under ``D-042`` (S7 plan): verified installs, a storage manifest,
partial-download cleanup and a deletion log.

What this module does, in order, for each file of an approved download (G4):

1. **Space check before download** (S7 §8.3 item 4): free space must cover the expected size plus
   a margin; otherwise nothing starts.
2. **Temporary name** (S7 §8.3 items 1, 5): the file is fetched into a per-run folder under
   ``data/interim/<run-id>/`` (gitignored), never straight into the dataset folder.
3. **Verification** against the size and SHA-256 published for the pinned dataset revision. A
   mismatch deletes the temporary file and stops the run.
4. **Install** by an atomic rename into ``data/raw/<dataset>/<revision folder>/`` (D-S7-2); an
   existing file is never overwritten.
5. **Storage manifest** (D-S7-2): one JSON line per stored file (path, size, SHA-256, dataset,
   revision), so it can be found and deleted later (S7 §7.3).
6. **Cleanup on every exit path** (D-S7-7): the run folder is removed in ``finally``; a run that
   could not clean up says so.

Hashing reads a file's bytes as an opaque stream. Nothing here decodes, plays or logs audio
(D-S7-6): logs and errors name files, sizes and hashes only.

The network fetch is injected (``Fetcher``); ``huggingface_fetcher`` builds the real one lazily.
**No download runs without an explicit approval reference** (G4 for the validation shards), and
deleting stale partial files needs its own (G5). Tests use synthetic bytes only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from ml.acoustic.file_lock import ExclusiveFileLock, atomic_write_text

MUAALEM_DATASET = "obadx/muaalem-annotated-v3"
MUAALEM_REVISION = "8e3fe50ec5efcc4beab054acdbd0178bc690c246"
VALIDATION_MUSHAFS = ("moshaf_4.0", "moshaf_12.0", "moshaf_27.0")  # reciters 4, 12, 27
PARTIAL_SUFFIXES = (".incomplete", ".part", ".partial", ".tmp")
_CHUNK = 1 << 20


class StorageError(RuntimeError):
    """A storage step that must stop the run (the message names files, never contents)."""


@dataclass(frozen=True, slots=True)
class ExpectedFile:
    """A file as published for the pinned revision (from the dataset's file metadata)."""

    path_in_repo: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        repo_path = PurePosixPath(self.path_in_repo)
        if (
            not self.path_in_repo
            or "\\" in self.path_in_repo
            or ":" in self.path_in_repo
            or repo_path.is_absolute()
            or ".." in repo_path.parts
        ):
            raise StorageError(f"{self.path_in_repo!r} must be a relative path inside the dataset")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise StorageError(f"{self.path_in_repo}: sha256 must be 64 lower-case hex digits")
        if not isinstance(self.size_bytes, int) or self.size_bytes <= 0:
            raise StorageError(f"{self.path_in_repo}: size_bytes must be positive")


@dataclass(frozen=True, slots=True)
class StorageEntry:
    path: str  # relative to the project root, forward slashes
    sha256: str
    size_bytes: int
    dataset: str
    revision: str
    approval_ref: str
    stored_at: str
    sha256_source: str  # SHA256_LOCAL (hashed here) or SHA256_PUBLISHED (D-047, not re-hashed)


SHA256_LOCAL = "local: hashed after download"
SHA256_PUBLISHED = "published for the revision; local size checked, file not opened (D-047 S-1)"

Fetcher = Callable[[ExpectedFile, Path], Path]  # (file, temp dir) -> downloaded temp path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def check_free_space(directory: Path, needed_bytes: int, *, margin_bytes: int) -> int:
    """Refuse unless ``needed + margin`` fits on ``directory``'s drive. Returns free bytes."""
    if needed_bytes < 0 or margin_bytes < 0:
        raise StorageError("sizes must be non-negative")
    probe = Path(directory)
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if needed_bytes + margin_bytes > free:
        raise StorageError(
            f"not enough space: need {needed_bytes + margin_bytes:,} B "
            f"({needed_bytes:,} + margin {margin_bytes:,}), free {free:,} B; nothing started"
        )
    return free


# -- storage manifest ---------------------------------------------------------------------------


class StorageManifest:
    """JSON Lines list of stored dataset files (D-S7-2). Writes are locked and atomic."""

    def __init__(self, path: Path, project_root: Path) -> None:
        self.path = Path(path)
        self.root = Path(project_root).resolve()

    def entries(self) -> list[StorageEntry]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [StorageEntry(**json.loads(line)) for line in lines if line.strip()]

    def relative(self, path: Path) -> str:
        try:
            return Path(path).resolve().relative_to(self.root).as_posix()
        except ValueError as exc:
            raise StorageError(f"{path} is outside the project") from exc

    def add(self, entry: StorageEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with ExclusiveFileLock(self.path.with_name(self.path.name + ".lock"), timeout_s=10.0):
            current = self.entries()
            if any(e.path == entry.path for e in current):
                raise StorageError(f"{entry.path} is already in the storage manifest")
            body = "".join(json.dumps(asdict(e), sort_keys=True) + "\n" for e in current)
            body += json.dumps(asdict(entry), sort_keys=True) + "\n"
            atomic_write_text(self.path, body)


# -- deletion log (D-S7-5) ----------------------------------------------------------------------


def log_deletion(
    log_path: Path,
    *,
    dataset: str,
    revision: str,
    files: Sequence[tuple[str, int]],
    reason: str,
    who: str,
    approval_ref: str,
) -> dict[str, object]:
    """Append one S7 §7.3 deletion record: no audio, no participant identity."""
    if not reason.strip() or not who.strip() or not approval_ref.strip():
        raise StorageError("a deletion record needs a reason, who did it and the approval")
    record = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": dataset,
        "revision": revision,
        "file_count": len(files),
        "total_bytes": sum(size for _, size in files),
        "files": [name for name, _ in files],
        "reason": reason,
        "who": who,
        "approval_ref": approval_ref,
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with ExclusiveFileLock(log_path.with_name(log_path.name + ".lock"), timeout_s=10.0):
        with log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def find_partials(directory: Path) -> list[tuple[Path, int]]:
    """Partial-download files under ``directory`` (names and sizes only; nothing is opened)."""
    directory = Path(directory)
    if not directory.exists():
        return []
    found = [
        (p, p.stat().st_size)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name.endswith(PARTIAL_SUFFIXES)
    ]
    return found


def delete_partials(
    directory: Path, *, log_path: Path, dataset: str, revision: str, who: str, approval_ref: str
) -> list[tuple[str, int]]:
    """Delete partial-download files and log the deletion (needs its own approval, e.g. G5)."""
    if not approval_ref or not approval_ref.strip():
        raise StorageError("deleting stored files needs an approval reference")
    found = find_partials(directory)
    removed: list[tuple[str, int]] = []
    for path, size in found:
        path.unlink()
        removed.append((path.name, size))
    leftover = [p.name for p, _ in find_partials(directory)]
    if leftover:
        raise StorageError(f"partial files still present after deletion: {leftover}")
    if removed:
        log_deletion(
            log_path,
            dataset=dataset,
            revision=revision,
            files=removed,
            reason="stale partial download (unusable)",
            who=who,
            approval_ref=approval_ref,
        )
    return removed


# -- verified install -----------------------------------------------------------------------


def install_verified(
    temp_file: Path,
    expected: ExpectedFile,
    *,
    dataset_dir: Path,
    manifest: StorageManifest,
    dataset: str,
    revision: str,
    approval_ref: str,
) -> StorageEntry:
    """Check size and SHA-256, then rename into place and record it. A mismatch deletes."""
    temp_file = Path(temp_file)
    target = Path(dataset_dir) / expected.path_in_repo
    try:
        size = temp_file.stat().st_size
        if size != expected.size_bytes:
            raise StorageError(
                f"{expected.path_in_repo}: size {size:,} B, expected {expected.size_bytes:,} B"
            )
        if sha256_of(temp_file) != expected.sha256:
            raise StorageError(f"{expected.path_in_repo}: SHA-256 does not match the revision")
        if target.exists():
            raise StorageError(f"{target} exists; stored files are never overwritten")
    except BaseException:
        temp_file.unlink(missing_ok=True)
        raise
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp_file, target)
    entry = StorageEntry(
        path=manifest.relative(target),
        sha256=expected.sha256,
        size_bytes=expected.size_bytes,
        dataset=dataset,
        revision=revision,
        approval_ref=approval_ref,
        stored_at=datetime.now(UTC).isoformat(timespec="seconds"),
        sha256_source=SHA256_LOCAL,
    )
    manifest.add(entry)
    return entry


def record_existing(
    files: Sequence[ExpectedFile],
    *,
    dataset_dir: Path,
    manifest: StorageManifest,
    dataset: str,
    revision: str,
    approval_ref: str,
) -> list[StorageEntry]:
    """Enter files already on disk with their **published** SHA-256 (D-047, S-1 option (b)).

    Only the file size is read (``stat``); the files are never opened, so this is safe for
    test-reciter shards. Every size must match before any entry is written.
    """
    if not approval_ref or not approval_ref.strip():
        raise StorageError("recording stored files needs an approval reference")
    problems = []
    for f in files:
        path = Path(dataset_dir) / f.path_in_repo
        if not path.is_file():
            problems.append(f"{f.path_in_repo}: not on disk")
        elif path.stat().st_size != f.size_bytes:
            problems.append(
                f"{f.path_in_repo}: local size {path.stat().st_size:,} B, published "
                f"{f.size_bytes:,} B"
            )
    if problems:
        raise StorageError("nothing recorded:\n" + "\n".join(problems))
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    entries = []
    for f in files:
        entry = StorageEntry(
            path=manifest.relative(Path(dataset_dir) / f.path_in_repo),
            sha256=f.sha256,
            size_bytes=f.size_bytes,
            dataset=dataset,
            revision=revision,
            approval_ref=approval_ref,
            stored_at=stamp,
            sha256_source=SHA256_PUBLISHED,
        )
        manifest.add(entry)
        entries.append(entry)
    return entries


def published_files(repo_id: str, revision: str, paths: Sequence[str]) -> list[ExpectedFile]:
    """Size and SHA-256 published for ``paths`` at ``revision`` (metadata request only)."""
    from huggingface_hub import HfApi  # noqa: PLC0415 - lazy: network metadata step

    infos = HfApi().get_paths_info(
        repo_id, list(paths), expand=True, revision=revision, repo_type="dataset"
    )
    by_path = {i.path: i for i in infos}
    missing = [p for p in paths if p not in by_path]
    if missing:
        raise StorageError(f"not published at {revision}: {missing}")
    out = []
    for p in paths:
        info = by_path[p]
        lfs = getattr(info, "lfs", None)
        if lfs is None:
            raise StorageError(f"{p}: no published SHA-256 (not an LFS file)")
        out.append(ExpectedFile(p, lfs.sha256, int(lfs.size)))
    return out


@dataclass(frozen=True, slots=True)
class DownloadReport:
    run_id: str
    installed: tuple[StorageEntry, ...]
    cleaned_up: bool
    error: str | None


def download_files(
    files: Sequence[ExpectedFile],
    *,
    fetch: Fetcher,
    project_root: Path,
    dataset_dir: Path,
    manifest: StorageManifest,
    dataset: str,
    revision: str,
    approval_ref: str,
    allowed_prefixes: Sequence[str],
    margin_bytes: int,
) -> DownloadReport:
    """Fetch, verify and install ``files`` one by one under D-042. Stops at the first failure.

    ``allowed_prefixes`` limits the approved scope (e.g. the three validation Mushafs for G4):
    any other path is refused before anything starts.
    """
    if not approval_ref or not approval_ref.strip():
        raise StorageError("a download needs an explicit approval reference (e.g. G4)")
    if not files:
        raise StorageError("no files to download")
    outside = [
        f.path_in_repo
        for f in files
        if not any(Path(f.path_in_repo).parts[0] == p for p in allowed_prefixes)
    ]
    if outside:
        raise StorageError(f"outside the approved scope {list(allowed_prefixes)}: {outside}")
    already = [f.path_in_repo for f in files if (Path(dataset_dir) / f.path_in_repo).exists()]
    if already:
        raise StorageError(f"already stored, not downloaded again: {already}")
    check_free_space(Path(dataset_dir), sum(f.size_bytes for f in files), margin_bytes=margin_bytes)

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = Path(project_root) / "data" / "interim" / f"download-{run_id}"
    installed: list[StorageEntry] = []
    error: str | None = None
    try:
        run_dir.mkdir(parents=True)
        for f in files:
            temp = fetch(f, run_dir)
            if Path(run_dir) not in Path(temp).resolve().parents:
                Path(temp).unlink(missing_ok=True)
                raise StorageError(f"{f.path_in_repo}: the fetcher wrote outside the run folder")
            installed.append(
                install_verified(
                    temp,
                    f,
                    dataset_dir=dataset_dir,
                    manifest=manifest,
                    dataset=dataset,
                    revision=revision,
                    approval_ref=approval_ref,
                )
            )
    except Exception as exc:  # reported, never hidden
        error = f"{type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    return DownloadReport(run_id, tuple(installed), not run_dir.exists(), error)


def huggingface_fetcher(repo_id: str, revision: str) -> Fetcher:
    """The real fetcher (not run by tests): one file at the pinned revision into the run folder.

    ``huggingface_hub`` writes into ``local_dir`` (its own ``.incomplete`` name until complete);
    the result is verified by ``install_verified`` before it leaves the run folder.
    """

    def fetch(expected: ExpectedFile, run_dir: Path) -> Path:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - lazy: network step (G4)

        return Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=expected.path_in_repo,
                revision=revision,
                local_dir=str(run_dir),
            )
        )

    return fetch


def read_expected_files(path: Path) -> list[ExpectedFile]:
    """The expected-file list: JSON Lines of ``path_in_repo``, ``sha256``, ``size_bytes``."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ExpectedFile(**json.loads(line)) for line in lines if line.strip()]
