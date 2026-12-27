"""Cross-process primitives built on atomic exclusive file creation (standard library only).

``os.open(path, O_CREAT | O_EXCL)`` either creates the file or fails if it exists, as one atomic
step on local NTFS (Windows ``CREATE_NEW``) and on local POSIX file systems. Two uses:

- ``create_once``: a **permanent** one-time marker. Exactly one caller, across all processes,
  creates it; every other caller gets ``False``. Used to consume a test-run authorization.
  Any other error (for example access denied) is raised, never read as "already exists".
- ``ExclusiveFileLock``: a **temporary** lock file held around a read-modify-write, so
  concurrent writers can't lose each other's updates. A lock left behind by a crashed process
  is **never broken automatically**: acquisition times out with a message naming the file, and
  a person checks that no run is active before deleting it.

Limits (documented, not hidden): atomicity is not guaranteed on network shares or on folders
synced by a cloud client. The project folder is local and outside OneDrive (checked
2026-12-26). Writes are atomic replacements (``os.replace``), so readers never see half a file.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import TracebackType

_FLAGS = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)


class LockTimeout(TimeoutError):
    """The lock stayed held past the timeout (another process, or a stale lock file)."""


def create_once(path: Path, payload: dict[str, object]) -> bool:
    """Atomically create ``path`` with ``payload`` as JSON. ``False`` if it already exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, _FLAGS)
    except FileExistsError:
        return False
    with os.fdopen(fd, "wb") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    return True


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temporary file in the same folder, then ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    for attempt in range(50):  # Windows refuses replace while another process has it open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


class ExclusiveFileLock:
    """Context manager: hold ``<path>`` exclusively while a block runs."""

    def __init__(self, path: Path, *, timeout_s: float, poll_s: float = 0.01) -> None:
        if timeout_s <= 0 or poll_s <= 0:
            raise ValueError("timeout_s and poll_s must be > 0")
        self.path = Path(path)
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self._held = False

    def __enter__(self) -> ExclusiveFileLock:
        deadline = time.monotonic() + self.timeout_s
        while not self._try_create():
            if time.monotonic() >= deadline:
                raise LockTimeout(
                    f"{self.path} is held by another process. If no run is active (for example "
                    "after a crash), check, then delete that file by hand; it is never removed "
                    "automatically."
                )
            time.sleep(self.poll_s)
        self._held = True
        return self

    def _try_create(self) -> bool:
        try:
            return create_once(self.path, {"pid": os.getpid(), "since": time.time()})
        except PermissionError:
            # Windows: while another process is deleting the lock file, an exclusive create
            # fails with "access denied" instead of "exists". The lock is still held: retry.
            return False

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._held:
            self._held = False
            for attempt in range(100):
                try:
                    self.path.unlink()
                    return
                except PermissionError:  # Windows: briefly opened by another process
                    if attempt == 99:
                        raise
                    time.sleep(self.poll_s)
