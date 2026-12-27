"""Clip-access guard: keeps test-reciter audio out of every run but a registered test run (E0-2).

Rules enforced here (``D-021``, ``D-024``, ``D-040`` / S6 §11.4, ``D-043`` (3)):

- Every run declares a **purpose**. The purpose fixes which reciters a clip may come from:

  ===============================  ==========================================  =============
  purpose                          clips allowed                               S4 data kind
  ===============================  ==========================================  =============
  ``SYNTHETIC_LOGIC_TEST``         synthetic reciter labels only               ``SYNTHETIC``
                                   (text starting ``synthetic-``); never a
                                   manifest reciter number
  ``TRAINING_RECITER_DIAGNOSTIC``  training reciters only (``D-043`` smoke     none (see
                                   tests; never for the 85% target or tuning)  below)
  ``VALIDATION_DIAGNOSTIC``        validation reciters 4, 12, 27 only          ``VALIDATION``
  ``FROZEN_TEST``                  test reciters 1, 5, 8, 24 only, and only    ``TEST``
                                   with a ``TestRunAuthorization``
  ===============================  ==========================================  =============

- **Test reciters are refused for every purpose except** ``FROZEN_TEST``, and ``FROZEN_TEST``
  is refused unless its frozen configuration hash is already registered in the S6 §11.4
  ``TestRunLog`` and the authorization names who approved it and under which approval. An
  authorization opens **one** run, **across all processes**: opening the run atomically
  creates a permanent consumption marker (``<log>.consumed/<hash>.json``, exclusive create;
  ``ml.acoustic.file_lock``). A second attempt, in this process or any other, is refused, and
  so is building a new authorization for a consumed hash.
- Reciter numbers come from the frozen allocation ``ml.data.mualem_split.SPLIT_RECITERS``;
  nothing here restates them.
- **Synthetic labels can't pass as real data and real reciters can't pass as synthetic.** A
  synthetic run refuses integer reciter IDs; real runs refuse synthetic labels.

S4's ``DataKind`` has no kind for training-reciter diagnostics, and S4 code is frozen. So
``TRAINING_RECITER_DIAGNOSTIC`` deliberately maps to **no** data kind (``None``): its records
can't be passed to S4 reports, scoring summaries or S6 statistics, which all require a
``DataKind``, and never borrow ``VALIDATION`` or ``SYNTHETIC``. Its results go only into
``ml.acoustic.training_smoke.TrainingSmokeReport``.

No audio, no model, no I/O beyond reading the test-run log.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from ml.acoustic.file_lock import create_once
from ml.acoustic.metrics import DataKind
from ml.acoustic.protocol_stats import TestRunLog
from ml.data.mualem_split import RECITER_SPLIT

SYNTHETIC_RECITER_PREFIX = "synthetic-"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class RunPurpose(StrEnum):
    SYNTHETIC_LOGIC_TEST = "SYNTHETIC_LOGIC_TEST"
    TRAINING_RECITER_DIAGNOSTIC = "TRAINING_RECITER_DIAGNOSTIC"
    VALIDATION_DIAGNOSTIC = "VALIDATION_DIAGNOSTIC"
    FROZEN_TEST = "FROZEN_TEST"


PURPOSE_SPLIT: dict[RunPurpose, str | None] = {
    RunPurpose.SYNTHETIC_LOGIC_TEST: None,
    RunPurpose.TRAINING_RECITER_DIAGNOSTIC: "train",
    RunPurpose.VALIDATION_DIAGNOSTIC: "validation",
    RunPurpose.FROZEN_TEST: "test",
}

PURPOSE_DATA_KIND: dict[RunPurpose, DataKind | None] = {
    RunPurpose.SYNTHETIC_LOGIC_TEST: DataKind.SYNTHETIC,
    RunPurpose.TRAINING_RECITER_DIAGNOSTIC: None,  # no S4 kind; see the module docstring
    RunPurpose.VALIDATION_DIAGNOSTIC: DataKind.VALIDATION,
    RunPurpose.FROZEN_TEST: DataKind.TEST,
}

PURPOSE_LABEL: dict[RunPurpose, str] = {
    RunPurpose.SYNTHETIC_LOGIC_TEST: (
        "SYNTHETIC logic test: made-up inputs; not a measure of real model accuracy."
    ),
    RunPurpose.TRAINING_RECITER_DIAGNOSTIC: (
        "Training-reciter diagnostics (D-043): pipeline smoke test only; never compared with "
        "the 85% target and never used for threshold tuning."
    ),
    RunPurpose.VALIDATION_DIAGNOSTIC: (
        "VALIDATION diagnostic: for tuning and error analysis only; not a final result."
    ),
    RunPurpose.FROZEN_TEST: (
        "FROZEN TEST run: one registered run of one frozen configuration (S6 §11.4)."
    ),
}


class ClipAccessRefused(PermissionError):
    """A clip, or a run, that the declared purpose does not allow."""


@dataclass(frozen=True, slots=True)
class TestRunAuthorization:
    """Explicit permission for one test run of one registered frozen configuration."""

    __test__ = False  # not a pytest test class

    config_hash: str
    authorized_by: str  # role pseudonym, never a personal name
    approval_ref: str  # the approval it rests on, e.g. a decision or gate ID
    registered_at: str  # date of the TestRunLog entry
    log_path: str  # the TestRunLog file; consumption markers live next to it

    @property
    def consumed_marker(self) -> Path:
        return consumed_marker(Path(self.log_path), self.config_hash)

    def consume(self) -> None:
        """Atomically mark this configuration's one test run as started (cross-process)."""
        payload = {
            "config_hash": self.config_hash,
            "consumed_at": datetime.now(UTC).isoformat(),
            "authorized_by": self.authorized_by,
            "approval_ref": self.approval_ref,
            "pid": os.getpid(),
        }
        if not create_once(self.consumed_marker, payload):
            raise ClipAccessRefused(
                "this frozen configuration's one test run was already started (consumed)"
            )

    @classmethod
    def from_log(
        cls, log: TestRunLog, *, config_hash: str, authorized_by: str, approval_ref: str
    ) -> TestRunAuthorization:
        """Build an authorization only if ``config_hash`` is registered as a TEST run."""
        if not isinstance(config_hash, str) or not _SHA256.match(config_hash):
            raise ClipAccessRefused("config_hash must be a 64-character lower-case SHA-256")
        for name, value in (("authorized_by", authorized_by), ("approval_ref", approval_ref)):
            if not isinstance(value, str) or not value.strip():
                raise ClipAccessRefused(f"{name} is required for a test run")
        matches = [
            e
            for e in log.entries()
            if e.get("config_hash") == config_hash and e.get("data_kind") == DataKind.TEST.value
        ]
        if not matches:
            raise ClipAccessRefused(
                "this frozen configuration is not registered in the test-run log (S6 §11.4)"
            )
        if consumed_marker(log.path, config_hash).exists():
            raise ClipAccessRefused(
                "this frozen configuration's one test run was already started (consumed)"
            )
        return cls(
            config_hash,
            authorized_by.strip(),
            approval_ref.strip(),
            matches[0]["date"],
            str(log.path),
        )


def consumed_marker(log_path: Path, config_hash: str) -> Path:
    return Path(log_path).with_name(Path(log_path).name + ".consumed") / f"{config_hash}.json"


@dataclass(slots=True)
class ClipAccessGuard:
    """Checks every clip against the run's purpose; build one guard per run."""

    purpose: RunPurpose
    authorization: TestRunAuthorization | None = None
    _opened: bool = field(default=False, init=False)
    _closed: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.purpose, RunPurpose):
            raise ValueError("purpose must be a RunPurpose")
        if self.purpose is RunPurpose.FROZEN_TEST:
            if not isinstance(self.authorization, TestRunAuthorization):
                raise ClipAccessRefused(
                    "a FROZEN_TEST run needs a TestRunAuthorization from the test-run log"
                )
        elif self.authorization is not None:
            raise ValueError("a test-run authorization is only meaningful for FROZEN_TEST")

    @classmethod
    def synthetic(cls) -> ClipAccessGuard:
        return cls(RunPurpose.SYNTHETIC_LOGIC_TEST)

    @property
    def data_kind(self) -> DataKind | None:
        return PURPOSE_DATA_KIND[self.purpose]

    @property
    def label(self) -> str:
        return PURPOSE_LABEL[self.purpose]

    def open_run(self) -> None:
        """Start the run. A FROZEN_TEST guard opens once, and consumes its authorization
        atomically across processes, so it can't be reused for a second run anywhere."""
        if self._opened:
            raise ClipAccessRefused(
                "this guard already opened a run; a test authorization covers one run only"
            )
        if self.purpose is RunPurpose.FROZEN_TEST:
            assert self.authorization is not None
            self.authorization.consume()
        self._opened = True

    def close_run(self) -> None:
        self._closed = True

    def check(self, reciter_id: int | str) -> None:
        """Raise ``ClipAccessRefused`` unless a clip of ``reciter_id`` is allowed in this run."""
        if self.purpose is RunPurpose.SYNTHETIC_LOGIC_TEST:
            if isinstance(reciter_id, bool) or not isinstance(reciter_id, str):
                raise ClipAccessRefused(
                    "a synthetic run takes synthetic reciter labels only "
                    f"('{SYNTHETIC_RECITER_PREFIX}...'), never a manifest reciter number"
                )
            if not reciter_id.startswith(SYNTHETIC_RECITER_PREFIX):
                raise ClipAccessRefused(
                    f"synthetic reciter labels must start with '{SYNTHETIC_RECITER_PREFIX}'"
                )
            return
        if isinstance(reciter_id, bool) or not isinstance(reciter_id, int):
            raise ClipAccessRefused("a real-data run takes manifest reciter numbers only")
        split = RECITER_SPLIT.get(reciter_id)
        if split is None:
            raise ClipAccessRefused(f"reciter {reciter_id} is not in the frozen allocation")
        if split == "test" and self.purpose is not RunPurpose.FROZEN_TEST:
            raise ClipAccessRefused(
                f"reciter {reciter_id} is a test reciter; test audio is used only in a "
                "registered FROZEN_TEST run"
            )
        if split != PURPOSE_SPLIT[self.purpose]:
            raise ClipAccessRefused(
                f"reciter {reciter_id} is a {split} reciter; a {self.purpose.value} run takes "
                f"{PURPOSE_SPLIT[self.purpose]} reciters only"
            )
        if self.purpose is RunPurpose.FROZEN_TEST and (not self._opened or self._closed):
            raise ClipAccessRefused("test clips are read only inside the one authorized run")
