"""Experiment run records (E0-4; master plan §5 "Experiment records").

One JSON record per run: identity, purpose, model, data, configuration, environment, metrics,
limitations and statements against the final targets. Records hold **no audio and no Arabic
text** (only IDs, hashes, counts and numbers), and they are written outside Git by the caller.

Rules enforced when a record is built, so a mislabelled record can't be written:

- **Purpose and data kind agree** (``ml.acoustic.run_guard``). A synthetic purpose needs the
  ``SYNTHETIC`` kind and a stand-in model; a real-data purpose refuses a stand-in model and
  needs the dataset, manifest and audio-licence fields.
- **Training-reciter diagnostics** (``D-043`` (3)) carry their label, have no S4 data kind,
  and can never be marked as used for tuning.
- **Test runs** need the frozen configuration hash, which must equal the authorization's hash.
- **Targets.** The 85% statement may be ``MET`` / ``NOT_MET`` only for a ``FROZEN_TEST`` run
  scored against a manual annotation set; the ``D-026`` statement only when end-to-end latency
  (``t_c0`` to ``t_ui`` with real-time playback) was measured. The offline E0 runner never
  measures that, so its records always say ``NOT_EVALUATED`` with a reason.
- **Metrics** must be JSON numbers, text, booleans, nulls, or lists / objects of them; byte
  strings and arrays are refused.

MLflow is not used (``D-009`` open; ``docs/MLFLOW_TRACKING_DESIGN.md``). The JSON record is the
source of truth either way.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from ml.acoustic.metrics import DataKind
from ml.acoustic.run_guard import PURPOSE_DATA_KIND, PURPOSE_LABEL, RunPurpose

RECORD_SCHEMA_VERSION = "e0-run-record-v1"
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,79}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class RecordError(ValueError):
    """A run record that breaks a labelling or completeness rule."""


class TargetVerdict(StrEnum):
    MET = "MET"
    NOT_MET = "NOT_MET"
    NOT_EVALUATED = "NOT_EVALUATED"


@dataclass(frozen=True, slots=True)
class TargetStatement:
    verdict: TargetVerdict
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, TargetVerdict):
            raise RecordError("verdict must be a TargetVerdict")
        if not self.reason or not self.reason.strip():
            raise RecordError("every target statement needs a reason")


@dataclass(frozen=True, slots=True)
class ModelRef:
    model_id: str
    revision: str
    checkpoint_sha256: str | None  # None only for a synthetic stand-in
    licence_ref: str
    is_synthetic_stand_in: bool
    vocabulary_id: str


@dataclass(frozen=True, slots=True)
class DataRef:
    dataset_id: str | None
    dataset_revision: str | None
    manifest_sha256: str | None
    split: str | None
    reciters: tuple[int | str, ...]
    clip_count: int
    audio_licence_status: str | None  # e.g. "D-043 P-R (user-reported)"
    annotation_sha256: str | None  # manual reference file, if scored against one


@dataclass(frozen=True, slots=True)
class RunRecord:
    run_id: str
    created_at: str  # ISO 8601, supplied by the caller
    purpose: RunPurpose
    data_kind: DataKind | None
    model: ModelRef
    data: DataRef
    mapping_id: str
    inventory_id: str
    parameters: Mapping[str, object]  # aligner, tracker, chunking and scoring parameters
    scoring_parameters: Mapping[str, object] | None  # None: not scored at scoring points
    config_hash: str | None  # frozen-configuration hash (S6 §11.3)
    seed: int | None
    hardware: str
    code_file_hashes: Mapping[str, str]
    duration_s: float
    metrics: Mapping[str, object]
    limitations: tuple[str, ...]
    accuracy_target: TargetStatement
    latency_target: TargetStatement
    used_for_tuning: bool
    end_to_end_latency_measured: bool
    test_authorization_hash: str | None = None
    notes: str = ""
    schema_version: str = field(default=RECORD_SCHEMA_VERSION)

    def __post_init__(self) -> None:
        _check_record(self)

    @property
    def label(self) -> str:
        return PURPOSE_LABEL[self.purpose]

    def to_json_dict(self) -> dict[str, object]:
        model = self.model
        data = self.data
        return {
            "schema_version": self.schema_version,
            "label": self.label,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "purpose": self.purpose.value,
            "data_kind": self.data_kind.value if self.data_kind else None,
            "model": {
                "model_id": model.model_id,
                "revision": model.revision,
                "checkpoint_sha256": model.checkpoint_sha256,
                "licence_ref": model.licence_ref,
                "is_synthetic_stand_in": model.is_synthetic_stand_in,
                "vocabulary_id": model.vocabulary_id,
            },
            "data": {
                "dataset_id": data.dataset_id,
                "dataset_revision": data.dataset_revision,
                "manifest_sha256": data.manifest_sha256,
                "split": data.split,
                "reciters": list(data.reciters),
                "clip_count": data.clip_count,
                "audio_licence_status": data.audio_licence_status,
                "annotation_sha256": data.annotation_sha256,
            },
            "mapping_id": self.mapping_id,
            "inventory_id": self.inventory_id,
            "parameters": dict(self.parameters),
            "scoring_parameters": (
                dict(self.scoring_parameters) if self.scoring_parameters is not None else None
            ),
            "config_hash": self.config_hash,
            "test_authorization_hash": self.test_authorization_hash,
            "seed": self.seed,
            "hardware": self.hardware,
            "code_file_hashes": dict(sorted(self.code_file_hashes.items())),
            "duration_s": self.duration_s,
            "metrics": dict(self.metrics),
            "limitations": list(self.limitations),
            "targets": {
                "position_accuracy_85": {
                    "verdict": self.accuracy_target.verdict.value,
                    "reason": self.accuracy_target.reason,
                },
                "latency_d026": {
                    "verdict": self.latency_target.verdict.value,
                    "reason": self.latency_target.reason,
                },
            },
            "used_for_tuning": self.used_for_tuning,
            "end_to_end_latency_measured": self.end_to_end_latency_measured,
            "notes": self.notes,
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.to_json_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def _json_safe(value: object, where: str) -> None:
    if value is None or isinstance(value, bool | str | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RecordError(f"{where}: numbers must be finite")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise RecordError(f"{where}: object keys must be text")
            _json_safe(item, f"{where}.{key}")
        return
    if isinstance(value, list | tuple):
        for i, item in enumerate(value):
            _json_safe(item, f"{where}[{i}]")
        return
    raise RecordError(f"{where}: {type(value).__name__} is not allowed in a run record (no audio)")


def _required(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise RecordError(f"{name} is required")


def _check_record(r: RunRecord) -> None:
    if not _RUN_ID.match(r.run_id or ""):
        raise RecordError("run_id: 3-80 characters of letters, digits, '.', '_' or '-'")
    for name in ("created_at", "hardware", "mapping_id", "inventory_id"):
        _required(getattr(r, name), name)
    _required(r.model.model_id, "model.model_id")
    _required(r.model.licence_ref, "model.licence_ref")
    _required(r.model.vocabulary_id, "model.vocabulary_id")
    if not isinstance(r.purpose, RunPurpose):
        raise RecordError("purpose must be a RunPurpose")
    if r.data_kind is not PURPOSE_DATA_KIND[r.purpose]:
        raise RecordError(
            f"purpose {r.purpose.value} requires data kind {PURPOSE_DATA_KIND[r.purpose]}"
        )
    if not r.code_file_hashes or any(not _SHA256.match(h) for h in r.code_file_hashes.values()):
        raise RecordError("code_file_hashes must map files to SHA-256 values")
    if r.duration_s < 0 or r.data.clip_count < 0:
        raise RecordError("duration_s and clip_count must be >= 0")
    for name, value in (("parameters", r.parameters), ("metrics", r.metrics)):
        _json_safe(value, name)
    if r.scoring_parameters is not None:
        _json_safe(r.scoring_parameters, "scoring_parameters")
    if r.seed is not None and (isinstance(r.seed, bool) or not isinstance(r.seed, int)):
        raise RecordError("seed must be an integer or None")

    synthetic = r.purpose is RunPurpose.SYNTHETIC_LOGIC_TEST
    if synthetic:
        if any(isinstance(x, int) and not isinstance(x, bool) for x in r.data.reciters):
            raise RecordError("a synthetic record can't list manifest reciter numbers")
    else:
        if r.model.is_synthetic_stand_in:
            raise RecordError("a stand-in model can only produce a SYNTHETIC_LOGIC_TEST record")
        if not r.model.checkpoint_sha256 or not _SHA256.match(r.model.checkpoint_sha256):
            raise RecordError("a real run must record the checkpoint SHA-256")
        for name in ("dataset_id", "dataset_revision", "split", "audio_licence_status"):
            _required(getattr(r.data, name), f"data.{name}")
        if not r.data.manifest_sha256 or not _SHA256.match(r.data.manifest_sha256):
            raise RecordError("a real run must record the manifest SHA-256")
        expected_split = {
            RunPurpose.TRAINING_RECITER_DIAGNOSTIC: "train",
            RunPurpose.VALIDATION_DIAGNOSTIC: "validation",
            RunPurpose.FROZEN_TEST: "test",
        }[r.purpose]
        if r.data.split != expected_split:
            raise RecordError(f"a {r.purpose.value} record must use the {expected_split} split")

    if r.purpose is not RunPurpose.VALIDATION_DIAGNOSTIC and r.used_for_tuning:
        raise RecordError("only validation diagnostics may be used for tuning (D-043, S6 §11)")

    if r.purpose is RunPurpose.FROZEN_TEST:
        if not r.config_hash or not _SHA256.match(r.config_hash):
            raise RecordError("a test record needs its frozen configuration hash")
        if r.test_authorization_hash != r.config_hash:
            raise RecordError("the test authorization must be for this configuration hash")
    elif r.test_authorization_hash is not None:
        raise RecordError("only a FROZEN_TEST record carries a test authorization")

    if r.accuracy_target.verdict is not TargetVerdict.NOT_EVALUATED:
        if r.purpose is not RunPurpose.FROZEN_TEST:
            raise RecordError("the 85% target is evaluated only by a FROZEN_TEST run")
        if not r.data.annotation_sha256 or not _SHA256.match(r.data.annotation_sha256):
            raise RecordError("the 85% target needs a manual annotation set (D-040)")
        if r.scoring_parameters is None:
            raise RecordError("the 85% target needs the scoring parameters used")
    if r.latency_target.verdict is not TargetVerdict.NOT_EVALUATED:
        if not r.end_to_end_latency_measured or r.purpose is not RunPurpose.FROZEN_TEST:
            raise RecordError(
                "the D-026 target needs end-to-end latency measured in a FROZEN_TEST run"
            )


def _purpose_of(record: RunRecord | Mapping[str, object]) -> RunPurpose:
    if isinstance(record, RunRecord):
        return record.purpose
    try:
        return RunPurpose(record["purpose"])  # type: ignore[index]
    except (KeyError, ValueError, TypeError) as exc:
        raise RecordError("record has no valid purpose") from exc


def require_tuning_inputs(
    records: Sequence[RunRecord | Mapping[str, object]],
) -> list[RunRecord | Mapping[str, object]]:
    """Gate for any tuning or selection code: validation diagnostics only (S6 §11.1, D-043).

    Training smoke tests, synthetic runs and test runs are refused, so they can't influence a
    threshold, a hyperparameter or a model choice.
    """
    for record in records:
        purpose = _purpose_of(record)
        if purpose is not RunPurpose.VALIDATION_DIAGNOSTIC:
            raise RecordError(f"{purpose.value} records are never used for tuning or selection")
    return list(records)


def require_headline_input(record: RunRecord) -> RunRecord:
    """Gate for reporting against the 85% target: a FROZEN_TEST run with manual references."""
    if not isinstance(record, RunRecord):
        raise RecordError("headline reporting needs a checked RunRecord")
    if record.purpose is not RunPurpose.FROZEN_TEST or record.data_kind is not DataKind.TEST:
        raise RecordError(
            f"{record.purpose.value} records never contribute to the headline 85% result"
        )
    if not record.data.annotation_sha256 or record.scoring_parameters is None:
        raise RecordError("the headline needs a manual annotation set and scoring parameters")
    return record


OFFLINE_LATENCY_STATEMENT = TargetStatement(
    TargetVerdict.NOT_EVALUATED,
    "offline run: wall-clock timings only, not D-026 end-to-end chunk latency",
)


def not_evaluated(reason: str) -> TargetStatement:
    return TargetStatement(TargetVerdict.NOT_EVALUATED, reason)


def code_file_hashes(paths: Sequence[Path], root: Path) -> dict[str, str]:
    """SHA-256 of each code file, keyed by its path relative to ``root`` (forward slashes)."""
    root = Path(root)
    return {
        Path(p)
        .resolve()
        .relative_to(root.resolve())
        .as_posix(): hashlib.sha256(Path(p).read_bytes())
        .hexdigest()
        for p in paths
    }


def write_run_record(record: RunRecord, directory: Path) -> Path:
    """Write ``<run_id>.json`` under ``directory``; refuses to overwrite an existing record."""
    directory = Path(directory)
    path = directory / f"{record.run_id}.json"
    if path.exists():
        raise RecordError(f"{path} exists; run records are never overwritten")
    directory.mkdir(parents=True, exist_ok=True)
    payload = {**record.to_json_dict(), "digest": record.digest}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def read_run_record(path: Path) -> dict[str, object]:
    """Read a record and check its digest; the dict is returned as written."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = payload.pop("digest", None)
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != digest:
        raise RecordError(f"{path}: digest mismatch; the record was changed after writing")
    payload["digest"] = digest
    return payload
