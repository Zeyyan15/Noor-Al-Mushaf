"""S6 protocol statistics that approved decisions fully define (E0 preparation).

Implements only the parts of ``docs/S6_EVALUATION_PROTOCOL.md`` §14 whose rules are
already approved under ``D-040``:

- §14 item 5: the **LER** helper (letters only, diacritics removed from both sides; §3.1).
- §14 item 6: **grouping**, micro (pooled) and macro (mean of per-group values) and the
  worst group, with the **small-cell flag** for fewer than 30 scored units (D-S6-2, D-S6-8).
- §14 item 7: **bootstrap percentile intervals**, both schemes of §10 (units within
  reciter, resampled by recording; and the reciter cluster), B = 10,000 by default and a
  required, recorded seed (D-S6-8). No interval for synthetic data or small cells.
- §14 item 8, part: **nearest-rank percentiles** (D-S6-7) and the real-time factor. The
  backlog test and the warm-up length are OPEN (S6 §16) and are not implemented.
- §14 item 9: the **frozen-configuration hash** (§11.3) and a **one-test-run-per-hash** log
  (§11.4).

Not implemented, because S6 leaves them open: the scoring-time schedule (Q1a, Q1b), the
near tolerance (Q15), outcome classification that depends on them, the FCR limits (Q2),
and calibration. Pure functions plus one explicit JSON log file; no audio, no model.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml.acoustic.file_lock import ExclusiveFileLock, atomic_write_text
from ml.acoustic.letter_units import letters_only
from ml.acoustic.metrics import DataKind, UnitErrorReport, unit_error_rate

SMALL_CELL_MIN_UNITS = 30  # D-S6-8
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000  # D-S6-8


# -- §14 item 5: LER ---------------------------------------------------------------------------


def letter_error_rate(
    reference_units: Sequence[str],
    hypothesis_units: Sequence[str],
    *,
    data_kind: DataKind,
) -> UnitErrorReport:
    """LER: CER after removing diacritic units from **both** sides (S6 §3.1).

    For ``ar-letters-v1`` units this equals CER. Blank and separator handling are those of
    S4 ``unit_error_rate`` (separator excluded).
    """
    return unit_error_rate(
        letters_only(list(reference_units)),
        letters_only(list(hypothesis_units)),
        data_kind=data_kind,
    )


# -- §14 item 8 (part): percentiles and real-time factor ---------------------------------------


def nearest_rank_percentile(values: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile (D-S6-7): the ceil(p/100 * n)-th smallest value, no interpolation."""
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("no values")
    if any(not math.isfinite(v) for v in data):
        raise ValueError("values must be finite")
    rank = math.ceil(percentile / 100 * len(data))
    return data[max(rank, 1) - 1]


@dataclass(frozen=True, slots=True)
class LatencySummary:
    count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    note: str


def latency_summary(values_ms: Sequence[float], *, note: str) -> LatencySummary:
    """p50, p95, p99 and max by nearest rank (S6 §8.3). ``note`` must say what was timed."""
    if not note.strip():
        raise ValueError("note must say what was timed (e.g. 'offline model + aligner, CPU')")
    return LatencySummary(
        count=len(values_ms),
        p50_ms=nearest_rank_percentile(values_ms, 50),
        p95_ms=nearest_rank_percentile(values_ms, 95),
        p99_ms=nearest_rank_percentile(values_ms, 99),
        max_ms=max(float(v) for v in values_ms),
        note=note,
    )


def real_time_factor(processing_seconds: float, audio_seconds: float) -> float:
    """Processing time / audio duration (below 1 means faster than real time)."""
    if audio_seconds <= 0 or processing_seconds < 0:
        raise ValueError("audio_seconds must be > 0 and processing_seconds >= 0")
    return processing_seconds / audio_seconds


# -- §14 item 6: grouping ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Unit:
    """One scored unit (a scoring point, clip or chunk) for a proportion metric."""

    group: Hashable  # e.g. reciter id
    recording: Hashable  # units from one recording are resampled together (S6 §10)
    success: bool


@dataclass(frozen=True, slots=True)
class GroupRate:
    group: Hashable
    units: int
    successes: int
    small_sample: bool

    @property
    def rate(self) -> float:
        return self.successes / self.units


@dataclass(frozen=True, slots=True)
class GroupedRate:
    """Micro (pooled), macro (mean of groups) and worst group, with sample counts."""

    data_kind: DataKind
    units: int
    groups: tuple[GroupRate, ...]
    micro: float
    macro: float
    worst: GroupRate
    small_sample: bool  # the pooled cell itself has fewer than 30 units


def grouped_rate(units: Sequence[Unit], *, data_kind: DataKind) -> GroupedRate:
    """Group a proportion by ``Unit.group`` (S6 §9). Every cell carries its count and flag."""
    if not isinstance(data_kind, DataKind):
        raise ValueError("data_kind must be a DataKind")
    if not units:
        raise ValueError("no units")
    by_group: dict[Hashable, list[bool]] = {}
    for u in units:
        by_group.setdefault(u.group, []).append(bool(u.success))
    rates = tuple(
        GroupRate(g, len(v), sum(v), len(v) < SMALL_CELL_MIN_UNITS)
        for g, v in sorted(by_group.items(), key=lambda kv: str(kv[0]))
    )
    total = len(units)
    micro = sum(r.successes for r in rates) / total
    macro = sum(r.rate for r in rates) / len(rates)
    worst = min(rates, key=lambda r: (r.rate, str(r.group)))
    return GroupedRate(data_kind, total, rates, micro, macro, worst, total < SMALL_CELL_MIN_UNITS)


# -- §14 item 7: bootstrap intervals -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    scheme: str  # "units-within-reciter" or "reciter-cluster"
    point: float
    low: float
    high: float
    resamples: int
    seed: int
    groups: int
    distinct_group_resamples: int | None  # cluster scheme only: C(2g-1, g)
    note: str


def _group_recordings(units: Sequence[Unit]) -> dict[Hashable, dict[Hashable, list[bool]]]:
    out: dict[Hashable, dict[Hashable, list[bool]]] = {}
    for u in units:
        out.setdefault(u.group, {}).setdefault(u.recording, []).append(bool(u.success))
    return out


def bootstrap_interval(
    units: Sequence[Unit],
    *,
    scheme: str,
    seed: int,
    data_kind: DataKind,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = 0.95,
) -> BootstrapInterval | None:
    """Percentile bootstrap interval of the pooled rate (S6 §10, D-S6-8).

    ``units-within-reciter``: reciters fixed; recordings resampled with replacement inside
    each reciter (units of a recording stay together). ``reciter-cluster``: reciters
    resampled with replacement, then recordings within each drawn reciter.

    Returns ``None`` (no interval) for synthetic data and for fewer than 30 units, as S6
    requires. The seed is required so every interval can be reproduced.
    """
    if scheme not in ("units-within-reciter", "reciter-cluster"):
        raise ValueError("scheme must be 'units-within-reciter' or 'reciter-cluster'")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an int and recorded with the result")
    if resamples < 1 or not 0 < confidence < 1:
        raise ValueError("resamples must be >= 1 and confidence in (0, 1)")
    if not isinstance(data_kind, DataKind):
        raise ValueError("data_kind must be a DataKind")
    if data_kind is DataKind.SYNTHETIC or len(units) < SMALL_CELL_MIN_UNITS:
        return None

    nested = _group_recordings(units)
    groups = sorted(nested, key=str)
    # Per reciter: array of (successes, units) per recording.
    per_group = {
        g: np.array(
            [[sum(v), len(v)] for _, v in sorted(nested[g].items(), key=lambda kv: str(kv[0]))]
        )
        for g in groups
    }
    rng = np.random.default_rng(seed)
    stats = np.empty(resamples)
    for b in range(resamples):
        if scheme == "units-within-reciter":
            drawn = groups
        else:
            drawn = [groups[int(i)] for i in rng.integers(0, len(groups), len(groups))]
        succ = 0
        tot = 0
        for g in drawn:
            recs = per_group[g]
            pick = rng.integers(0, len(recs), len(recs))
            succ += int(recs[pick, 0].sum())
            tot += int(recs[pick, 1].sum())
        stats[b] = succ / tot
    alpha = (1 - confidence) / 2
    point = sum(u.success for u in units) / len(units)
    g = len(groups)
    distinct = math.comb(2 * g - 1, g) if scheme == "reciter-cluster" else None
    note = (
        f"{g} reciters: only {distinct} distinct reciter resamples; the interval is coarse"
        if distinct is not None
        else "sampling noise for these reciters only"
    )
    return BootstrapInterval(
        scheme=scheme,
        point=point,
        low=float(np.quantile(stats, alpha)),
        high=float(np.quantile(stats, 1 - alpha)),
        resamples=resamples,
        seed=seed,
        groups=g,
        distinct_group_resamples=distinct,
        note=note,
    )


# -- §14 item 9: frozen configuration and test-run log ---------------------------------------------


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_config_hash(
    *,
    checkpoint_sha256: str,
    inventory_id: str,
    parameters: Mapping[str, object],
    code_file_hashes: Mapping[str, str],
    s5_input_digest: str,
    manifest_sha256: str,
    dataset_revision: str,
) -> str:
    """SHA-256 over every S6 §11.3 component, as canonical JSON. All fields are required."""
    fields = {
        "checkpoint_sha256": checkpoint_sha256,
        "inventory_id": inventory_id,
        "s5_input_digest": s5_input_digest,
        "manifest_sha256": manifest_sha256,
        "dataset_revision": dataset_revision,
    }
    for name, value in fields.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} is required")
    if not code_file_hashes:
        raise ValueError("code_file_hashes is required")
    payload = {
        **fields,
        "parameters": parameters,
        "code_file_hashes": dict(sorted(code_file_hashes.items())),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class TestRunRefused(RuntimeError):
    """A second test run of one frozen configuration, or a run without its required fields."""

    __test__ = False  # not a pytest test class


class TestRunLog:
    """Append-only JSON log enforcing one test run per frozen configuration (S6 §11.4).

    Registration is serialised across processes by an exclusive lock file
    (``<log>.lock``, ``ml.acoustic.file_lock``) and written by atomic replacement, so two
    processes can't both register one hash, or lose each other's entries.
    """

    __test__ = False  # not a pytest test class

    LOCK_TIMEOUT_S = 10.0

    def __init__(self, path: Path, *, clock: Callable[[], datetime] | None = None) -> None:
        self.path = Path(path)
        self._clock = clock or (lambda: datetime.now(UTC))

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def entries(self) -> list[dict]:
        with ExclusiveFileLock(self.lock_path, timeout_s=self.LOCK_TIMEOUT_S):
            return self._read()

    def register(self, *, config_hash: str, hardware: str, audio_licence_status: str) -> dict:
        """Record a test run before it starts; refuses a repeated hash or empty fields."""
        for name, value in (
            ("config_hash", config_hash),
            ("hardware", hardware),
            ("audio_licence_status", audio_licence_status),
        ):
            if not isinstance(value, str) or not value.strip():
                raise TestRunRefused(f"{name} is required")
        with ExclusiveFileLock(self.lock_path, timeout_s=self.LOCK_TIMEOUT_S):
            entries = self._read()
            if any(e["config_hash"] == config_hash for e in entries):
                raise TestRunRefused("this frozen configuration already had its one test run")
            entry = {
                "config_hash": config_hash,
                "date": self._clock().isoformat(),
                "hardware": hardware,
                "data_kind": DataKind.TEST.value,
                "audio_licence_status": audio_licence_status,
            }
            entries.append(entry)
            atomic_write_text(self.path, json.dumps(entries, indent=2, ensure_ascii=False))
        return entry
