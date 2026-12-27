"""E0 prep: S6 statistics fixed by approved decisions (``ml/acoustic/protocol_stats.py``).

Made-up inputs only. Some tests label made-up units ``VALIDATION`` purely to exercise the
interval code, which refuses ``SYNTHETIC`` data by design; no result here describes a model.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pytest

from ml.acoustic.metrics import DataKind
from ml.acoustic.protocol_stats import (
    SMALL_CELL_MIN_UNITS,
    TestRunLog,
    TestRunRefused,
    Unit,
    bootstrap_interval,
    frozen_config_hash,
    grouped_rate,
    latency_summary,
    letter_error_rate,
    nearest_rank_percentile,
    real_time_factor,
)

FATHA = "\u064e"


def test_ler_removes_diacritics_from_both_sides():
    ref = ["\u0628", FATHA, "\u0645"]
    hyp = ["\u0628", "\u0645", "\u064f"]
    report = letter_error_rate(ref, hyp, data_kind=DataKind.SYNTHETIC)
    assert report.unit_error_rate == 0.0
    wrong = letter_error_rate(ref, ["\u062a", "\u0645"], data_kind=DataKind.SYNTHETIC)
    assert wrong.unit_error_rate == pytest.approx(0.5)


def test_nearest_rank():
    values = list(range(1, 11))
    assert nearest_rank_percentile(values, 50) == 5
    assert nearest_rank_percentile(values, 95) == 10
    assert nearest_rank_percentile(values, 10) == 1
    assert nearest_rank_percentile([7.0], 99) == 7.0
    assert nearest_rank_percentile([3, 1, 2], 100) == 3
    for bad in (0, 101, -1):
        with pytest.raises(ValueError):
            nearest_rank_percentile(values, bad)
    with pytest.raises(ValueError):
        nearest_rank_percentile([], 50)
    with pytest.raises(ValueError):
        nearest_rank_percentile([1.0, math.inf], 50)


def test_nearest_rank_never_interpolates():
    assert nearest_rank_percentile([10, 20], 50) == 10
    assert nearest_rank_percentile([10, 20], 51) == 20


def test_latency_summary_requires_a_note():
    summary = latency_summary([5, 1, 9, 3], note="offline model + aligner, CPU")
    assert (summary.count, summary.p50_ms, summary.p95_ms, summary.max_ms) == (4, 3, 9, 9)
    with pytest.raises(ValueError, match="note"):
        latency_summary([1.0], note=" ")


def test_real_time_factor():
    assert real_time_factor(2.0, 4.0) == 0.5
    with pytest.raises(ValueError):
        real_time_factor(1.0, 0.0)


def units(spec: dict[str, list[int]], per_recording: int = 1) -> list[Unit]:
    out = []
    for group, outcomes in spec.items():
        for i, ok in enumerate(outcomes):
            out.append(Unit(group, f"{group}-r{i // per_recording}", bool(ok)))
    return out


def test_grouped_rate_micro_macro_worst_and_small_cells():
    data = units({"A": [1] * 30 + [0] * 10, "B": [1] * 5 + [0] * 5})
    g = grouped_rate(data, data_kind=DataKind.SYNTHETIC)
    assert g.units == 50
    assert g.micro == pytest.approx(35 / 50)
    assert g.macro == pytest.approx((30 / 40 + 5 / 10) / 2)
    assert g.worst.group == "B" and g.worst.small_sample
    assert [r.small_sample for r in g.groups] == [False, True]
    assert not g.small_sample
    with pytest.raises(ValueError):
        grouped_rate([], data_kind=DataKind.SYNTHETIC)


def test_no_interval_for_synthetic_or_small_cells():
    data = units({"A": [1, 0] * 40})
    assert (
        bootstrap_interval(data, scheme="reciter-cluster", seed=1, data_kind=DataKind.SYNTHETIC)
        is None
    )
    small = units({"A": [1] * (SMALL_CELL_MIN_UNITS - 1)})
    assert (
        bootstrap_interval(small, scheme="reciter-cluster", seed=1, data_kind=DataKind.VALIDATION)
        is None
    )


def test_bootstrap_is_reproducible_and_brackets_the_point():
    data = units({"r1": [1, 1, 0] * 10, "r2": [1, 0] * 15, "r3": [1] * 25 + [0] * 5})
    a = bootstrap_interval(
        data, scheme="units-within-reciter", seed=7, data_kind=DataKind.VALIDATION, resamples=2000
    )
    b = bootstrap_interval(
        data, scheme="units-within-reciter", seed=7, data_kind=DataKind.VALIDATION, resamples=2000
    )
    assert a == b
    assert a.low <= a.point <= a.high
    assert a.seed == 7 and a.resamples == 2000 and a.distinct_group_resamples is None


def test_cluster_counts_match_s6():
    four = units({f"r{i}": [1, 0] * 20 for i in range(4)})
    three = units({f"r{i}": [1, 0] * 20 for i in range(3)})
    c4 = bootstrap_interval(
        four, scheme="reciter-cluster", seed=3, data_kind=DataKind.TEST, resamples=500
    )
    c3 = bootstrap_interval(
        three, scheme="reciter-cluster", seed=3, data_kind=DataKind.VALIDATION, resamples=500
    )
    assert c4.distinct_group_resamples == 35 and c3.distinct_group_resamples == 10
    assert "coarse" in c4.note


def test_all_success_gives_a_degenerate_interval():
    data = units({"r1": [1] * 20, "r2": [1] * 20})
    ci = bootstrap_interval(
        data, scheme="reciter-cluster", seed=0, data_kind=DataKind.VALIDATION, resamples=300
    )
    assert (ci.low, ci.point, ci.high) == (1.0, 1.0, 1.0)


def test_recordings_are_resampled_together():
    # Each recording is all-correct or all-wrong; resampling by recording keeps rates in
    # steps of one recording (10 units), never splitting a recording.
    data = units(
        {"r1": [1] * 10 + [0] * 10 + [1] * 10, "r2": [0] * 10 + [1] * 10 + [1] * 10},
        per_recording=10,
    )
    ci = bootstrap_interval(
        data, scheme="units-within-reciter", seed=11, data_kind=DataKind.VALIDATION, resamples=400
    )
    assert round(ci.low * 60) % 10 == 0 and round(ci.high * 60) % 10 == 0


def test_bootstrap_argument_checks():
    data = units({"r1": [1] * 40})
    for kwargs in (dict(scheme="other", seed=1), dict(scheme="reciter-cluster", seed=True)):
        with pytest.raises(ValueError):
            bootstrap_interval(data, data_kind=DataKind.VALIDATION, **kwargs)


FIELDS = dict(
    checkpoint_sha256="c" * 64,
    inventory_id="ar-letters-v1",
    parameters={"tau": 0.5, "mu": 0.1},
    code_file_hashes={"ml/acoustic/x.py": "a" * 64},
    s5_input_digest="d" * 64,
    manifest_sha256="1578140a",
    dataset_revision="8e3fe50e",
)


def test_frozen_hash_is_stable_and_sensitive():
    h = frozen_config_hash(**FIELDS)
    assert h == frozen_config_hash(**{**FIELDS, "parameters": {"mu": 0.1, "tau": 0.5}})
    assert h != frozen_config_hash(**{**FIELDS, "parameters": {"tau": 0.6, "mu": 0.1}})
    for name in ("checkpoint_sha256", "manifest_sha256"):
        with pytest.raises(ValueError, match=name):
            frozen_config_hash(**{**FIELDS, name: ""})
    with pytest.raises(ValueError):
        frozen_config_hash(**{**FIELDS, "code_file_hashes": {}})


def test_one_test_run_per_frozen_configuration(tmp_path):
    log = TestRunLog(tmp_path / "runs.json", clock=lambda: datetime(2026, 12, 25, tzinfo=UTC))
    entry = log.register(
        config_hash="h1", hardware="laptop CPU", audio_licence_status="P-R recorded"
    )
    assert entry["data_kind"] == "TEST" and entry["date"].startswith("2026-12-25")
    with pytest.raises(TestRunRefused, match="already"):
        log.register(config_hash="h1", hardware="laptop CPU", audio_licence_status="P-R recorded")
    log.register(config_hash="h2", hardware="laptop CPU", audio_licence_status="P-R recorded")
    assert [e["config_hash"] for e in json.loads((tmp_path / "runs.json").read_text())] == [
        "h1",
        "h2",
    ]
    with pytest.raises(TestRunRefused, match="audio_licence_status"):
        log.register(config_hash="h3", hardware="x", audio_licence_status="")
