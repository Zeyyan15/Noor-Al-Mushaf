"""E0-2: test-reciter guard (``ml/acoustic/run_guard.py``) and its use in the E0 runner.

Synthetic only: no audio, no model. ``samples`` callables raise if called, which proves a
refused clip is refused before any audio would be read.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml.acoustic.e0_runner import E0Clip, E0Runner
from ml.acoustic.metrics import DataKind
from ml.acoustic.protocol_stats import TestRunLog
from ml.acoustic.run_guard import (
    ClipAccessGuard,
    ClipAccessRefused,
    RunPurpose,
    TestRunAuthorization,
)
from ml.data.mualem_split import SPLIT_RECITERS
from ml.tests.test_acoustic_e0_runner import MAPPING, ScriptedModel, fatiha_frames, frame
from ml.tests.tracking_script import passage

HASH = "ab" * 32
TEST = SPLIT_RECITERS["test"]
VALIDATION = SPLIT_RECITERS["validation"]
TRAIN = SPLIT_RECITERS["train"]


def _never() -> np.ndarray:
    raise AssertionError("samples were read for a refused clip")


def authorization(tmp_path, config_hash: str = HASH) -> TestRunAuthorization:
    log = TestRunLog(tmp_path / "test_runs.json")
    log.register(config_hash=config_hash, hardware="synthetic", audio_licence_status="synthetic")
    return TestRunAuthorization.from_log(
        log, config_hash=config_hash, authorized_by="user", approval_ref="synthetic-test"
    )


# -- the guard alone ---------------------------------------------------------------------------


@pytest.mark.parametrize("reciter", TEST)
@pytest.mark.parametrize(
    "purpose",
    [
        RunPurpose.SYNTHETIC_LOGIC_TEST,
        RunPurpose.TRAINING_RECITER_DIAGNOSTIC,
        RunPurpose.VALIDATION_DIAGNOSTIC,
    ],
)
def test_every_test_reciter_is_refused_outside_a_frozen_test_run(purpose, reciter):
    guard = ClipAccessGuard(purpose)
    guard.open_run()
    with pytest.raises(ClipAccessRefused):
        guard.check(reciter)


def test_synthetic_guard_takes_synthetic_labels_only():
    guard = ClipAccessGuard.synthetic()
    guard.check("synthetic-r1")
    for bad in (4, 1, 0, "r1", "4", True):
        with pytest.raises(ClipAccessRefused):
            guard.check(bad)
    assert guard.data_kind is DataKind.SYNTHETIC
    assert "not a measure of real model accuracy" in guard.label


def test_validation_guard_takes_validation_reciters_only():
    guard = ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC)
    for reciter in VALIDATION:
        guard.check(reciter)
    for bad in (*TEST, TRAIN[0], 99, "synthetic-r1", True):
        with pytest.raises(ClipAccessRefused):
            guard.check(bad)
    with pytest.raises(ClipAccessRefused, match="test reciter"):
        guard.check(TEST[0])


def test_training_diagnostic_guard_takes_training_reciters_only_and_has_no_data_kind():
    guard = ClipAccessGuard(RunPurpose.TRAINING_RECITER_DIAGNOSTIC)
    for reciter in TRAIN:
        guard.check(reciter)
    for bad in (*VALIDATION, *TEST):
        with pytest.raises(ClipAccessRefused):
            guard.check(bad)
    assert guard.data_kind is None
    assert "never used for threshold tuning" in guard.label


def test_frozen_test_needs_a_registered_authorization(tmp_path):
    with pytest.raises(ClipAccessRefused, match="TestRunAuthorization"):
        ClipAccessGuard(RunPurpose.FROZEN_TEST)
    log = TestRunLog(tmp_path / "log.json")
    with pytest.raises(ClipAccessRefused, match="not registered"):
        TestRunAuthorization.from_log(
            log, config_hash=HASH, authorized_by="user", approval_ref="G19"
        )
    log.register(config_hash=HASH, hardware="h", audio_licence_status="s")
    with pytest.raises(ClipAccessRefused, match="SHA-256"):
        TestRunAuthorization.from_log(log, config_hash="abc", authorized_by="u", approval_ref="G")
    for who, ref in (("", "G19"), ("user", " ")):
        with pytest.raises(ClipAccessRefused, match="required"):
            TestRunAuthorization.from_log(
                log, config_hash=HASH, authorized_by=who, approval_ref=ref
            )
    with pytest.raises(ClipAccessRefused, match="not registered"):
        TestRunAuthorization.from_log(
            log, config_hash="cd" * 32, authorized_by="user", approval_ref="G19"
        )
    with pytest.raises(ValueError, match="only meaningful"):
        ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC, authorization(tmp_path / "x"))


def test_frozen_test_guard_opens_one_run_and_takes_test_reciters_only(tmp_path):
    guard = ClipAccessGuard(RunPurpose.FROZEN_TEST, authorization(tmp_path))
    with pytest.raises(ClipAccessRefused, match="inside the one authorized run"):
        guard.check(TEST[0])
    guard.open_run()
    for reciter in TEST:
        guard.check(reciter)
    for bad in (VALIDATION[0], TRAIN[0], "synthetic-r1"):
        with pytest.raises(ClipAccessRefused):
            guard.check(bad)
    guard.close_run()
    with pytest.raises(ClipAccessRefused):
        guard.check(TEST[0])
    with pytest.raises(ClipAccessRefused, match="already opened"):
        guard.open_run()


# -- the guard in the E0 runner ---------------------------------------------------------------


def model():
    return ScriptedModel(fatiha_frames())


def test_runner_without_guard_is_synthetic_only():
    with pytest.raises(ClipAccessRefused, match="explicit ClipAccessGuard"):
        E0Runner(model(), MAPPING, data_kind=DataKind.VALIDATION)
    with pytest.raises(ClipAccessRefused, match="does not match"):
        E0Runner(
            model(),
            MAPPING,
            data_kind=DataKind.SYNTHETIC,
            guard=ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC),
        )


def test_runner_takes_training_diagnostics_only_with_no_data_kind():
    """Training smoke tests are never labelled SYNTHETIC, VALIDATION or TEST."""
    for kind in DataKind:
        with pytest.raises(ClipAccessRefused, match="does not match"):
            E0Runner(
                model(),
                MAPPING,
                data_kind=kind,
                guard=ClipAccessGuard(RunPurpose.TRAINING_RECITER_DIAGNOSTIC),
            )
    runner = E0Runner(
        model(),
        MAPPING,
        data_kind=None,
        guard=ClipAccessGuard(RunPurpose.TRAINING_RECITER_DIAGNOSTIC),
    )
    record = runner.run_clip(
        E0Clip("tr", TRAIN[0], passage(1, 1, 1, 7), lambda: np.zeros(16_000, dtype=np.float32))
    )
    assert record.purpose is RunPurpose.TRAINING_RECITER_DIAGNOSTIC and record.data_kind is None
    with pytest.raises(ClipAccessRefused):
        E0Runner(model(), MAPPING, data_kind=None)  # no guard: synthetic only


@pytest.mark.parametrize("reciter", [*TEST, *VALIDATION, TRAIN[0]])
def test_synthetic_runner_refuses_real_reciters_before_reading_samples(reciter):
    runner = E0Runner(model(), MAPPING, data_kind=DataKind.SYNTHETIC)
    with pytest.raises(ClipAccessRefused):
        runner.run_clip(E0Clip("c", reciter, passage(1, 1, 1, 7), _never))


@pytest.mark.parametrize("reciter", TEST)
def test_validation_runner_refuses_test_reciters_before_reading_samples(reciter):
    runner = E0Runner(
        model(),
        MAPPING,
        data_kind=DataKind.VALIDATION,
        guard=ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC),
    )
    with pytest.raises(ClipAccessRefused, match="test reciter"):
        runner.run_clip(E0Clip("c", reciter, passage(1, 1, 1, 7), _never))


def test_run_checks_every_clip_before_reading_any_samples():
    runner = E0Runner(
        model(),
        MAPPING,
        data_kind=DataKind.VALIDATION,
        guard=ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC),
    )
    p = passage(1, 1, 1, 7)
    clips = [E0Clip("ok", VALIDATION[0], p, _never), E0Clip("bad", TEST[0], p, _never)]
    with pytest.raises(ClipAccessRefused):
        runner.run(clips)  # the good clip's samples are never read either


def test_frozen_test_runner_runs_once_inside_run(tmp_path):
    guard = ClipAccessGuard(RunPurpose.FROZEN_TEST, authorization(tmp_path))
    runner = E0Runner(model(), MAPPING, data_kind=DataKind.TEST, guard=guard)
    p = passage(1, 1, 1, 7)
    clip = E0Clip("t", TEST[0], p, lambda: np.zeros(16_000, dtype=np.float32))
    with pytest.raises(ClipAccessRefused):
        runner.run_clip(clip)  # outside run(): refused
    records = runner.run([clip])
    assert records[0].purpose is RunPurpose.FROZEN_TEST
    assert records[0].data_kind is DataKind.TEST
    with pytest.raises(ClipAccessRefused, match="already opened"):
        runner.run([clip])


def test_synthetic_records_carry_their_purpose():
    runner = E0Runner(ScriptedModel([frame("<pad>")] * 30), MAPPING, data_kind=DataKind.SYNTHETIC)
    record = runner.run_clip(
        E0Clip("s", "synthetic-r1", passage(1, 1, 1, 7), lambda: np.zeros(160, dtype=np.float32))
    )
    assert record.purpose is RunPurpose.SYNTHETIC_LOGIC_TEST
