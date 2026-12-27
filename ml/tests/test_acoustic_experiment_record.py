"""E0-4: experiment run records (``ml/acoustic/experiment_record.py``).

Checks that records can't be mislabelled: synthetic runs can't pass as real ones, diagnostics
can't carry target claims, and test records need their frozen hash. All inputs are made up.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from ml.acoustic.e0_runner import E0Clip, E0Runner
from ml.acoustic.experiment_record import (
    OFFLINE_LATENCY_STATEMENT,
    DataRef,
    ModelRef,
    RecordError,
    RunRecord,
    TargetStatement,
    TargetVerdict,
    code_file_hashes,
    not_evaluated,
    read_run_record,
    write_run_record,
)
from ml.acoustic.metrics import DataKind
from ml.acoustic.run_guard import RunPurpose
from ml.acoustic.scoring_points import (
    PredictionTiming,
    ScheduleSpec,
    ScoringParameters,
    ScoringPointClassifier,
    decisions_from_timeline,
    summarise,
)
from ml.tests.test_acoustic_e0_runner import MAPPING, ScriptedModel, fatiha_frames
from ml.tests.test_acoustic_scoring_points import FATIHA, _fatiha_reference

H = "a" * 64
STAND_IN = ModelRef("synthetic-stand-in", "synthetic", None, "synthetic (no model)", True, "v")
REAL = ModelRef("m/real", "ae71c69", H, "E0 review §13", False, "v")
SYNTH_DATA = DataRef(None, None, None, None, ("synthetic-r1",), 1, None, None)


def real_data(split: str, annotation: str | None = None) -> DataRef:
    return DataRef(
        "obadx/muaalem-annotated-v3", "8e3fe50e", H, split, (4,), 3, "D-043 P-R", annotation
    )


def synthetic(**changes) -> RunRecord:
    fields = dict(
        run_id="e0-synthetic-0001",
        created_at="2026-12-26T00:00:00+00:00",
        purpose=RunPurpose.SYNTHETIC_LOGIC_TEST,
        data_kind=DataKind.SYNTHETIC,
        model=STAND_IN,
        data=SYNTH_DATA,
        mapping_id="map",
        inventory_id="ar-letters-v1",
        parameters={"chunk_ms": 500},
        scoring_parameters=None,
        config_hash=None,
        seed=None,
        hardware="synthetic",
        code_file_hashes={"ml/acoustic/e0_runner.py": H},
        duration_s=0.1,
        metrics={"accuracy": 0.5},
        limitations=("synthetic",),
        accuracy_target=not_evaluated("synthetic inputs"),
        latency_target=OFFLINE_LATENCY_STATEMENT,
        used_for_tuning=False,
        end_to_end_latency_measured=False,
    )
    fields.update(changes)
    return RunRecord(**fields)


def validation(**changes) -> RunRecord:
    base = dict(
        run_id="e0-val-0001",
        purpose=RunPurpose.VALIDATION_DIAGNOSTIC,
        data_kind=DataKind.VALIDATION,
        model=REAL,
        data=real_data("validation"),
    )
    base.update(changes)
    return synthetic(**base)


def test_synthetic_record_round_trips_with_its_label(tmp_path):
    record = synthetic()
    path = write_run_record(record, tmp_path)
    data = read_run_record(path)
    assert data["label"].startswith("SYNTHETIC logic test")
    assert data["purpose"] == "SYNTHETIC_LOGIC_TEST" and data["data_kind"] == "SYNTHETIC"
    assert data["targets"]["position_accuracy_85"]["verdict"] == "NOT_EVALUATED"
    with pytest.raises(RecordError, match="never overwritten"):
        write_run_record(record, tmp_path)


def test_tampering_is_detected(tmp_path):
    path = write_run_record(synthetic(), tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["metrics"]["accuracy"] = 0.99
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RecordError, match="digest mismatch"):
        read_run_record(path)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"data_kind": DataKind.VALIDATION}, "requires data kind"),
        ({"data": dataclasses.replace(SYNTH_DATA, reciters=(4,))}, "manifest reciter"),
        ({"run_id": "x"}, "run_id"),
        ({"hardware": " "}, "hardware"),
        ({"code_file_hashes": {}}, "code_file_hashes"),
        ({"metrics": {"audio": b"\x00\x01"}}, "bytes is not allowed"),
        ({"metrics": {"logits": np.zeros(3)}}, "ndarray is not allowed"),
        ({"metrics": {"x": float("nan")}}, "finite"),
        ({"used_for_tuning": True}, "only validation"),
        ({"test_authorization_hash": H}, "only a FROZEN_TEST"),
    ],
)
def test_synthetic_record_refusals(changes, message):
    with pytest.raises(RecordError, match=message):
        synthetic(**changes)


def test_stand_in_model_can_never_make_a_real_record():
    for purpose, kind, split in (
        (RunPurpose.VALIDATION_DIAGNOSTIC, DataKind.VALIDATION, "validation"),
        (RunPurpose.TRAINING_RECITER_DIAGNOSTIC, None, "train"),
    ):
        with pytest.raises(RecordError, match="stand-in"):
            synthetic(purpose=purpose, data_kind=kind, model=STAND_IN, data=real_data(split))


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"data": real_data("test")}, "validation split"),
        ({"data": dataclasses.replace(real_data("validation"), manifest_sha256=None)}, "manifest"),
        (
            {"data": dataclasses.replace(real_data("validation"), audio_licence_status="")},
            "licence",
        ),
        ({"model": dataclasses.replace(REAL, checkpoint_sha256=None)}, "checkpoint"),
    ],
)
def test_validation_record_refusals(changes, message):
    with pytest.raises(RecordError, match=message):
        validation(**changes)


def test_validation_record_may_be_used_for_tuning_but_claims_no_target():
    assert validation(used_for_tuning=True).used_for_tuning
    with pytest.raises(RecordError, match="only by a FROZEN_TEST"):
        validation(accuracy_target=TargetStatement(TargetVerdict.MET, "looks good"))


def test_training_reciter_diagnostics_are_labelled_and_never_tune():
    kw = dict(
        purpose=RunPurpose.TRAINING_RECITER_DIAGNOSTIC, data_kind=None, data=real_data("train")
    )
    record = validation(**kw)
    assert "Training-reciter diagnostics" in record.to_json_dict()["label"]
    with pytest.raises(RecordError, match="only validation"):
        validation(**kw, used_for_tuning=True)
    with pytest.raises(RecordError, match="requires data kind"):
        validation(**{**kw, "data_kind": DataKind.VALIDATION})


def frozen_test(**changes) -> RunRecord:
    base = dict(
        run_id="e0-test-0001",
        purpose=RunPurpose.FROZEN_TEST,
        data_kind=DataKind.TEST,
        data=real_data("test", annotation=H),
        config_hash=H,
        test_authorization_hash=H,
    )
    base.update(changes)
    return validation(**base)


def test_frozen_test_record_rules():
    assert frozen_test().config_hash == H
    with pytest.raises(RecordError, match="frozen configuration hash"):
        frozen_test(config_hash=None)
    with pytest.raises(RecordError, match="authorization"):
        frozen_test(test_authorization_hash="b" * 64)
    met = TargetStatement(TargetVerdict.MET, "computed on the manual test set")
    with pytest.raises(RecordError, match="manual annotation"):
        frozen_test(data=real_data("test"), accuracy_target=met)
    with pytest.raises(RecordError, match="scoring parameters"):
        frozen_test(accuracy_target=met)
    scoring = {"schedule": {"kind": "FIXED_GRID"}, "near_tolerance_words": None}
    assert frozen_test(accuracy_target=met, scoring_parameters=scoring).accuracy_target.verdict is (
        TargetVerdict.MET
    )
    with pytest.raises(RecordError, match="end-to-end latency"):
        frozen_test(latency_target=TargetStatement(TargetVerdict.MET, "fast"))


def test_target_statements_need_a_reason():
    with pytest.raises(RecordError):
        TargetStatement(TargetVerdict.NOT_EVALUATED, " ")


def test_code_file_hashes_are_relative_and_stable(tmp_path):
    f = tmp_path / "pkg" / "a.py"
    f.parent.mkdir()
    f.write_text("x = 1\n", encoding="utf-8")
    hashes = code_file_hashes([f], tmp_path)
    assert list(hashes) == ["pkg/a.py"] and len(hashes["pkg/a.py"]) == 64


def test_offline_runner_and_scoring_feed_a_synthetic_record(tmp_path):
    record = E0Runner(
        ScriptedModel(fatiha_frames()), MAPPING, data_kind=DataKind.SYNTHETIC
    ).run_clip(
        E0Clip("synthetic-fatiha", "synthetic-r1", FATIHA, lambda: np.zeros(16_000, np.float32))
    )
    scoring = ScoringParameters(
        schedule=ScheduleSpec.word_midpoints(),
        prediction_timing=PredictionTiming.AUDIO_TIME,
        near_tolerance_words=None,
    )
    points = ScoringPointClassifier(
        FATIHA, parameters=scoring, unscored_positions=()
    ).classify_clip(_fatiha_reference(), decisions_from_timeline(record.timeline))
    summary = summarise(points, data_kind=record.data_kind, parameters=scoring)
    run = synthetic(
        scoring_parameters=scoring.to_dict(),
        metrics={
            "chunk_level_word_position_accuracy": summary.accuracy,
            "coverage": summary.coverage,
            "d027_violations": summary.d027_violations,
        },
    )
    data = read_run_record(write_run_record(run, tmp_path))
    assert data["purpose"] == record.purpose.value == "SYNTHETIC_LOGIC_TEST"
    assert data["scoring_parameters"]["near_tolerance_words"] is None
