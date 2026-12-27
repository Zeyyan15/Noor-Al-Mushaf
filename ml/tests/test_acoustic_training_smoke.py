"""Training-reciter smoke tests stay out of evaluation (``training_smoke``, ``D-043`` (3)).

Synthetic frames through the offline runner under a TRAINING_RECITER_DIAGNOSTIC guard: no
audio, no model. Proves smoke results can't enter headline evaluation, tuning or a frozen test
report, and that the frozen S4 code is not involved in labelling them.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ml.acoustic.e0_runner import E0Clip, E0Runner
from ml.acoustic.experiment_record import (
    OFFLINE_LATENCY_STATEMENT,
    RecordError,
    TargetStatement,
    TargetVerdict,
    require_headline_input,
    require_tuning_inputs,
)
from ml.acoustic.letter_units import SEPARATOR, word_units
from ml.acoustic.metrics import DataKind, position_tracking_quality, unit_error_rate
from ml.acoustic.protocol_stats import grouped_rate
from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose
from ml.acoustic.scoring_points import (
    PredictionTiming,
    ScheduleSpec,
    ScoringError,
    ScoringParameters,
    ScoringPointClassifier,
    decisions_from_timeline,
    summarise,
)
from ml.acoustic.training_smoke import SmokeTestError, training_smoke_report
from ml.data.mualem_split import SPLIT_RECITERS
from ml.tests.test_acoustic_e0_runner import MAPPING, ScriptedModel, fatiha_frames
from ml.tests.test_acoustic_experiment_record import H, frozen_test, real_data, validation
from ml.tests.test_acoustic_scoring_points import FATIHA, _fatiha_reference

TRAIN = SPLIT_RECITERS["train"]


def smoke_runner() -> E0Runner:
    return E0Runner(
        ScriptedModel(fatiha_frames()),
        MAPPING,
        data_kind=None,
        guard=ClipAccessGuard(RunPurpose.TRAINING_RECITER_DIAGNOSTIC),
    )


def smoke_record(reciter: int = TRAIN[0]):
    clip = E0Clip("tr-1", reciter, FATIHA, lambda: np.zeros(16_000, dtype=np.float32))
    return smoke_runner().run_clip(clip)


def fatiha_units() -> list[str]:
    out: list[str] = []
    for w in FATIHA.words:
        if out:
            out.append(SEPARATOR)
        out.extend(word_units(w.display_text))
    return out


def test_smoke_report_is_labelled_and_has_no_accuracy_figures():
    report = training_smoke_report([smoke_record()], {"tr-1": fatiha_units()})
    assert report.label.startswith("Training-reciter diagnostics")
    assert "Not evidence of generalisation" in report.note
    assert report.headline_eligible is False and report.tuning_eligible is False
    assert "not a manual reference" in report.reference_kind
    assert report.diagnostic_letter_error_rate == 0.0  # the script spells Al-Fatiha exactly
    assert report.real_time_factor is not None
    for name in ("accuracy", "coverage", "false_confirmation_rate", "confirmed_only_accuracy"):
        assert not hasattr(report, name)
    assert report.lines()[0] == report.label


def test_smoke_records_have_no_s4_data_kind_so_s4_and_headline_code_refuse_them():
    record = smoke_record()
    assert record.data_kind is None
    with pytest.raises(ValueError, match="data_kind"):
        unit_error_rate(["a"], ["a"], data_kind=record.data_kind)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="data_kind"):
        position_tracking_quality([], [], data_kind=record.data_kind)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="data_kind"):
        grouped_rate([], data_kind=record.data_kind)  # type: ignore[arg-type]
    scoring = ScoringParameters(
        schedule=ScheduleSpec.word_midpoints(),
        prediction_timing=PredictionTiming.AUDIO_TIME,
        near_tolerance_words=None,
    )
    points = ScoringPointClassifier(
        FATIHA, parameters=scoring, unscored_positions=()
    ).classify_clip(_fatiha_reference(), decisions_from_timeline(record.timeline))
    with pytest.raises(ScoringError, match="data_kind"):
        summarise(points, data_kind=record.data_kind, parameters=scoring)  # type: ignore[arg-type]


@pytest.mark.parametrize("reciter", [*SPLIT_RECITERS["validation"], *SPLIT_RECITERS["test"]])
def test_smoke_runs_take_training_reciters_only(reciter):
    with pytest.raises(ClipAccessRefused):
        smoke_record(reciter)


def test_smoke_report_refuses_records_from_other_purposes():
    synthetic = E0Runner(ScriptedModel(fatiha_frames()), MAPPING, data_kind=DataKind.SYNTHETIC)
    record = synthetic.run_clip(
        E0Clip("tr-1", "synthetic-r1", FATIHA, lambda: np.zeros(16_000, dtype=np.float32))
    )
    with pytest.raises(SmokeTestError, match="not a training smoke test"):
        training_smoke_report([record], {"tr-1": fatiha_units()})
    relabelled = dataclasses.replace(smoke_record(), data_kind=DataKind.VALIDATION)
    with pytest.raises(SmokeTestError, match="no S4 data kind"):
        training_smoke_report([relabelled], {"tr-1": fatiha_units()})
    with pytest.raises(SmokeTestError, match="not a training reciter"):
        training_smoke_report([dataclasses.replace(smoke_record(), reciter_id=4)], {"tr-1": []})
    with pytest.raises(SmokeTestError, match="no reference units"):
        training_smoke_report([smoke_record()], {})


def training_record(**changes):
    base = dict(
        run_id="e0-train-smoke-0001",
        purpose=RunPurpose.TRAINING_RECITER_DIAGNOSTIC,
        data_kind=None,
        data=real_data("train"),
    )
    base.update(changes)
    return validation(**base)


def test_training_smoke_records_never_enter_tuning():
    record = training_record()
    with pytest.raises(RecordError, match="never used for tuning"):
        require_tuning_inputs([validation(), record])
    with pytest.raises(RecordError, match="never used for tuning"):
        require_tuning_inputs([record.to_json_dict()])
    with pytest.raises(RecordError, match="only validation"):
        training_record(used_for_tuning=True)
    assert require_tuning_inputs([validation()])  # validation diagnostics are allowed


def test_training_smoke_records_never_enter_the_headline_or_claim_a_target():
    with pytest.raises(RecordError, match="never contribute to the headline"):
        require_headline_input(training_record())
    with pytest.raises(RecordError, match="only by a FROZEN_TEST"):
        training_record(accuracy_target=TargetStatement(TargetVerdict.MET, "smoke looked fine"))
    with pytest.raises(RecordError, match="end-to-end latency"):
        training_record(latency_target=TargetStatement(TargetVerdict.MET, "fast"))
    assert training_record().latency_target == OFFLINE_LATENCY_STATEMENT


def test_frozen_test_reporting_refuses_training_data():
    with pytest.raises(RecordError, match="test split"):
        frozen_test(data=real_data("train", annotation=H))
    with pytest.raises(RecordError, match="requires data kind"):
        frozen_test(data_kind=None)
    scoring = {"schedule": {"kind": "FIXED_GRID"}, "near_tolerance_words": None}
    assert require_headline_input(frozen_test(scoring_parameters=scoring))
    with pytest.raises(RecordError, match="manual annotation"):
        require_headline_input(frozen_test())  # no scoring parameters
    with pytest.raises(RecordError, match="never contribute"):
        require_headline_input(validation())
