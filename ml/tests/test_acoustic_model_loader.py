"""E0-5: model-loader interface (``ml/acoustic/model_loader.py``).

No real weights are read, and nothing is downloaded. Weight files here are a few bytes of made-up
data with matching checksums; the real loader is only driven as far as its refusals and its
lazy runtime import (PyTorch / Transformers are not installed, gate G8).
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json

import numpy as np
import pytest

from ml.acoustic.ctc_vocab import jonatasgrosman_vocabulary
from ml.acoustic.e0_runner import CtcAcousticModel, E0Clip, E0Runner
from ml.acoustic.metrics import DataKind
from ml.acoustic.model_loader import (
    JONATASGROSMAN_XLSR53_AR_SAFETENSORS as C1,
)
from ml.acoustic.model_loader import (
    ModelLoadRefused,
    ModelRuntimeUnavailable,
    ModelSource,
    SourceApproval,
    SyntheticStandInLoader,
    TransformersCtcLoader,
    check_vocabulary,
    synthetic_source,
    verify_weight_file,
)
from ml.acoustic.run_guard import RunPurpose
from ml.tests.test_acoustic_e0_runner import MAPPING, fatiha_frames
from ml.tests.tracking_script import passage
from ml.tracking.vocabulary import ProviderKind

VOCAB = jonatasgrosman_vocabulary()
FAKE = b"synthetic weights, not a model"


def fake_dir(tmp_path, *, extra: dict[str, bytes] | None = None, vocab=None):
    (tmp_path / "model.safetensors").write_bytes(FAKE)
    vocab = vocab if vocab is not None else {t: i for i, t in enumerate(VOCAB.tokens)}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    for name, data in (extra or {}).items():
        (tmp_path / name).write_bytes(data)
    return tmp_path


def approved(**changes) -> ModelSource:
    fields = {
        "weight_sha256": hashlib.sha256(FAKE).hexdigest(),
        "weight_size_bytes": len(FAKE),
        "approval": SourceApproval.APPROVED_FOR_RESEARCH_INFERENCE,
        "approval_ref": "synthetic-test",
    }
    fields.update(changes)
    return dataclasses.replace(C1, **fields)


# -- the draft register entry --------------------------------------------------------------------


def test_c1_entry_is_pinned_and_approved_for_research_inference_only():
    assert C1.approval is SourceApproval.APPROVED_FOR_RESEARCH_INFERENCE
    assert C1.approval_ref == "D-044"
    assert "non-commercial research inference only" in C1.licence_ref
    assert C1.revision == "ae71c69fe9d7915f59ead525811e2e2b27e925b7"
    assert C1.weight_file == "model.safetensors"
    assert C1.weight_sha256 == "cd27beaeca075a61db1fef13dbdd369a94f5d404cad5046d6818ccf1afabbe8a"
    assert C1.weight_size_bytes == 1_262_016_532
    assert C1.vocabulary_id == VOCAB.vocabulary_id == MAPPING.vocabulary.vocabulary_id


def test_pending_source_is_refused_before_touching_the_disk(tmp_path):
    pending = dataclasses.replace(C1, approval=SourceApproval.PENDING, approval_ref=None)
    with pytest.raises(ModelLoadRefused, match="PENDING"):
        TransformersCtcLoader(VOCAB).load(pending, tmp_path / "does-not-exist")


def test_approved_c1_still_needs_the_pinned_files_on_disk(tmp_path):
    # Approval (D-044) does not download anything: with no local files the load is refused.
    with pytest.raises(ModelLoadRefused, match="not a local model directory"):
        TransformersCtcLoader(VOCAB).load(C1, tmp_path / "does-not-exist")


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"revision": "main"}, "40-character"),
        ({"weight_sha256": "abc"}, "SHA-256"),
        ({"weight_size_bytes": 0}, "positive"),
        ({"approval_ref": None}, "name its approval"),
        ({"licence_ref": ""}, "licence_ref"),
    ],
)
def test_source_fields_are_checked(changes, message):
    with pytest.raises(ValueError, match=message):
        approved(**changes)


# -- file checks ---------------------------------------------------------------------------------


def test_verified_file_passes(tmp_path):
    assert verify_weight_file(approved(), fake_dir(tmp_path)).name == "model.safetensors"


@pytest.mark.parametrize(
    "source_changes,extra,message",
    [
        ({"weight_file": "pytorch_model.bin"}, None, "pickle formats are refused"),
        ({}, {"pytorch_model.bin": b"x"}, "pickle weight files present"),
        ({}, {"model.pt": b"x"}, "pickle weight files present"),
        ({"weight_size_bytes": len(FAKE) + 1}, None, "bytes"),
        ({"weight_sha256": "f" * 64}, None, "SHA-256 does not match"),
    ],
)
def test_file_refusals(tmp_path, source_changes, extra, message):
    with pytest.raises(ModelLoadRefused, match=message):
        verify_weight_file(approved(**source_changes), fake_dir(tmp_path, extra=extra))


def test_missing_directory_or_file_is_refused_and_nothing_is_downloaded(tmp_path):
    with pytest.raises(ModelLoadRefused, match="nothing is downloaded"):
        verify_weight_file(approved(), tmp_path / "absent")
    with pytest.raises(ModelLoadRefused, match="missing"):
        verify_weight_file(approved(), tmp_path)


def test_vocabulary_must_match_column_for_column():
    good = {t: i for i, t in enumerate(VOCAB.tokens)}
    check_vocabulary(good, VOCAB)
    swapped = dict(good)
    a, b = VOCAB.tokens[5], VOCAB.tokens[6]
    swapped[a], swapped[b] = good[b], good[a]
    for bad in (swapped, {**good, "<extra>": len(good) + 3}, {}):
        with pytest.raises(ModelLoadRefused):
            check_vocabulary(bad, VOCAB)


def test_real_loader_checks_vocabulary_before_the_runtime(tmp_path):
    bad_vocab = {t: i for i, t in enumerate(reversed(VOCAB.tokens))}
    with pytest.raises(ModelLoadRefused, match="vocab.json does not match"):
        TransformersCtcLoader(VOCAB).load(approved(), fake_dir(tmp_path, vocab=bad_vocab))


@pytest.mark.skipif(importlib.util.find_spec("torch") is not None, reason="runtime installed")
def test_real_loader_stops_at_the_missing_runtime_after_all_checks(tmp_path):
    with pytest.raises(ModelRuntimeUnavailable, match="G8"):
        TransformersCtcLoader(VOCAB).load(approved(), fake_dir(tmp_path))


def test_module_does_not_import_the_runtime_at_import_time():
    import ml.acoustic.model_loader as module

    source = open(module.__file__, encoding="utf-8").read()
    top_level = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert not any("torch" in line or "transformers" in line for line in top_level)
    assert "use_safetensors=True" in source and "local_files_only=True" in source


# -- synthetic stand-in ------------------------------------------------------------------------


def test_stand_in_loader_builds_only_synthetic_scripted_models():
    frames = np.vstack(fatiha_frames()).astype(np.float32)
    loader = SyntheticStandInLoader(lambda samples: frames, VOCAB)
    model = loader.load(synthetic_source(VOCAB, frame_shift_ms=20.0))
    assert isinstance(model, CtcAcousticModel)
    assert model.info.provider_kind is ProviderKind.SCRIPTED
    for source in (C1, approved()):
        with pytest.raises(ModelLoadRefused, match="SYNTHETIC sources only"):
            loader.load(source)


def test_stand_in_model_runs_through_the_offline_runner():
    frames = np.vstack(fatiha_frames()).astype(np.float32)
    model = SyntheticStandInLoader(lambda samples: frames, VOCAB).load(
        synthetic_source(VOCAB, frame_shift_ms=20.0)
    )
    p = passage(1, 1, 1, 7)
    record = E0Runner(model, MAPPING, data_kind=DataKind.SYNTHETIC).run_clip(
        E0Clip("s", "synthetic-r1", p, lambda: np.zeros(16_000, dtype=np.float32))
    )
    assert record.purpose is RunPurpose.SYNTHETIC_LOGIC_TEST
    assert max(record.confirmed_positions) == p.total_words - 1


def test_c1_entry_matches_the_d044_decision_record():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "docs" / "DECISIONS.md").read_text(
        encoding="utf-8"
    )
    row = next(line for line in text.splitlines() if line.startswith("| 2026-12-26 | D-044 |"))
    assert row.rstrip().endswith("| Approved (user, 2026-12-26) |")
    assert C1.model_id in row and C1.revision in row and C1.weight_sha256 in row
    assert f"{C1.weight_size_bytes:,}" in row
    assert C1.weight_file == "model.safetensors" and "pickle" in row.lower()
    assert "non-commercial academic research inference only" in row
