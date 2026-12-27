"""A-4 tool A (temporary WAV export): synthetic clips and an injected sample source only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.acoustic.annotation import ExpectedClip
from ml.acoustic.annotation_export import (
    MANIFEST_NAME,
    ExportClip,
    ExportError,
    delete_export,
    export_clips,
    plan_export,
    verify_export,
)
from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose

sf = pytest.importorskip("soundfile")

VAL = ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC)
UID = "obadx/muaalem-annotated-v3@rev:{m}:{s}"


def _clip(reciter: int = 4, moshaf: str = "4.0", seg: str = "079.0034", dur: float = 0.5):
    return ExportClip(UID.format(m=moshaf, s=seg), reciter, moshaf, seg, dur)


def _tone(clip: ExportClip) -> np.ndarray:
    n = round(clip.sheet_duration_s * 16_000)
    return (0.1 * np.sin(np.arange(n) / 10.0)).astype(np.float32)


def _export(tmp_path: Path, clips, samples=_tone, **kw) -> Path:
    args = {
        "interim_dir": tmp_path / "interim",
        "run_id": "run-1",
        "guard": VAL,
        "duration_tolerance_s": 0.01,
        "provenance": {"selection_sha256": "x"},
    }
    args.update(kw)
    return export_clips(clips, samples, **args)


def test_export_writes_checked_16k_mono_pcm16_and_manifest(tmp_path):
    clips = [_clip(), _clip(12, "12.0", "080.0001", 0.75)]
    run_dir = _export(tmp_path, clips)
    assert run_dir == tmp_path / "interim" / "annotation-run-1"
    manifest = json.loads((run_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["file_count"] == 2 and manifest["approval_ref"] == "D-046 (A-3)"
    for entry, clip in zip(manifest["files"], clips, strict=True):
        assert entry["segment_uid"] == clip.segment_uid  # exact ID preserved
        assert entry["reciter_id"] == clip.reciter_id and entry["moshaf_id"] == clip.moshaf_id
        info = sf.info(str(run_dir / entry["file"]))
        assert (info.samplerate, info.channels, info.subtype) == (16_000, 1, "PCM_16")
        assert info.frames == entry["samples"] == round(clip.sheet_duration_s * 16_000)
    assert verify_export(run_dir, expected_count=2)["ok"] is True
    assert "display_text" not in json.dumps(manifest)  # no Arabic text in the manifest


def test_existing_run_folder_is_never_overwritten(tmp_path):
    run_dir = _export(tmp_path, [_clip()])
    before = (run_dir / MANIFEST_NAME).read_bytes()
    with pytest.raises(ExportError, match="never overwritten"):
        _export(tmp_path, [_clip()])
    assert (run_dir / MANIFEST_NAME).read_bytes() == before


def test_test_reciter_is_refused_before_any_audio_is_read(tmp_path):
    calls = []

    def spy(clip):
        calls.append(clip)
        return _tone(clip)

    with pytest.raises(ClipAccessRefused):
        _export(tmp_path, [_clip(), _clip(1, "1.0", "078.0001")], samples=spy)
    assert calls == []  # guard runs over every clip first
    assert not (tmp_path / "interim" / "annotation-run-1").exists()


def test_only_validation_purpose_may_export(tmp_path):
    with pytest.raises(ExportError, match="validation clips only"):
        _export(tmp_path, [_clip()], guard=ClipAccessGuard.synthetic())


def test_duration_mismatch_aborts_and_removes_everything(tmp_path):
    def short(clip):
        return np.zeros(4000, dtype=np.float32)  # 0.25 s, sheet says 0.5 s

    with pytest.raises(ExportError, match="sheet says"):
        _export(tmp_path, [_clip()], samples=short)
    assert not (tmp_path / "interim" / "annotation-run-1").exists()


def test_bad_samples_and_run_ids_are_refused(tmp_path):
    with pytest.raises(ExportError, match="mono"):
        _export(tmp_path, [_clip()], samples=lambda c: np.zeros((2, 8000), dtype=np.float32))
    with pytest.raises(ExportError, match="run_id"):
        _export(tmp_path, [_clip()], run_id="../x")
    with pytest.raises(ExportError, match="no clips"):
        _export(tmp_path, [])


def test_verify_detects_changed_extra_and_missing_files(tmp_path):
    run_dir = _export(tmp_path, [_clip(), _clip(12, "12.0", "080.0001")])
    wav = sorted(run_dir.glob("*.wav"))
    sf.write(str(wav[0]), np.zeros(8000, dtype=np.float32), 16_000, subtype="PCM_16")
    with pytest.raises(ExportError, match="SHA-256 changed"):
        verify_export(run_dir)
    wav[1].unlink()
    with pytest.raises(ExportError, match="differ"):
        verify_export(run_dir)


def _sheet(uid, reciter=4, dur=0.5):
    return ExpectedClip(uid, reciter, ("79:34:1",), dur)


def _row(uid, reciter=4, moshaf="4.0", seg="079.0034"):
    return {"segment_uid": uid, "reciter_id": reciter, "moshaf_id": moshaf, "segment_index": seg}


def test_plan_matches_selection_sheets_and_manifest():
    uid = UID.format(m="4.0", s="079.0034")
    plan = plan_export(
        {"clips": [{"segment_uid": uid, "reciter_id": 4}]}, {uid: _sheet(uid)}, {uid: _row(uid)}
    )
    assert plan == [ExportClip(uid, 4, "4.0", "079.0034", 0.5)]
    assert plan[0].file_name == "r04_m4.0_079.0034.wav"


@pytest.mark.parametrize(
    ("sheets", "rows", "message"),
    [
        ({}, "row", "no clip sheet"),
        ("sheet", "none", "not in the split manifest"),
        ("sheet", "row12", "reciter differs"),
    ],
)
def test_plan_refuses_any_mismatch(sheets, rows, message):
    uid = UID.format(m="4.0", s="079.0034")
    sheets = {uid: _sheet(uid)} if sheets == "sheet" else sheets
    rows = {"row": {uid: _row(uid)}, "row12": {uid: _row(uid, reciter=12)}, "none": {}}[rows]
    with pytest.raises(ExportError, match=message):
        plan_export({"clips": [{"segment_uid": uid, "reciter_id": 4}]}, sheets, rows)


def test_plan_refuses_repeated_clip():
    uid = UID.format(m="4.0", s="079.0034")
    item = {"segment_uid": uid, "reciter_id": 4}
    with pytest.raises(ExportError, match="repeated"):
        plan_export({"clips": [item, item]}, {uid: _sheet(uid)}, {uid: _row(uid)})


def test_delete_removes_folder_and_logs_roles_only(tmp_path):
    run_dir = _export(tmp_path, [_clip()])
    log = tmp_path / "deletions.jsonl"
    with pytest.raises(ExportError, match="role"):
        delete_export(
            run_dir,
            interim_dir=tmp_path / "interim",
            deletion_log=log,
            who="Jane Doe",
            reason="done",
        )
    assert run_dir.exists()
    record = delete_export(
        run_dir,
        interim_dir=tmp_path / "interim",
        deletion_log=log,
        who="operator",
        reason="annotation finished",
    )
    assert not run_dir.exists()
    assert record["file_count"] == 2 and "D-042" in record["approval_ref"]
    assert json.loads(log.read_text(encoding="utf-8").strip())["who"] == "operator"


def test_delete_refuses_folders_outside_interim(tmp_path):
    other = tmp_path / "annotation-x"
    other.mkdir()
    with pytest.raises(ExportError, match="directly under"):
        delete_export(
            other,
            interim_dir=tmp_path / "interim",
            deletion_log=tmp_path / "d.jsonl",
            who="operator",
            reason="x",
        )
    assert other.exists()


# -- D-051 handover to an encrypted USB drive --------------------------------------------------

from ml.acoustic.annotation_export import (  # noqa: E402
    handover,
    handovers_open,
    record_external_deletion,
)


def _handover(tmp_path, run_dir, **kw):
    args = {
        "transfer_log": tmp_path / "transfers.jsonl",
        "destination_label": "USB-1",
        "encrypted_drive_confirmed": True,
        "who": "operator",
    }
    args.update(kw)
    return handover(run_dir, tmp_path / "usb", **args)


def test_handover_copies_verifies_and_records(tmp_path):
    run_dir = _export(tmp_path, [_clip(), _clip(12, "12.0", "080.0001")])
    record = _handover(tmp_path, run_dir)
    copy = tmp_path / "usb" / run_dir.name
    assert verify_export(copy, expected_count=2)["ok"] is True
    assert record["kind"] == "handover" and record["approval_ref"] == "D-051"
    assert record["file_count"] == 3 and record["encrypted_drive_confirmed"] is True
    assert handovers_open(tmp_path / "transfers.jsonl") == [("run-1", "USB-1")]
    log = (tmp_path / "transfers.jsonl").read_text(encoding="utf-8")
    assert "segment_uid" not in log and ".wav" not in log  # no clip IDs or file names, no audio


def test_handover_needs_encryption_confirmation_roles_and_no_overwrite(tmp_path):
    run_dir = _export(tmp_path, [_clip()])
    with pytest.raises(ExportError, match="encrypted USB"):
        _handover(tmp_path, run_dir, encrypted_drive_confirmed=False)
    with pytest.raises(ExportError, match="role"):
        _handover(tmp_path, run_dir, who="Jane Doe")
    with pytest.raises(ExportError, match="device label"):
        _handover(tmp_path, run_dir, destination_label="../cloud")
    assert not (tmp_path / "usb").exists() and not (tmp_path / "transfers.jsonl").exists()
    _handover(tmp_path, run_dir)
    with pytest.raises(ExportError, match="never overwrites"):
        _handover(tmp_path, run_dir)


def test_project_copy_is_not_deleted_while_a_handover_is_open(tmp_path):
    run_dir = _export(tmp_path, [_clip()])
    log = tmp_path / "transfers.jsonl"
    _handover(tmp_path, run_dir)
    kw = {
        "interim_dir": tmp_path / "interim",
        "deletion_log": tmp_path / "d.jsonl",
        "who": "operator",
        "reason": "done",
        "transfer_log": log,
    }
    with pytest.raises(ExportError, match="no recorded deletion yet"):
        delete_export(run_dir, **kw)
    assert run_dir.exists()
    with pytest.raises(ExportError, match="what was deleted"):
        record_external_deletion(
            transfer_log=log, run_id="run-1", destination_label="USB-1", who="ANN-1", details=" "
        )
    record_external_deletion(
        transfer_log=log,
        run_id="run-1",
        destination_label="USB-1",
        who="ANN-1",
        details="USB copy and annotation computer copy deleted",
    )
    assert handovers_open(log) == []
    with pytest.raises(ExportError, match="no open handover"):
        record_external_deletion(
            transfer_log=log,
            run_id="run-1",
            destination_label="USB-1",
            who="ANN-1",
            details="again",
        )
    delete_export(run_dir, **kw)
    assert not run_dir.exists()
