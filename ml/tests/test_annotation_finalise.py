"""A-4 tool B (finalise): synthetic reference files and adjudication logs only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.acoustic.annotation import AnnotationError, AnnotationRules, ExpectedClip
from ml.acoustic.annotation_finalise import finalise, read_adjudication_log
from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose

RULES = AnnotationRules("e0-annotation-v1", 10, 150, 10)
GUARD = ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC)
A, B = "uid:4.0:089.0001", "uid:12.0:089.0002"
WORDS = ("89:1:1", "89:1:2", "89:1:3")
EXPECTED = {A: ExpectedClip(A, 4, WORDS, 1.5), B: ExpectedClip(B, 12, WORDS, 1.5)}


def _record(uid, reciter, bounds=(0.2, 0.6, 1.0, 1.4), annotator="ANN-1", merged=False):
    s, b1, b2, e = bounds
    return {
        "segment_uid": uid,
        "reciter_id": reciter,
        "duration_s": 1.5,
        "intervals": [
            {"start": 0.0, "end": s, "label": "PAUSE"},
            {"start": s, "end": b1, "label": WORDS[0], "merged_with_next": merged},
            {"start": b1, "end": b2, "label": WORDS[1]},
            {"start": b2, "end": e, "label": WORDS[2]},
            {"start": e, "end": 1.5, "label": "PAUSE"},
        ],
        "flags": [],
        "annotator": annotator,
        "reviewed_by": None,
        "protocol_version": "e0-annotation-v1",
    }


def _write(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _entry(uid=A, word="89:1:2", boundary="end", ann1=1.0, ann2=1.08, final=1.05, by="ADJ"):
    return {
        "segment_uid": uid,
        "word_id": word,
        "boundary": boundary,
        "ann1_s": ann1,
        "ann2_s": ann2,
        "final_s": final,
        "decided_by": by,
        "reason": "onset heard later",
    }


@pytest.fixture
def files(tmp_path):
    ann1 = _write(tmp_path / "ann1.jsonl", [_record(A, 4, merged=True), _record(B, 12)])
    return tmp_path, ann1


def _run(tmp_path, ann1, log_rows, **kw):
    log = _write(tmp_path / "log.jsonl", log_rows)
    return finalise(
        ann1,
        log,
        EXPECTED,
        rules=RULES,
        guard=kw.pop("guard", GUARD),
        out_path=tmp_path / "final.jsonl",
        audit_path=tmp_path / "audit.json",
        **kw,
    )


def _final(tmp_path):
    lines = (tmp_path / "final.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["segment_uid"]: r for r in map(json.loads, lines)}


def test_applies_log_moves_shared_edge_and_keeps_merged_flag(files):
    tmp_path, ann1 = files
    original = ann1.read_bytes()
    audit = _run(
        tmp_path, ann1, [_entry(), _entry(B, "89:1:1", "start", 0.2, 0.26, 0.25, "ANN-1+ANN-2")]
    )
    final = _final(tmp_path)
    ivs = final[A]["intervals"]
    assert ivs[2]["end"] == ivs[3]["start"] == 1.05  # end of 89:1:2 == start of 89:1:3
    assert ivs[1]["merged_with_next"] is True  # A-8 flag untouched
    assert final[A]["reviewed_by"] == "ADJ" and final[B]["reviewed_by"] == "ANN-2"
    assert final[B]["intervals"][0]["end"] == final[B]["intervals"][1]["start"] == 0.25
    assert audit["boundaries_moved"] == 2 and audit["decided_by"] == {"ANN-1+ANN-2": 1, "ADJ": 1}
    assert audit["inputs_unchanged"] and ann1.read_bytes() == original
    assert audit["usable_for_headline"] == 2
    assert (
        json.loads((tmp_path / "audit.json").read_text())["output_sha256"] == audit["output_sha256"]
    )


def test_empty_log_reproduces_ann1_records(files):
    tmp_path, ann1 = files
    audit = _run(tmp_path, ann1, [])
    assert audit["boundaries_moved"] == 0
    final = _final(tmp_path)
    assert final[A]["intervals"] == _record(A, 4, merged=True)["intervals"]


def test_output_and_audit_are_never_overwritten(files):
    tmp_path, ann1 = files
    _run(tmp_path, ann1, [])
    first = (tmp_path / "final.jsonl").read_bytes()
    with pytest.raises(AnnotationError, match="never overwritten"):
        _run(tmp_path, ann1, [_entry()])
    assert (tmp_path / "final.jsonl").read_bytes() == first


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (_entry(ann1=0.9), "ann1_s is not ANN-1's boundary"),
        (_entry(by="Jane"), "decided_by"),
        (_entry(final=1.055), "grid"),
        (_entry(boundary="middle"), "boundary must be"),
        (_entry(word="PAUSE"), "not PAUSE"),
        (_entry(uid="uid:9:x"), "not in ANN-1's file"),
        (_entry(word="89:1:1", boundary="start", ann1=0.2, final=0.2) | {"reason": " "}, "reason"),
        (_entry(final=1.5), "after adjudication"),  # would swallow 89:1:3
        (_entry(word="89:1:3", ann1=1.4, final=1.5), "after adjudication"),  # empty final PAUSE
    ],
)
def test_bad_log_lines_refuse_everything(files, entry, message):
    tmp_path, ann1 = files
    with pytest.raises(AnnotationError, match=message):
        _run(tmp_path, ann1, [entry])
    assert not (tmp_path / "final.jsonl").exists() and not (tmp_path / "audit.json").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_extra_or_missing_log_fields_are_refused(tmp_path):
    log = _write(tmp_path / "log.jsonl", [{k: v for k, v in _entry().items() if k != "reason"}])
    with pytest.raises(AnnotationError, match="fields must be exactly"):
        read_adjudication_log(log, RULES)


def test_same_physical_boundary_cannot_be_decided_twice(files):
    tmp_path, ann1 = files
    twice = [_entry(), _entry(word="89:1:3", boundary="start", ann1=1.0, final=1.03)]
    with pytest.raises(AnnotationError, match="decided on line 1"):
        _run(tmp_path, ann1, twice)


def test_first_start_and_last_end_never_move(tmp_path):
    rec = _record(A, 4)
    rec["intervals"] = rec["intervals"][1:4]  # no PAUSE at either end
    rec["intervals"][0]["start"] = 0.0
    rec["intervals"][-1]["end"] = 1.5
    ann1 = _write(tmp_path / "ann1.jsonl", [rec, _record(B, 12)])
    with pytest.raises(AnnotationError, match="never move"):
        _run(tmp_path, ann1, [_entry(word="89:1:1", boundary="start", ann1=0.0, final=0.05)])


def test_ann2_cross_check(files):
    tmp_path, ann1 = files
    ann2 = _write(
        tmp_path / "ann2.jsonl", [_record(A, 4, (0.2, 0.6, 1.08, 1.4), annotator="ANN-2")]
    )
    _run(tmp_path, ann1, [_entry()], ann2_path=ann2)
    assert _final(tmp_path)[B]["reviewed_by"] is None  # not in the overlap, no log line
    (tmp_path / "final.jsonl").unlink()
    (tmp_path / "audit.json").unlink()
    with pytest.raises(AnnotationError, match="ann2_s is not ANN-2's boundary"):
        _run(tmp_path, ann1, [_entry(ann2=1.2)], ann2_path=ann2)


def test_invalid_ann1_file_is_refused(tmp_path):
    ann1 = _write(tmp_path / "ann1.jsonl", [_record(A, 4)])  # clip B missing
    with pytest.raises(AnnotationError, match="have no record"):
        _run(tmp_path, ann1, [])
    ann1 = _write(tmp_path / "ann1.jsonl", [_record(A, 4, annotator="ANN-2"), _record(B, 12)])
    with pytest.raises(AnnotationError, match="annotator ANN-1"):
        _run(tmp_path, ann1, [])


def test_test_reciter_clip_is_refused(tmp_path):
    expected = {A: ExpectedClip(A, 1, WORDS, 1.5)}  # reciter 1 is a test reciter
    ann1 = _write(tmp_path / "ann1.jsonl", [_record(A, 1)])
    log = _write(tmp_path / "log.jsonl", [])
    with pytest.raises(ClipAccessRefused):
        finalise(
            ann1,
            log,
            expected,
            rules=RULES,
            guard=GUARD,
            out_path=tmp_path / "f.jsonl",
            audit_path=tmp_path / "a.json",
        )
