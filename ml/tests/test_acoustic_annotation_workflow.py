"""Annotation workflow helpers and commands (``ml/acoustic/annotation_workflow.py``).

SYNTHETIC label files only: no audio exists or is read. Reciter numbers here are metadata labels
used to exercise the access guard. The rule values passed (10 ms, 150 ms, tolerances, agreement
levels) are test inputs: the protocol's values await A-1 and A-5.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ml.acoustic.annotation import (
    AnnotationError,
    ExpectedClip,
    SelectedClip,
    SelectionManifest,
    Stratum,
)
from ml.acoustic.annotation_workflow import (
    SHEET_VERSION,
    build_label_record,
    clip_sheet,
    main,
    parse_audacity_labels,
    parse_praat_textgrid,
    read_clip_sheets,
    write_clip_sheets,
)
from ml.tests.tracking_script import passage

FATIHA = passage(1, 1, 1, 7)
WORDS = tuple(w.word_id for w in FATIHA.words[4:8])  # 1:2:1 .. 1:3:2
CLIP = ExpectedClip("synthetic-uid-1", 4, WORDS, 2.5)
RULES = [
    "--protocol-version", "e0-annotation-v1",
    "--resolution-ms", "10",
    "--min-inner-pause-ms", "150",
    "--duration-tolerance-ms", "20",
]  # fmt: skip


def textgrid(intervals, *, tier="words", noise=0.0):
    rows = []
    for n, (a, b, text) in enumerate(intervals, start=1):
        rows.append(
            f"        intervals [{n}]:\n            xmin = {a + noise!r}\n"
            f'            xmax = {b - noise!r}\n            text = "{text}"'
        )
    end = intervals[-1][1]
    return (
        'File type = "ooTextFile"\nObject class = "TextGrid"\n\nxmin = 0\n'
        f"xmax = {end}\ntiers? <exists>\nsize = 2\nitem []:\n"
        '    item [1]:\n        class = "TextTier"\n        name = "notes"\n'
        "        xmin = 0\n        xmax = 1\n        points: size = 0\n"
        f'    item [2]:\n        class = "IntervalTier"\n        name = "{tier}"\n'
        f"        xmin = 0\n        xmax = {end}\n        intervals: size = {len(intervals)}\n"
        + "\n".join(rows)
        + "\n"
    )


GOOD = [
    (0.0, 0.3, "PAUSE"),
    (0.3, 0.8, WORDS[0]),
    (0.8, 1.3, WORDS[1]),
    (1.3, 1.6, "PAUSE"),
    (1.6, 2.0, WORDS[2]),
    (2.0, 2.4, WORDS[3]),
    (2.4, 2.5, "PAUSE"),
]


# -- sheets -----------------------------------------------------------------------------------


def test_clip_sheet_uses_the_frozen_display_text():
    sheet = clip_sheet(CLIP, FATIHA)
    by_id = {w.word_id: w.display_text for w in FATIHA.words}
    assert sheet["sheet_version"] == SHEET_VERSION
    assert [w["word_id"] for w in sheet["words"]] == list(WORDS)
    assert all(w["display_text"] == by_id[w["word_id"]] for w in sheet["words"])


def test_clip_sheet_refuses_words_outside_the_passage():
    with pytest.raises(AnnotationError, match="not in the passage"):
        clip_sheet(ExpectedClip("u", 4, ("2:1:1",), 1.0), FATIHA)


def _selection(uids):
    clips = tuple(SelectedClip(u, 4, Stratum.DURATION_SHORT, False) for u in uids)
    return SelectionManifest(1, "0" * 64, "test", {}, 0.01, clips, {})


def test_sheets_are_written_once_and_read_back(tmp_path):
    clip = SimpleNamespace(
        segment_uid="synthetic-uid-1", reciter_id=4, word_ids=list(WORDS), duration_s=2.5
    )
    path = tmp_path / "sheets.jsonl"
    assert write_clip_sheets(_selection(["synthetic-uid-1"]), [clip], FATIHA, path) == 1
    assert read_clip_sheets(path) == {"synthetic-uid-1": CLIP}
    assert "selection_digest" in json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(AnnotationError, match="exists"):
        write_clip_sheets(_selection(["synthetic-uid-1"]), [clip], FATIHA, path)
    with pytest.raises(AnnotationError, match="not in the S5 inputs"):
        write_clip_sheets(_selection(["other"]), [clip], FATIHA, tmp_path / "b.jsonl")


# -- tool exports -------------------------------------------------------------------------------


def test_praat_textgrid_tier_is_read_and_other_tiers_ignored():
    got = parse_praat_textgrid(textgrid(GOOD), tier="words")
    assert got == [(a, b, t) for a, b, t in GOOD]


def test_praat_missing_tier_and_wrong_format_are_refused():
    with pytest.raises(AnnotationError, match="no IntervalTier"):
        parse_praat_textgrid(textgrid(GOOD), tier="ayahs")
    with pytest.raises(AnnotationError, match="long text format"):
        parse_praat_textgrid("xmin = 0", tier="words")


def test_audacity_labels_are_read():
    text = "".join(f"{a:.6f}\t{b:.6f}\t{t}\n" for a, b, t in GOOD)
    assert parse_audacity_labels(text) == [(a, b, t) for a, b, t in GOOD]
    with pytest.raises(AnnotationError, match="TAB"):
        parse_audacity_labels("0.0 0.3 PAUSE\n")


# -- records ------------------------------------------------------------------------------------


def record(**changes):
    kwargs = dict(
        annotator="ANN-1",
        reviewed_by=None,
        flags=[],
        merged_after=[],
        protocol_version="e0-annotation-v1",
    )
    kwargs.update(changes)
    return build_label_record(CLIP, GOOD, **kwargs)


def test_merged_after_sets_merged_with_next_on_the_earlier_word():
    rec = record(merged_after=[WORDS[2]])
    flagged = [i["label"] for i in rec["intervals"] if i.get("merged_with_next")]
    assert flagged == [WORDS[2]]


@pytest.mark.parametrize("word", [WORDS[1], WORDS[3]])  # followed by PAUSE: not a word boundary
def test_merged_must_be_between_two_words(word):
    with pytest.raises(AnnotationError, match="next interval must be a word"):
        record(merged_after=[word])


def test_unknown_flags_and_unlabelled_intervals_are_refused():
    with pytest.raises(AnnotationError, match="unknown flags"):
        record(flags=["MERGED"])
    with pytest.raises(AnnotationError, match="unlabelled"):
        build_label_record(
            CLIP, [(0.0, 2.5, "")], annotator="ANN-1", reviewed_by=None, flags=[],
            merged_after=[], protocol_version="v",
        )  # fmt: skip


# -- commands -----------------------------------------------------------------------------------


@pytest.fixture
def files(tmp_path):
    sheet = clip_sheet(CLIP, FATIHA)
    sheets = tmp_path / "sheets.jsonl"
    sheets.write_text(json.dumps(sheet, ensure_ascii=False) + "\n", encoding="utf-8")
    grid = tmp_path / "clip.TextGrid"
    grid.write_text(textgrid(GOOD, noise=1e-12), encoding="utf-8")
    return tmp_path, sheets, grid


def convert(tmp_path, sheets, grid, out, annotator="ANN-1", *extra):
    return main(
        ["convert", "--tool", "praat", "--labels", str(grid), "--sheets", str(sheets),
         "--segment-uid", CLIP.segment_uid, "--annotator", annotator,
         "--protocol-version", "e0-annotation-v1", "--out", str(out), *extra]
    )  # fmt: skip


def test_convert_then_check_passes(files, capsys):
    tmp_path, sheets, grid = files
    out = tmp_path / "ref.jsonl"
    assert convert(tmp_path, sheets, grid, out, "ANN-1", "--merged-after", WORDS[0]) == 0
    assert main(["check", "--reference", str(out), "--sheets", str(sheets), *RULES]) == 0
    printed = capsys.readouterr().out
    assert "OK: 1 clips checked" in printed and "SHA-256:" in printed
    assert convert(tmp_path, sheets, grid, out) == 2  # the clip is already in the file


def test_check_refuses_off_grid_times(files, capsys):
    tmp_path, sheets, grid = files
    bad = [(0.0, 0.305, "PAUSE"), (0.305, 0.8, WORDS[0]), *GOOD[2:]]
    grid.write_text(textgrid(bad), encoding="utf-8")
    out = tmp_path / "ref.jsonl"
    assert convert(tmp_path, sheets, grid, out) == 0
    assert main(["check", "--reference", str(out), "--sheets", str(sheets), *RULES]) == 2
    assert "10 ms grid" in capsys.readouterr().err


@pytest.mark.parametrize("reciter", [1, 0])  # a test reciter, a training reciter
def test_check_refuses_non_validation_reciters(files, reciter, capsys):
    tmp_path, sheets, grid = files
    sheet = clip_sheet(ExpectedClip(CLIP.segment_uid, reciter, WORDS, 2.5), FATIHA)
    sheets.write_text(json.dumps(sheet, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "ref.jsonl"
    assert convert(tmp_path, sheets, grid, out) == 0
    assert main(["check", "--reference", str(out), "--sheets", str(sheets), *RULES]) == 2
    assert "REFUSED" in capsys.readouterr().err


def test_agree_reports_identical_annotations_as_meeting_the_levels(files, capsys):
    tmp_path, sheets, grid = files
    first, second = tmp_path / "ann1.jsonl", tmp_path / "ann2.jsonl"
    assert convert(tmp_path, sheets, grid, first, "ANN-1") == 0
    assert convert(tmp_path, sheets, grid, second, "ANN-2") == 0
    args = ["agree", "--first", str(first), "--second", str(second), "--sheets", str(sheets),
            "--min-point-agreement", "0.95", "--max-median-boundary-ms", "50", *RULES]  # fmt: skip
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "point_agreement: 1.0" in printed and "D-045 0.5-s grid" in printed


@pytest.mark.parametrize("who", ["A Person", "ANN-1 ", ""])
def test_annotators_must_be_role_pseudonyms(files, who):
    tmp_path, sheets, grid = files
    out = tmp_path / "ref.jsonl"
    assert convert(tmp_path, sheets, grid, out, who) == 2
    assert not out.exists()
