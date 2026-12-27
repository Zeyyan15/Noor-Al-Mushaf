"""Annotation workflow helpers and commands (``docs/E0_ANNOTATION_WORKFLOW.md``).

Label files and metadata only. Nothing here reads, decodes, plays or exports audio, and nothing
here selects clips: selection (``annotation.select_annotation_clips``) waits for A-1.

1. ``write_clip_sheets``: one word sheet per selected clip (protocol §5.3): the clip's word IDs
   in order with their canonical Tanzil display text from the frozen passage data, so the
   annotator never types Arabic. Sheets are working files; the reference file holds no Arabic.
2. ``parse_praat_textgrid`` / ``parse_audacity_labels``: read a tool's label export. The tool
   is A-2 (not approved); both are supported so the choice changes no code.
3. ``build_label_record``: one protocol §9.1 record. ``MERGED`` boundaries are given as the
   word IDs whose boundary with the **next** word is merged, and stored as
   ``"merged_with_next": true`` on that earlier word's interval (A-8).
4. Commands: ``convert`` (tool export → one record), ``check`` (protocol §6.4 checks on a whole
   reference file) and ``agree`` (protocol §7.2 measures between two annotators).

The protocol values awaiting A-1 and A-5 (protocol version, 10 ms resolution, 150 ms minimum
pause, duration tolerance, agreement levels) are **command arguments with no defaults**. The
scoring schedule used for agreement is the approved ``D-045`` grid (A-7 settled by ``D-045``).

Access: ``check`` and ``agree`` run under a ``VALIDATION_DIAGNOSTIC`` guard, so a reference file
naming a training or test reciter is refused.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ml.acoustic.annotation import (
    CLIP_FLAGS,
    AnnotationError,
    AnnotationRules,
    ExpectedClip,
    SelectionManifest,
    agreement_meets,
    compare_annotators,
    load_reference_file,
)
from ml.acoustic.e0_parameters import D045_SCORING_PARAMETERS
from ml.acoustic.eval_inputs import ClipInput
from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose
from ml.acoustic.scoring_points import PAUSE_LABEL
from ml.data.quran_passages import AssembledPassage

SHEET_VERSION = "e0-clip-sheet-v1"
_PSEUDONYM = re.compile(r"ANN-\d+|ADJ")


# -- 1. clip sheets ---------------------------------------------------------------------------


def clip_sheet(clip: ExpectedClip, passage: AssembledPassage) -> dict[str, object]:
    """The annotator's word list for one clip, from the frozen passage data (protocol §5.3)."""
    words = {w.word_id: w for w in passage.words}
    missing = [w for w in clip.word_ids if w not in words]
    if missing:
        raise AnnotationError(f"{clip.segment_uid}: words {missing[:3]} are not in the passage")
    return {
        "sheet_version": SHEET_VERSION,
        "segment_uid": clip.segment_uid,
        "reciter_id": clip.reciter_id,
        "duration_s": clip.duration_s,
        "words": [{"word_id": w, "display_text": words[w].display_text} for w in clip.word_ids],
    }


def write_clip_sheets(
    selection: SelectionManifest,
    clips: Sequence[ClipInput],
    passage: AssembledPassage,
    path: Path,
) -> int:
    """Write one sheet per selected clip, in selection order, as JSON Lines. Never overwrites."""
    path = Path(path)
    if path.exists():
        raise AnnotationError(f"{path} exists; sheets are written once per selection")
    by_uid = {c.segment_uid: c for c in clips}
    lines = []
    for chosen in selection.clips:
        clip = by_uid.get(chosen.segment_uid)
        if clip is None:
            raise AnnotationError(f"selected clip {chosen.segment_uid} is not in the S5 inputs")
        sheet = clip_sheet(ExpectedClip.from_clip_input(clip), passage)
        sheet["selection_digest"] = selection.digest
        lines.append(json.dumps(sheet, ensure_ascii=False, sort_keys=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def read_clip_sheets(path: Path) -> dict[str, ExpectedClip]:
    expected: dict[str, ExpectedClip] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        sheet = json.loads(line)
        if sheet.get("sheet_version") != SHEET_VERSION:
            raise AnnotationError(f"{path} line {n}: not a {SHEET_VERSION} sheet")
        uid = sheet["segment_uid"]
        if uid in expected:
            raise AnnotationError(f"{path} line {n}: {uid} appears twice")
        expected[uid] = ExpectedClip(
            uid,
            sheet["reciter_id"],
            tuple(w["word_id"] for w in sheet["words"]),
            float(sheet["duration_s"]),
        )
    return expected


# -- 2. tool exports ----------------------------------------------------------------------------

Interval = tuple[float, float, str]
_TG_FIELD = re.compile(r"^\s*(xmin|xmax|text|name|class)\s*=\s*(.*?)\s*$")
_TG_INTERVAL = re.compile(r"^\s*intervals\s*\[\d+\]\s*:\s*$")
_TG_ITEM = re.compile(r"^\s*item\s*\[\d+\]\s*:\s*$")


def _tg_value(raw: str) -> str:
    if raw.startswith('"') and raw.endswith('"') and len(raw) >= 2:
        return raw[1:-1].replace('""', '"')
    return raw


def parse_praat_textgrid(text: str, *, tier: str) -> list[Interval]:
    """Intervals of one named ``IntervalTier`` from a TextGrid in Praat's long text format."""
    if '"ooTextFile"' not in text or '"TextGrid"' not in text:
        raise AnnotationError("not a Praat TextGrid in long text format")
    tiers: dict[str, list[Interval]] = {}
    name: str | None = None
    klass: str | None = None
    current: dict[str, str] | None = None
    in_intervals = False

    def flush() -> None:
        if current is not None and name is not None and klass == "IntervalTier":
            if not {"xmin", "xmax", "text"} <= set(current):
                raise AnnotationError(f"tier {name!r}: an interval lacks xmin, xmax or text")
            tiers[name].append(
                (float(current["xmin"]), float(current["xmax"]), current["text"].strip())
            )

    for line in text.splitlines():
        if _TG_ITEM.match(line):
            flush()
            current, name, klass, in_intervals = None, None, None, False
            continue
        if _TG_INTERVAL.match(line):
            flush()
            current, in_intervals = {}, True
            continue
        m = _TG_FIELD.match(line)
        if not m:
            continue
        key, value = m.group(1), _tg_value(m.group(2))
        if in_intervals and current is not None and key in {"xmin", "xmax", "text"}:
            current[key] = value
        elif key == "class":
            klass = value
        elif key == "name":
            name = value
            if klass == "IntervalTier":
                if name in tiers:
                    raise AnnotationError(f"two tiers are named {name!r}")
                tiers[name] = []
    flush()
    if tier not in tiers:
        raise AnnotationError(f"no IntervalTier named {tier!r} (found {sorted(tiers)})")
    return tiers[tier]


def parse_audacity_labels(text: str) -> list[Interval]:
    """Audacity label-track export: one ``start<TAB>end<TAB>label`` line per interval."""
    out: list[Interval] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if line.startswith("\\"):  # frequency lines of spectral selections: not labels
            raise AnnotationError(f"line {n}: spectral label lines are not used")
        parts = line.split("\t")
        if len(parts) != 3:
            raise AnnotationError(f"line {n}: expected start<TAB>end<TAB>label")
        try:
            out.append((float(parts[0]), float(parts[1]), parts[2].strip()))
        except ValueError as exc:
            raise AnnotationError(f"line {n}: times must be numbers") from exc
    return out


# -- 3. one record ------------------------------------------------------------------------------


def build_label_record(
    clip: ExpectedClip,
    intervals: Sequence[Interval],
    *,
    annotator: str,
    reviewed_by: str | None,
    flags: Sequence[str],
    merged_after: Sequence[str],
    protocol_version: str,
) -> dict[str, object]:
    """One protocol §9.1 record. Times are rounded to the millisecond (tool float noise); the
    resolution grid and every other §6.4 rule are checked later by ``validate_label_record``."""
    for role, value in (("annotator", annotator), ("reviewed_by", reviewed_by)):
        if value is not None and not _PSEUDONYM.fullmatch(value):
            raise AnnotationError(f"{role} must be a role pseudonym (ANN-n or ADJ), never a name")
    if annotator is None:
        raise AnnotationError("annotator is required")
    unknown = sorted(set(flags) - CLIP_FLAGS)
    if unknown:
        raise AnnotationError(f"unknown flags {unknown}; allowed: {sorted(CLIP_FLAGS)}")
    rows = []
    for start, end, label in intervals:
        if not label:
            raise AnnotationError(
                f"unlabelled interval at {start:.3f} s: label every interval, silences as "
                f"{PAUSE_LABEL}"
            )
        rows.append({"start": round(start, 3), "end": round(end, 3), "label": label})
    merged = list(merged_after)
    if len(set(merged)) != len(merged):
        raise AnnotationError("a merged boundary is listed twice")
    for word_id in merged:
        hits = [i for i, r in enumerate(rows) if r["label"] == word_id]
        if len(hits) != 1:
            raise AnnotationError(
                f"MERGED after {word_id}: the word must label exactly one interval"
            )
        i = hits[0]
        if i == len(rows) - 1 or rows[i + 1]["label"] == PAUSE_LABEL:
            raise AnnotationError(f"MERGED after {word_id}: the next interval must be a word")
        rows[i]["merged_with_next"] = True
    return {
        "segment_uid": clip.segment_uid,
        "reciter_id": clip.reciter_id,
        "duration_s": clip.duration_s,
        "intervals": rows,
        "flags": list(flags),
        "annotator": annotator,
        "reviewed_by": reviewed_by,
        "protocol_version": protocol_version,
    }


def append_record(record: Mapping[str, object], path: Path) -> None:
    """Append one record to a JSON Lines file; refuses a clip already in the file."""
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("segment_uid") == record["segment_uid"]:
                raise AnnotationError(f"{record['segment_uid']} is already in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


# -- 4. commands --------------------------------------------------------------------------------


def _rules(args: argparse.Namespace) -> AnnotationRules:
    return AnnotationRules(
        protocol_version=args.protocol_version,
        resolution_ms=args.resolution_ms,
        min_inner_pause_ms=args.min_inner_pause_ms,
        duration_tolerance_ms=args.duration_tolerance_ms,
    )


def _guard() -> ClipAccessGuard:
    return ClipAccessGuard(purpose=RunPurpose.VALIDATION_DIAGNOSTIC)


def _cmd_convert(args: argparse.Namespace) -> int:
    expected = read_clip_sheets(args.sheets)
    clip = expected.get(args.segment_uid)
    if clip is None:
        raise AnnotationError(f"{args.segment_uid} has no clip sheet")
    text = Path(args.labels).read_text(encoding="utf-8-sig")
    if args.tool == "praat":
        intervals = parse_praat_textgrid(text, tier=args.tier)
    else:
        intervals = parse_audacity_labels(text)
    record = build_label_record(
        clip,
        intervals,
        annotator=args.annotator,
        reviewed_by=args.reviewed_by,
        flags=args.flag,
        merged_after=args.merged_after,
        protocol_version=args.protocol_version,
    )
    append_record(record, args.out)
    print(f"appended {args.segment_uid} to {args.out}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    expected = read_clip_sheets(args.sheets)
    result = load_reference_file(args.reference, expected, rules=_rules(args), guard=_guard())
    print(f"OK: {len(expected)} clips checked")
    print(f"usable for scoring: {len(result.references)}; flagged: {len(result.flagged)}")
    print(f"REPEAT_IN_CLIP: {len(result.repeat_in_clip)}")
    print(f"SHA-256: {result.file_sha256}")
    return 0


def _cmd_agree(args: argparse.Namespace) -> int:
    expected = read_clip_sheets(args.sheets)
    rules = _rules(args)
    first = load_reference_file(args.first, expected, rules=rules, guard=_guard())
    flags_first, flags_second = _flags(args.first), _flags(args.second)
    second_expected = {u: c for u, c in expected.items() if u in flags_second}
    second = load_reference_file(args.second, second_expected, rules=rules, guard=_guard())
    agreements = []
    for uid in sorted(second.references):
        if uid not in first.references:
            continue
        agreements.append(
            compare_annotators(
                first.references[uid],
                second.references[uid],
                schedule=D045_SCORING_PARAMETERS.schedule,
                flags_a=flags_first.get(uid, ()),
                flags_b=flags_second.get(uid, ()),
                merged_a=first.merged_boundaries.get(uid, ()),
                merged_b=second.merged_boundaries.get(uid, ()),
            )
        )
    summary = agreement_meets(
        agreements,
        min_point_agreement=args.min_point_agreement,
        max_median_boundary_ms=args.max_median_boundary_ms,
    )
    print(f"clips compared: {len(agreements)} (schedule: D-045 0.5-s grid)")
    flagged_differently = sorted(
        u for u in flags_second if set(flags_second[u]) != set(flags_first.get(u, ()))
    )
    print(f"clips flagged differently: {len(flagged_differently)}")
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0 if summary.get("meets_point_level") and summary.get("meets_boundary_level") else 1


def _flags(path: Path) -> dict[str, tuple[str, ...]]:
    """Each record's clip flags, by segment_uid (the file itself is checked separately)."""
    out: dict[str, tuple[str, ...]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            out[str(record.get("segment_uid"))] = tuple(record.get("flags") or ())
    return out


def _add_rules(p: argparse.ArgumentParser) -> None:
    p.add_argument("--protocol-version", required=True)
    p.add_argument("--resolution-ms", type=int, required=True)
    p.add_argument("--min-inner-pause-ms", type=int, required=True)
    p.add_argument("--duration-tolerance-ms", type=int, required=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ml.acoustic.annotation_workflow")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="tool export -> one reference record (appended)")
    p.add_argument("--tool", choices=("praat", "audacity"), required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--tier", default="words", help="TextGrid tier name (Praat only)")
    p.add_argument("--sheets", type=Path, required=True)
    p.add_argument("--segment-uid", required=True)
    p.add_argument("--annotator", required=True, help="role pseudonym: ANN-1, ANN-2 or ADJ")
    p.add_argument("--reviewed-by", default=None)
    p.add_argument("--flag", action="append", default=[], choices=sorted(CLIP_FLAGS))
    p.add_argument("--merged-after", action="append", default=[], metavar="WORD_ID")
    p.add_argument("--protocol-version", required=True)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("check", help="protocol §6.4 checks on a whole reference file")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--sheets", type=Path, required=True)
    _add_rules(p)

    p = sub.add_parser("agree", help="protocol §7.2 agreement between two annotators")
    p.add_argument("--first", type=Path, required=True)
    p.add_argument("--second", type=Path, required=True)
    p.add_argument("--sheets", type=Path, required=True)
    p.add_argument("--min-point-agreement", type=float, required=True)
    p.add_argument("--max-median-boundary-ms", type=float, required=True)
    _add_rules(p)

    args = parser.parse_args(argv)
    handler = {"convert": _cmd_convert, "check": _cmd_check, "agree": _cmd_agree}[args.command]
    try:
        return handler(args)
    except (AnnotationError, ClipAccessRefused) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
