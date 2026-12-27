"""A-4 tool B: apply the adjudication log to ``ANN-1``'s file (protocol §8; workflow step 10).

``python -m ml.acoustic.annotation_finalise --ann1 … --log … --sheets … --out … --audit … <rules>``

What it does, in order (any problem refuses everything and writes nothing):

1. Reads ``ANN-1``'s reference file and checks it in full (``load_reference_file``: every
   selected clip present, every protocol §6.4 rule, validation reciters only).
2. Reads the adjudication log (template in ``docs/E0_ANNOTATION_WORKFLOW.md`` §4) and checks
   each line: exact fields, ``boundary`` of ``start`` or ``end``, ``decided_by`` of
   ``ANN-1+ANN-2`` (§8 item 2) or ``ADJ`` (item 3), a reason, times on the protocol grid, no
   physical boundary decided twice. With ``--ann2`` given, each ``ann2_s`` must equal
   ``ANN-2``'s boundary for that word.
3. Applies the lines in file order. A line moves exactly one boundary: the edge shared by the
   word's interval and its neighbour, so the intervals stay contiguous. ``ann1_s`` must equal
   ``ANN-1``'s boundary; the word must occur once in the clip; the clip's first start (0) and
   last end (its duration) never move. ``merged_with_next`` (A-8) and flags are untouched.
4. Re-checks every record, writes the result to a temporary file, checks that file in full
   with ``load_reference_file``, and only then renames it to ``--out``. ``--out`` and
   ``--audit`` are never overwritten.
5. Writes an audit summary (input and output SHA-256, each change before and after, counts by
   decider) and confirms both input files are byte-for-byte unchanged.

``reviewed_by`` in the output: ``ADJ`` when ``ADJ`` decided any boundary of the clip, else
``ANN-2`` when the clip had a jointly agreed boundary or appears in ``--ann2``; otherwise it
keeps ``ANN-1``'s value. Clip-level changes (flags, a different word sequence) are not made
here: they are corrected in ``ANN-1``'s labels and converted again before finalising.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ml.acoustic.annotation import (
    AnnotationError,
    AnnotationRules,
    ExpectedClip,
    load_reference_file,
    validate_label_record,
)
from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose
from ml.acoustic.scoring_points import PAUSE_LABEL

LOG_KEYS = frozenset(
    {"segment_uid", "word_id", "boundary", "ann1_s", "ann2_s", "final_s", "decided_by", "reason"}
)
DECIDERS = ("ANN-1+ANN-2", "ADJ")
AUDIT_VERSION = "e0-finalise-audit-v1"


@dataclass(frozen=True, slots=True)
class LogEntry:
    line: int
    segment_uid: str
    word_id: str
    boundary: str
    ann1_ms: int
    ann2_ms: int
    final_ms: int
    decided_by: str
    reason: str


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _records(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            record = json.loads(line)
            if record["segment_uid"] in out:
                raise AnnotationError(f"{path} line {n}: clip appears twice")
            out[record["segment_uid"]] = record
    return out


def _ms(value: object, rules: AnnotationRules, what: str, problems: list[str]) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        problems.append(f"{what} must be a number of seconds")
        return None
    ms = round(float(value) * 1000)
    if abs(float(value) * 1000 - ms) > 1e-6 or ms % rules.resolution_ms or ms < 0:
        problems.append(f"{what} is not a non-negative time on the {rules.resolution_ms} ms grid")
        return None
    return ms


def read_adjudication_log(path: Path, rules: AnnotationRules) -> list[LogEntry]:
    """Parse and check the log's lines; an empty log (no disagreements) is allowed."""
    entries: list[LogEntry] = []
    problems: list[str] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"log line {n}"
        found = len(problems)
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"{where}: not JSON ({exc.msg})")
            continue
        if not isinstance(item, dict) or set(item) != LOG_KEYS:
            problems.append(f"{where}: fields must be exactly {sorted(LOG_KEYS)}")
            continue
        if item["boundary"] not in ("start", "end"):
            problems.append(f"{where}: boundary must be 'start' or 'end'")
        if item["decided_by"] not in DECIDERS:
            problems.append(f"{where}: decided_by must be one of {DECIDERS} (roles, never names)")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            problems.append(f"{where}: a reason is required")
        if not isinstance(item["segment_uid"], str) or not isinstance(item["word_id"], str):
            problems.append(f"{where}: segment_uid and word_id must be strings")
        if item["word_id"] == PAUSE_LABEL:
            problems.append(f"{where}: boundaries are logged against a word, not PAUSE")
        times = [
            _ms(item[k], rules, f"{where} {k}", problems) for k in ("ann1_s", "ann2_s", "final_s")
        ]
        if len(problems) > found:
            continue
        entries.append(
            LogEntry(
                n,
                item["segment_uid"],
                item["word_id"],
                item["boundary"],
                *times,  # type: ignore[arg-type]
                item["decided_by"],
                item["reason"].strip(),
            )
        )
    if problems:
        raise AnnotationError("adjudication log refused:\n" + "\n".join(problems))
    return entries


def _locate(record: Mapping[str, object], entry: LogEntry) -> tuple[int, int]:
    """(index of the interval left of the boundary, index right of it) for one log line."""
    intervals = record["intervals"]
    hits = [i for i, iv in enumerate(intervals) if iv["label"] == entry.word_id]  # type: ignore[index]
    if len(hits) != 1:
        raise AnnotationError(
            f"log line {entry.line}: {entry.word_id} occurs {len(hits)} times in "
            f"{entry.segment_uid}; a boundary must name a word that occurs once"
        )
    i = hits[0]
    left, right = (i - 1, i) if entry.boundary == "start" else (i, i + 1)
    if left < 0 or right >= len(intervals):  # type: ignore[arg-type]
        raise AnnotationError(
            f"log line {entry.line}: the clip's first start and last end never move"
        )
    return left, right


def _boundary_ms(record: Mapping[str, object], word_id: str, boundary: str) -> int | None:
    for iv in record["intervals"]:  # type: ignore[union-attr]
        if iv["label"] == word_id:
            return round(float(iv["start" if boundary == "start" else "end"]) * 1000)
    return None


def finalise(
    ann1_path: Path,
    log_path: Path,
    expected: Mapping[str, ExpectedClip],
    *,
    rules: AnnotationRules,
    guard: ClipAccessGuard,
    out_path: Path,
    audit_path: Path,
    ann2_path: Path | None = None,
) -> dict[str, object]:
    """Apply the log to ``ANN-1``'s file and write the final reference file and its audit."""
    out_path, audit_path = Path(out_path), Path(audit_path)
    inputs = [Path(ann1_path), Path(log_path)] + ([Path(ann2_path)] if ann2_path else [])
    if out_path.exists() or audit_path.exists():
        raise AnnotationError(
            "the output or audit file exists; finalised files are never overwritten"
        )
    if out_path.resolve() in {p.resolve() for p in inputs}:
        raise AnnotationError("the output must not be an input file")
    before = {str(p): _sha256(p) for p in inputs}

    source = load_reference_file(ann1_path, expected, rules=rules, guard=guard)
    records = _records(ann1_path)
    if any(r.get("annotator") != "ANN-1" for r in records.values()):
        raise AnnotationError("every record of the first file must have annotator ANN-1")
    entries = read_adjudication_log(log_path, rules)
    ann2 = _records(ann2_path) if ann2_path else {}

    problems: list[str] = []
    claimed: dict[tuple[str, int], int] = {}
    plan: list[tuple[LogEntry, int, int]] = []
    for e in entries:
        record = records.get(e.segment_uid)
        if record is None:
            problems.append(f"log line {e.line}: {e.segment_uid} is not in ANN-1's file")
            continue
        try:
            left, right = _locate(record, e)
        except AnnotationError as exc:
            problems.append(str(exc))
            continue
        key = (e.segment_uid, left)
        if key in claimed:
            problems.append(
                f"log line {e.line}: the same boundary was decided on line {claimed[key]}"
            )
            continue
        claimed[key] = e.line
        current = round(float(record["intervals"][left]["end"]) * 1000)
        if current != e.ann1_ms:
            problems.append(
                f"log line {e.line}: ann1_s is not ANN-1's boundary ({current / 1000} s)"
            )
        if ann2_path is not None:
            other = ann2.get(e.segment_uid)
            theirs = _boundary_ms(other, e.word_id, e.boundary) if other else None
            if theirs != e.ann2_ms:
                problems.append(f"log line {e.line}: ann2_s is not ANN-2's boundary")
        plan.append((e, left, right))
    if problems:
        raise AnnotationError("adjudication refused:\n" + "\n".join(problems))

    final = copy.deepcopy(records)
    changes: list[dict[str, object]] = []
    deciders: dict[str, int] = {d: 0 for d in DECIDERS}
    touched: dict[str, set[str]] = {}
    for e, left, right in plan:
        ivs = final[e.segment_uid]["intervals"]
        value = e.final_ms / 1000
        ivs[left]["end"] = value
        ivs[right]["start"] = value
        deciders[e.decided_by] += 1
        touched.setdefault(e.segment_uid, set()).add(e.decided_by)
        changes.append(
            {
                "log_line": e.line,
                "segment_uid": e.segment_uid,
                "word_id": e.word_id,
                "boundary": e.boundary,
                "before_s": e.ann1_ms / 1000,
                "after_s": value,
                "ann2_s": e.ann2_ms / 1000,
                "decided_by": e.decided_by,
                "changed": e.final_ms != e.ann1_ms,
            }
        )
    for uid, record in final.items():
        if "ADJ" in touched.get(uid, ()):
            record["reviewed_by"] = "ADJ"
        elif "ANN-1+ANN-2" in touched.get(uid, ()) or uid in ann2:
            record["reviewed_by"] = "ANN-2"
        issues = validate_label_record(record, expected[uid], rules)
        problems.extend(f"{uid} after adjudication: {i}" for i in issues)
    if problems:
        raise AnnotationError(
            "the adjudicated records fail the protocol checks:\n" + "\n".join(problems)
        )

    tmp = out_path.with_name(out_path.name + ".tmp")
    if tmp.exists():
        raise AnnotationError(f"{tmp} exists; remove the leftover temporary file first")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as fh:
            for uid in records:  # ANN-1's order
                fh.write(json.dumps(final[uid], sort_keys=True, ensure_ascii=False) + "\n")
        checked = load_reference_file(tmp, expected, rules=rules, guard=guard)
        tmp.rename(out_path)  # refuses if out_path appeared meanwhile
    finally:
        tmp.unlink(missing_ok=True)

    after = {str(p): _sha256(p) for p in inputs}
    if after != before:
        raise AnnotationError("an input file changed during finalisation")
    audit = {
        "audit_version": AUDIT_VERSION,
        "protocol_version": rules.protocol_version,
        "inputs": before,
        "inputs_unchanged": True,
        "output": str(out_path),
        "output_sha256": checked.file_sha256,
        "clips": len(final),
        "usable_for_headline": len(checked.references),
        "flagged": {uid: list(f) for uid, f in sorted(checked.flagged.items())},
        "repeat_in_clip": sorted(checked.repeat_in_clip),
        "log_lines": len(entries),
        "boundaries_moved": sum(1 for c in changes if c["changed"]),
        "decided_by": deciders,
        "changes": changes,
        "source_sha256": source.file_sha256,
    }
    with audit_path.open("x", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=1)
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    from ml.acoustic.annotation_workflow import (
        _add_rules,
        _rules,
        read_clip_sheets,
    )  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="python -m ml.acoustic.annotation_finalise")
    parser.add_argument("--ann1", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True, help="adjudication log (may be empty)")
    parser.add_argument("--ann2", type=Path, default=None, help="cross-check ann2_s")
    parser.add_argument("--sheets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    _add_rules(parser)
    args = parser.parse_args(argv)
    try:
        audit = finalise(
            args.ann1,
            args.log,
            read_clip_sheets(args.sheets),
            rules=_rules(args),
            guard=ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC),
            out_path=args.out,
            audit_path=args.audit,
            ann2_path=args.ann2,
        )
    except (AnnotationError, ClipAccessRefused, KeyError, json.JSONDecodeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(
        f"OK {audit['output_sha256']} ({audit['clips']} clips, "
        f"{audit['boundaries_moved']} boundaries moved)"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
