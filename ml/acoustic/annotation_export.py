"""A-4 tool A: temporary WAV export of the annotation clips (workflow step 5; A-3, ``D-042``).

``python -m ml.acoustic.annotation_export export``   writes the selected clips as WAV files
``python -m ml.acoustic.annotation_export verify --run-dir <dir>``   re-checks an export
``python -m ml.acoustic.annotation_export delete --run-dir <dir> --who <role>``   deletes it, logged

Rules:

- **Only the selection.** The clips are exactly those of ``selection-v1.json`` (the approved
  120 validation clips), matched to their clip sheets and to the frozen split manifest. Any
  clip without a sheet or manifest row stops the export before a file is written.
- **Validation reciters only.** Every clip passes ``ClipAccessGuard(VALIDATION_DIAGNOSTIC)``
  before any audio is read, and shards are opened through ``MuaalemShardReader`` (guard first,
  size and SHA-256 against the storage manifest). Test-reciter shards are never opened.
- **Temporary storage (``D-042``).** Files go to ``data/interim/annotation-<run-id>/`` only. An
  existing folder is never reused or overwritten. Any failure deletes the whole folder before
  the error is raised. Deletion after annotation is logged (``log_deletion``).
- **Format.** 16 kHz, mono, 16-bit PCM WAV. Each file is read back and checked (rate,
  channels, frame count, subtype, SHA-256); its decoded duration must match the clip sheet's
  within the given tolerance.
- **Handover (``D-051``).** Annotation happens on the annotators' own computer. ``handover``
  copies a verified export to an encrypted USB drive (encryption attested by the operator; the
  tool cannot check it), re-checks every copied file by SHA-256 and appends a transfer record
  (``transfers.jsonl``: date, run, destination label, file count and bytes, roles only). No cloud
  sharing. ``external-deletion`` records the confirmation that the copies outside the project
  were deleted; the project copy cannot be deleted while a handover has no such record. Records
  hold no audio and no names.
- **Manifest.** ``export-manifest.json`` in the folder: one entry per clip with its exact
  ``segment_uid``, reciter, Mushaf, segment index, file name, samples, durations and SHA-256.
  No Arabic text, no annotator identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose

SAMPLE_RATE_HZ = 16_000
SUBTYPE = "PCM_16"
MANIFEST_NAME = "export-manifest.json"
EXPORT_VERSION = "e0-annotation-export-v1"
APPROVAL_REF = "D-046 (A-3)"
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
_SAFE = re.compile(r"[^A-Za-z0-9._-]")


class ExportError(ValueError):
    """An export that can't be done safely; nothing is left on disk when it is raised."""


@dataclass(frozen=True, slots=True)
class ExportClip:
    segment_uid: str
    reciter_id: int
    moshaf_id: str
    segment_index: str
    sheet_duration_s: float

    @property
    def file_name(self) -> str:
        return _SAFE.sub("_", f"r{self.reciter_id:02d}_m{self.moshaf_id}_{self.segment_index}.wav")


@dataclass(frozen=True, slots=True)
class ExportedFile:
    segment_uid: str
    reciter_id: int
    moshaf_id: str
    segment_index: str
    file: str
    samples: int
    duration_s: float
    sheet_duration_s: float
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plan_export(
    selection: Mapping[str, object],
    sheets: Mapping[str, object],
    manifest_rows: Mapping[str, Mapping[str, object]],
) -> list[ExportClip]:
    """The selection's clips, matched to sheets and manifest rows; refuses any mismatch."""
    clips = selection.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ExportError("the selection has no clips")
    out: list[ExportClip] = []
    seen: set[str] = set()
    problems: list[str] = []
    for item in clips:
        uid = item.get("segment_uid") if isinstance(item, Mapping) else None
        if not isinstance(uid, str) or uid in seen:
            problems.append(f"bad or repeated segment_uid {uid!r}")
            continue
        seen.add(uid)
        sheet = sheets.get(uid)
        row = manifest_rows.get(uid)
        if sheet is None:
            problems.append(f"{uid}: no clip sheet")
            continue
        if row is None:
            problems.append(f"{uid}: not in the split manifest")
            continue
        reciter = int(row["reciter_id"])
        if reciter != item.get("reciter_id") or reciter != sheet.reciter_id:  # type: ignore[attr-defined]
            problems.append(f"{uid}: reciter differs between selection, sheet and manifest")
            continue
        out.append(
            ExportClip(
                uid,
                reciter,
                str(row["moshaf_id"]),
                str(row["segment_index"]),
                float(sheet.duration_s),  # type: ignore[attr-defined]
            )
        )
    if problems:
        raise ExportError("selection refused:\n" + "\n".join(problems))
    names = [c.file_name for c in out]
    if len(set(names)) != len(names):
        raise ExportError("two clips map to the same file name")
    return out


def export_clips(
    clips: Sequence[ExportClip],
    samples_for: Callable[[ExportClip], np.ndarray],
    *,
    interim_dir: Path,
    run_id: str,
    guard: ClipAccessGuard,
    duration_tolerance_s: float,
    provenance: Mapping[str, object],
) -> Path:
    """Write every clip as a checked WAV under ``interim_dir/annotation-<run_id>/``."""
    import soundfile as sf  # noqa: PLC0415 - optional dependency

    if guard.purpose is not RunPurpose.VALIDATION_DIAGNOSTIC:
        raise ExportError("annotation export is for validation clips only")
    if not _RUN_ID.match(run_id):
        raise ExportError("run_id: 3-64 letters, digits, '.', '_' or '-'")
    if duration_tolerance_s < 0:
        raise ExportError("duration_tolerance_s must be >= 0")
    if not clips:
        raise ExportError("no clips to export")
    for c in clips:
        guard.check(c.reciter_id)  # every clip before any audio is read
    run_dir = Path(interim_dir) / f"annotation-{run_id}"
    if run_dir.exists():
        raise ExportError(f"{run_dir} exists; exports are never overwritten or reused")
    run_dir.mkdir(parents=True)
    try:
        exported: list[ExportedFile] = []
        for c in clips:
            audio = np.asarray(samples_for(c), dtype=np.float32)
            if audio.ndim != 1 or audio.size == 0:
                raise ExportError(f"{c.segment_uid}: samples must be non-empty mono")
            duration = audio.size / SAMPLE_RATE_HZ
            if abs(duration - c.sheet_duration_s) > duration_tolerance_s:
                raise ExportError(
                    f"{c.segment_uid}: audio lasts {duration:.3f} s, the sheet says "
                    f"{c.sheet_duration_s:.3f} s"
                )
            path = run_dir / c.file_name
            with path.open("xb") as fh:  # never overwrite
                sf.write(
                    fh, np.clip(audio, -1.0, 1.0), SAMPLE_RATE_HZ, subtype=SUBTYPE, format="WAV"
                )
            exported.append(_check_file(path, c, expected_samples=audio.size))
        manifest = {
            "export_version": EXPORT_VERSION,
            "run_id": run_id,
            "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "approval_ref": APPROVAL_REF,
            "purpose": guard.purpose.value,
            "sample_rate": SAMPLE_RATE_HZ,
            "channels": 1,
            "subtype": SUBTYPE,
            "file_count": len(exported),
            "provenance": dict(provenance),
            "files": [asdict(e) for e in exported],
        }
        with (run_dir / MANIFEST_NAME).open("x", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1)
        verify_export(run_dir, expected_count=len(clips))
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    return run_dir


def _check_file(path: Path, clip: ExportClip, *, expected_samples: int) -> ExportedFile:
    import soundfile as sf  # noqa: PLC0415

    info = sf.info(str(path))
    if info.samplerate != SAMPLE_RATE_HZ or info.channels != 1 or info.subtype != SUBTYPE:
        raise ExportError(f"{path.name}: not 16 kHz mono {SUBTYPE}")
    if info.frames != expected_samples:
        raise ExportError(f"{path.name}: {info.frames} frames, expected {expected_samples}")
    return ExportedFile(
        clip.segment_uid,
        clip.reciter_id,
        clip.moshaf_id,
        clip.segment_index,
        path.name,
        int(info.frames),
        round(info.frames / SAMPLE_RATE_HZ, 4),
        clip.sheet_duration_s,
        _sha256(path),
    )


def verify_export(run_dir: Path, *, expected_count: int | None = None) -> dict[str, object]:
    """Re-check an export against its manifest: count, names, headers and SHA-256."""
    import soundfile as sf  # noqa: PLC0415

    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    files = manifest["files"]
    problems: list[str] = []
    if expected_count is not None and len(files) != expected_count:
        problems.append(f"{len(files)} files in the manifest, expected {expected_count}")
    if manifest.get("file_count") != len(files):
        problems.append("file_count does not match the file list")
    on_disk = {p.name for p in run_dir.glob("*.wav")}
    listed = {f["file"] for f in files}
    if on_disk != listed:
        problems.append(f"files on disk and in the manifest differ: {sorted(on_disk ^ listed)[:5]}")
    for f in files:
        path = run_dir / f["file"]
        if not path.is_file():
            continue
        info = sf.info(str(path))
        if info.samplerate != SAMPLE_RATE_HZ or info.channels != 1 or info.subtype != SUBTYPE:
            problems.append(f"{f['file']}: format changed")
        if info.frames != f["samples"]:
            problems.append(f"{f['file']}: frame count changed")
        if _sha256(path) != f["sha256"]:
            problems.append(f"{f['file']}: SHA-256 changed")
    if problems:
        raise ExportError("export check failed:\n" + "\n".join(problems))
    return {"run_dir": str(run_dir), "files": len(files), "ok": True}


def delete_export(
    run_dir: Path,
    *,
    interim_dir: Path,
    deletion_log: Path,
    who: str,
    reason: str,
    transfer_log: Path | None = None,
) -> dict[str, object]:
    """Delete one export folder (``D-042``) and append the deletion record."""
    from ml.data.audio_storage import (
        MUAALEM_DATASET,
        MUAALEM_REVISION,
        log_deletion,
    )  # noqa: PLC0415

    run_dir = Path(run_dir).resolve()
    if run_dir.parent != Path(interim_dir).resolve() or not run_dir.name.startswith("annotation-"):
        raise ExportError(
            "only an annotation-<run-id> folder directly under data/interim/ is deleted"
        )
    _role(who)
    run_id = run_dir.name.removeprefix("annotation-")
    open_copies = (
        [d for r, d in handovers_open(transfer_log) if r == run_id] if transfer_log else []
    )
    if open_copies:
        raise ExportError(
            f"copies handed over to {open_copies} have no recorded deletion yet (D-051)"
        )
    files = sorted((p.name, p.stat().st_size) for p in run_dir.iterdir() if p.is_file())
    shutil.rmtree(run_dir)
    return log_deletion(
        deletion_log,
        dataset=MUAALEM_DATASET,
        revision=MUAALEM_REVISION,
        files=files,
        reason=reason,
        who=who,
        approval_ref="D-042; " + APPROVAL_REF,
    )


TRANSFER_APPROVAL = "D-051"
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$")


def _role(who: str) -> None:
    if not re.fullmatch(r"ANN-\d+|ADJ|operator", who):
        raise ExportError("who must be a role (ANN-n, ADJ or operator), never a name")


def _entries(log: Path) -> list[dict]:
    if not Path(log).exists():
        return []
    return [json.loads(x) for x in Path(log).read_text(encoding="utf-8").splitlines() if x.strip()]


def _append(log: Path, record: dict[str, object]) -> dict[str, object]:
    from ml.acoustic.file_lock import ExclusiveFileLock  # noqa: PLC0415

    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with ExclusiveFileLock(log.with_name(log.name + ".lock"), timeout_s=10.0):
        with log.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def handover(
    run_dir: Path,
    destination: Path,
    *,
    transfer_log: Path,
    destination_label: str,
    encrypted_drive_confirmed: bool,
    who: str,
) -> dict[str, object]:
    """Copy a verified export to an encrypted drive, check every copy, record the transfer."""
    _role(who)
    if not encrypted_drive_confirmed:
        raise ExportError("D-051: the destination must be an encrypted USB drive (confirm it)")
    if not _LABEL.match(destination_label):
        raise ExportError(
            "destination_label: a short device label (letters, digits, spaces), no names"
        )
    run_dir = Path(run_dir)
    verify_export(run_dir)
    target = Path(destination) / run_dir.name
    if target.exists():
        raise ExportError(f"{target} exists; a handover never overwrites")
    manifest = json.loads((run_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    target.mkdir(parents=True)
    try:
        for name in [f["file"] for f in manifest["files"]] + [MANIFEST_NAME]:
            shutil.copyfile(run_dir / name, target / name)
        verify_export(target, expected_count=len(manifest["files"]))
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    total = sum(p.stat().st_size for p in target.iterdir() if p.is_file())
    return _append(
        transfer_log,
        {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": "handover",
            "run_id": manifest["run_id"],
            "destination_label": destination_label,
            "encrypted_drive_confirmed": True,
            "file_count": len(manifest["files"]) + 1,
            "total_bytes": total,
            "who": who,
            "approval_ref": TRANSFER_APPROVAL,
        },
    )


def handovers_open(transfer_log: Path) -> list[tuple[str, str]]:
    """Handovers with no recorded external deletion yet: (run_id, destination label)."""
    entries = _entries(transfer_log)
    out = {(e["run_id"], e["destination_label"]) for e in entries if e["kind"] == "handover"}
    out -= {
        (e["run_id"], e["destination_label"]) for e in entries if e["kind"] == "external_deletion"
    }
    return sorted(out)


def record_external_deletion(
    *, transfer_log: Path, run_id: str, destination_label: str, who: str, details: str
) -> dict[str, object]:
    """Record that the copies outside the project (USB, annotators' computer) were deleted."""
    _role(who)
    if not details.strip():
        raise ExportError(
            "say what was deleted (for example: USB copy and annotation computer copy)"
        )
    if (run_id, destination_label) not in handovers_open(transfer_log):
        raise ExportError(f"no open handover of {run_id} to {destination_label!r}")
    return _append(
        transfer_log,
        {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": "external_deletion",
            "run_id": run_id,
            "destination_label": destination_label,
            "details": details.strip(),
            "who": who,
            "approval_ref": TRANSFER_APPROVAL,
        },
    )


# -- command line ------------------------------------------------------------------------------


def _manifest_rows(path: Path, uids: set[str]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("segment_uid") in uids:
                    out[row["segment_uid"]] = row
    return out


def main(argv: Sequence[str] | None = None) -> int:
    from ml.acoustic import e0_execute as ex  # noqa: PLC0415
    from ml.acoustic.annotation_workflow import read_clip_sheets  # noqa: PLC0415

    base = ex.ROOT / "data" / "annotations" / "muaalem" / "8e3fe50e"
    interim = ex.ROOT / "data" / "interim"
    parser = argparse.ArgumentParser(prog="python -m ml.acoustic.annotation_export")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export")
    p.add_argument("--selection", type=Path, default=base / "selection-v1.json")
    p.add_argument("--sheets", type=Path, default=base / "clip-sheets-v1.jsonl")
    p.add_argument("--expected-selection-sha256", required=True)
    p.add_argument("--duration-tolerance-s", type=float, required=True)
    p.add_argument("--run-id", default=f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}")
    p = sub.add_parser("verify")
    p.add_argument("--run-dir", type=Path, required=True)
    private = ex.ROOT / "data" / "manifests" / "private"
    p = sub.add_parser("handover", help="copy to an encrypted USB drive and record it (D-051)")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True, help="folder on the encrypted drive")
    p.add_argument("--label", required=True, help="device label, for example 'USB-1'")
    p.add_argument("--encrypted-drive-confirmed", action="store_true")
    p.add_argument("--who", required=True)
    p = sub.add_parser(
        "external-deletion", help="record deletion of the copies outside the project"
    )
    p.add_argument("--run-id", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--who", required=True)
    p.add_argument("--details", required=True)
    p = sub.add_parser("delete")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--who", required=True)
    p.add_argument("--reason", default="annotation finished; temporary WAVs deleted (D-042)")
    p.add_argument(
        "--deletion-log",
        type=Path,
        default=ex.ROOT / "data" / "manifests" / "private" / "deletions.jsonl",
    )
    args = parser.parse_args(argv)
    transfers = private / "transfers.jsonl"
    try:
        if args.command == "handover":
            print(
                json.dumps(
                    handover(
                        args.run_dir,
                        args.destination,
                        transfer_log=transfers,
                        destination_label=args.label,
                        encrypted_drive_confirmed=args.encrypted_drive_confirmed,
                        who=args.who,
                    )
                )
            )
            return 0
        if args.command == "external-deletion":
            print(
                json.dumps(
                    record_external_deletion(
                        transfer_log=transfers,
                        run_id=args.run_id,
                        destination_label=args.label,
                        who=args.who,
                        details=args.details,
                    )
                )
            )
            return 0
        if args.command == "verify":
            print(json.dumps(verify_export(args.run_dir)))
            return 0
        if args.command == "delete":
            print(
                json.dumps(
                    delete_export(
                        args.run_dir,
                        interim_dir=interim,
                        deletion_log=args.deletion_log,
                        who=args.who,
                        reason=args.reason,
                        transfer_log=transfers,
                    )
                )
            )
            return 0
        if _sha256(args.selection) != args.expected_selection_sha256:
            raise ExportError("the selection file's SHA-256 is not the recorded one")
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        sheets = read_clip_sheets(args.sheets)
        uids = {c["segment_uid"] for c in selection["clips"]}
        clips = plan_export(selection, sheets, _manifest_rows(ex.MANIFEST, uids))
        setup_guard = ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC)
        from ml.data.audio_storage import StorageManifest  # noqa: PLC0415
        from ml.data.muaalem_audio import MuaalemShardReader, moshaf_reciters  # noqa: PLC0415

        storage = StorageManifest(ex.STORAGE, ex.ROOT)
        shards = ex._local_shards(storage)
        reciters = moshaf_reciters(ex.MANIFEST)
        readers: dict[str, MuaalemShardReader] = {}
        for c in clips:  # guard check happens before each shard is opened
            setup_guard.check(c.reciter_id)
            if c.moshaf_id not in readers:
                if c.moshaf_id not in shards:
                    raise ExportError(f"Mushaf {c.moshaf_id} has no local shard")
                readers[c.moshaf_id] = MuaalemShardReader(
                    shards[c.moshaf_id],
                    moshaf_id=c.moshaf_id,
                    reciters=reciters,
                    guard=setup_guard,
                    storage=storage,
                    project_root=ex.ROOT,
                )
        run_dir = export_clips(
            clips,
            lambda c: readers[c.moshaf_id].samples(c.segment_index),
            interim_dir=interim,
            run_id=args.run_id,
            guard=setup_guard,
            duration_tolerance_s=args.duration_tolerance_s,
            provenance={
                "selection_sha256": args.expected_selection_sha256,
                "sheets_sha256": _sha256(args.sheets),
                "manifest_sha256": _sha256(ex.MANIFEST),
                "dataset": "obadx/muaalem-annotated-v3",
                "revision": "8e3fe50ec5efcc4beab054acdbd0178bc690c246",
            },
        )
        print(f"exported {len(clips)} clips to {run_dir}")
        return 0
    except (ExportError, ClipAccessRefused) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
