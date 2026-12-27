"""F-10 shard reader (``ml/data/muaalem_audio.py``).

SYNTHETIC shards only: generated sine tones written to a Parquet file under pytest's temporary
folder. No dataset file, no real audio.
"""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from ml.acoustic.run_guard import ClipAccessGuard, ClipAccessRefused, RunPurpose
from ml.data import audio_storage as st
from ml.data.audio_storage import StorageEntry, StorageManifest
from ml.data.muaalem_audio import MuaalemShardReader, ShardAudioError, moshaf_reciters

RECITERS = {"0.0": 0, "4.0": 4, "1.0": 1}  # train, validation, test


def tone(seconds=0.5, rate=16_000, channels=1):
    t = np.arange(int(seconds * rate)) / rate
    mono = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    data = mono if channels == 1 else np.stack([mono] * channels, axis=1)
    buffer = io.BytesIO()
    sf.write(buffer, data, rate, format="FLAC")
    return buffer.getvalue(), mono


def write_shard(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "audio": [{"bytes": r.get("bytes"), "path": None} for r in rows],
            "segment_index": [r["segment_index"] for r in rows],
            "reciter_id": pa.array([r["reciter_id"] for r in rows], pa.int32()),
            "moshaf_id": [r["moshaf_id"] for r in rows],
            "sample_rate": pa.array([r.get("sample_rate", 16_000) for r in rows], pa.int32()),
        }
    )
    pq.write_table(table, path, row_group_size=2)
    return path


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    dataset = root / "data" / "raw" / "muaalem" / "muaalem-annotated-v3"
    manifest = StorageManifest(root / "data" / "manifests" / "private" / "storage.jsonl", root)
    return root, dataset, manifest


def register(manifest, root, path, sha=None):
    data = path.read_bytes()
    manifest.add(
        StorageEntry(
            path=path.relative_to(root).as_posix(),
            sha256=sha or hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            dataset=st.MUAALEM_DATASET,
            revision=st.MUAALEM_REVISION,
            approval_ref="synthetic",
            stored_at="2026-12-26T00:00:00Z",
            sha256_source=st.SHA256_LOCAL,
        )
    )


def rows_for(moshaf, reciter, n=3, **extra):
    out = []
    for i in range(n):
        data, _ = tone(0.25 + 0.05 * i)
        out.append(
            dict(bytes=data, segment_index=f"078.{i:04d}", reciter_id=reciter, moshaf_id=moshaf)
        )
        out[-1].update(extra)
    return out


def reader(project, moshaf="4.0", purpose=RunPurpose.VALIDATION_DIAGNOSTIC, **kw):
    root, dataset, manifest = project
    return MuaalemShardReader(
        dataset / f"moshaf_{moshaf}" / "train-0.parquet",
        moshaf_id=moshaf,
        reciters=RECITERS,
        guard=ClipAccessGuard(purpose),
        storage=manifest,
        project_root=root,
        **kw,
    )


def test_requested_clips_decode_to_16_khz_mono_float32(project):
    root, dataset, manifest = project
    rows = rows_for("4.0", 4)
    register(manifest, root, write_shard(dataset / "moshaf_4.0" / "train-0.parquet", rows))
    r = reader(project)
    assert r.reciter_id == 4 and r.segment_indexes == {"078.0000", "078.0001", "078.0002"}
    samples = r.samples("078.0002")
    assert samples.dtype == np.float32 and samples.ndim == 1
    _, expected = tone(0.35)
    assert samples.shape == expected.shape and np.allclose(samples, expected, atol=1e-3)
    assert r.missing(["078.0001", "078.0009"]) == ["078.0009"]
    with pytest.raises(ShardAudioError, match="not in"):
        r.samples("078.0009")


def test_a_test_reciter_shard_is_never_opened(project, monkeypatch):
    root, dataset, manifest = project
    path = write_shard(dataset / "moshaf_1.0" / "train-0.parquet", rows_for("1.0", 1))
    register(manifest, root, path)
    opened = []
    monkeypatch.setattr(pq, "ParquetFile", lambda *a, **k: opened.append(a) or None)
    monkeypatch.setattr("ml.data.muaalem_audio.sha256_of", lambda p: opened.append(p) or "")
    for purpose in (RunPurpose.VALIDATION_DIAGNOSTIC, RunPurpose.TRAINING_RECITER_DIAGNOSTIC):
        with pytest.raises(ClipAccessRefused, match="test reciter"):
            reader(project, moshaf="1.0", purpose=purpose)
    assert opened == []


def test_wrong_split_for_the_purpose_is_refused(project):
    root, dataset, manifest = project
    register(
        manifest, root, write_shard(dataset / "moshaf_0.0" / "train-0.parquet", rows_for("0.0", 0))
    )
    with pytest.raises(ClipAccessRefused, match="training reciter|train reciter"):
        reader(project, moshaf="0.0")  # validation guard, training shard
    assert reader(project, moshaf="0.0", purpose=RunPurpose.TRAINING_RECITER_DIAGNOSTIC)


def test_a_file_outside_its_mushaf_folder_is_refused_before_opening(project):
    root, dataset, manifest = project
    path = write_shard(dataset / "moshaf_1.0" / "train-0.parquet", rows_for("1.0", 1))
    register(manifest, root, path)
    with pytest.raises(ShardAudioError, match="moshaf_4.0"):
        MuaalemShardReader(
            path,
            moshaf_id="4.0",
            reciters=RECITERS,
            guard=ClipAccessGuard(RunPurpose.VALIDATION_DIAGNOSTIC),
            storage=manifest,
            project_root=root,
        )


def test_unregistered_or_altered_shards_are_refused(project):
    root, dataset, manifest = project
    path = write_shard(dataset / "moshaf_4.0" / "train-0.parquet", rows_for("4.0", 4))
    with pytest.raises(ShardAudioError, match="storage-manifest"):
        reader(project)
    register(manifest, root, path, sha="0" * 64)
    with pytest.raises(ShardAudioError, match="SHA-256"):
        reader(project)


def test_size_mismatch_is_refused(project):
    root, dataset, manifest = project
    path = write_shard(dataset / "moshaf_4.0" / "train-0.parquet", rows_for("4.0", 4))
    register(manifest, root, path)
    with path.open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(ShardAudioError, match="size"):
        reader(project)


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"reciter_id": 12}, "another reciter"),
        ({"moshaf_id": "4.1"}, "another Mushaf"),
        ({"sample_rate": 8_000}, "16 kHz"),
    ],
)
def test_rows_must_match_the_shard(project, bad, match):
    root, dataset, manifest = project
    rows = rows_for("4.0", 4)
    rows[1].update(bad)
    register(manifest, root, write_shard(dataset / "moshaf_4.0" / "train-0.parquet", rows))
    with pytest.raises(ShardAudioError, match=match):
        reader(project)


def test_duplicate_segments_are_refused(project):
    root, dataset, manifest = project
    rows = rows_for("4.0", 4)
    rows[2]["segment_index"] = rows[0]["segment_index"]
    register(manifest, root, write_shard(dataset / "moshaf_4.0" / "train-0.parquet", rows))
    with pytest.raises(ShardAudioError, match="duplicate"):
        reader(project)


def test_stereo_wrong_rate_and_empty_clips_are_refused_not_converted(project):
    root, dataset, manifest = project
    stereo, _ = tone(channels=2)
    wrong_rate, _ = tone(rate=22_050)
    rows = rows_for("4.0", 4, n=3)
    rows[0]["bytes"], rows[1]["bytes"], rows[2]["bytes"] = stereo, wrong_rate, None
    register(manifest, root, write_shard(dataset / "moshaf_4.0" / "train-0.parquet", rows))
    r = reader(project)
    for index, match in (("078.0000", "channels"), ("078.0001", "Hz"), ("078.0002", "no audio")):
        with pytest.raises(ShardAudioError, match=match):
            r.samples(index)


def test_moshaf_reciters_come_from_the_manifest_and_must_be_unique(tmp_path):
    path = tmp_path / "split.jsonl"
    rows = [{"moshaf_id": "4.0", "reciter_id": 4}, {"moshaf_id": "0.0", "reciter_id": 0}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert moshaf_reciters(path) == {"4.0": 4, "0.0": 0}
    path.write_text(
        path.read_text(encoding="utf-8") + json.dumps({"moshaf_id": "4.0", "reciter_id": 5}),
        encoding="utf-8",
    )
    with pytest.raises(ShardAudioError, match="more than one reciter"):
        moshaf_reciters(path)
