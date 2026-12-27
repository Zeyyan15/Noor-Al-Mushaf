"""D-042 storage helpers (``ml/data/audio_storage.py``).

SYNTHETIC bytes and an injected fetcher only: no network, no dataset file, no audio. Every path
lives under pytest's temporary folder.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from ml.data import audio_storage as st
from ml.data.audio_storage import (
    ExpectedFile,
    StorageError,
    StorageManifest,
    check_free_space,
    delete_partials,
    download_files,
    find_partials,
    install_verified,
    read_expected_files,
    record_existing,
)

PAYLOAD = b"synthetic shard bytes, not audio" * 10


def expected(path="moshaf_4.0/train-0.parquet", data=PAYLOAD, **changes):
    fields = dict(path_in_repo=path, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
    fields.update(changes)
    return ExpectedFile(**fields)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    dataset_dir = root / "data" / "raw" / "muaalem" / "muaalem-annotated-v3"
    dataset_dir.mkdir(parents=True)
    manifest = StorageManifest(root / "data" / "manifests" / "private" / "storage.jsonl", root)
    return root, dataset_dir, manifest


def fetcher(contents):
    calls = []

    def fetch(f, run_dir):
        calls.append(f.path_in_repo)
        temp = run_dir / (f.path_in_repo.replace("/", "_") + ".incomplete")
        temp.write_bytes(contents[f.path_in_repo])
        return temp

    fetch.calls = calls
    return fetch


def run(project, files, contents, **changes):
    root, dataset_dir, manifest = project
    kwargs = dict(
        fetch=fetcher(contents),
        project_root=root,
        dataset_dir=dataset_dir,
        manifest=manifest,
        dataset=st.MUAALEM_DATASET,
        revision=st.MUAALEM_REVISION,
        approval_ref="G4",
        allowed_prefixes=st.VALIDATION_MUSHAFS,
        margin_bytes=0,
    )
    kwargs.update(changes)
    return download_files(files, **kwargs)


def interim_is_empty(root):
    interim = root / "data" / "interim"
    return not interim.exists() or not any(interim.iterdir())


# -- expected files ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"path_in_repo": "../escape.parquet"},
        {"path_in_repo": "/abs.parquet"},
        {"sha256": "ABC"},
        {"size_bytes": 0},
    ],
)
def test_expected_files_are_checked(changes):
    with pytest.raises(StorageError):
        expected(**changes)


def test_expected_file_list_is_read_from_json_lines(tmp_path):
    f = expected()
    path = tmp_path / "expected.jsonl"
    path.write_text(
        json.dumps({"path_in_repo": f.path_in_repo, "sha256": f.sha256, "size_bytes": f.size_bytes})
        + "\n\n",
        encoding="utf-8",
    )
    assert read_expected_files(path) == [f]


# -- the download sequence ------------------------------------------------------------------------


def test_verified_files_are_installed_and_recorded(project):
    root, dataset_dir, manifest = project
    files = [expected(), expected("moshaf_12.0/train-0.parquet", PAYLOAD + b"x")]
    contents = {files[0].path_in_repo: PAYLOAD, files[1].path_in_repo: PAYLOAD + b"x"}
    report = run(project, files, contents)
    assert report.error is None and report.cleaned_up
    assert (dataset_dir / files[0].path_in_repo).read_bytes() == PAYLOAD
    entries = manifest.entries()
    assert [e.path for e in entries] == [
        "data/raw/muaalem/muaalem-annotated-v3/moshaf_4.0/train-0.parquet",
        "data/raw/muaalem/muaalem-annotated-v3/moshaf_12.0/train-0.parquet",
    ]
    assert {e.revision for e in entries} == {st.MUAALEM_REVISION}
    assert {e.approval_ref for e in entries} == {"G4"}
    assert {e.sha256_source for e in entries} == {st.SHA256_LOCAL}
    assert interim_is_empty(root)


def test_checksum_mismatch_deletes_the_partial_file_and_stops(project):
    root, dataset_dir, manifest = project
    files = [expected(), expected("moshaf_27.0/train-0.parquet")]
    contents = {files[0].path_in_repo: b"X" * len(PAYLOAD), files[1].path_in_repo: PAYLOAD}
    report = run(project, files, contents)
    assert "SHA-256" in report.error and report.installed == ()
    assert not (dataset_dir / files[0].path_in_repo).exists()
    assert not (dataset_dir / files[1].path_in_repo).exists()  # stopped at the first failure
    assert manifest.entries() == [] and interim_is_empty(root) and report.cleaned_up


def test_size_mismatch_is_caught_before_hashing(project):
    files = [expected()]
    report = run(project, files, {files[0].path_in_repo: PAYLOAD[:-1]})
    assert "size" in report.error and report.installed == ()


def test_fetch_failure_is_reported_and_cleaned_up(project):
    root, _, manifest = project

    def broken(f, run_dir):
        (run_dir / "half.incomplete").write_bytes(b"partial")
        raise ConnectionError("network dropped")

    report = run(project, [expected()], {}, fetch=broken)
    assert report.error == "ConnectionError: network dropped"
    assert interim_is_empty(root) and manifest.entries() == []


def test_no_download_without_approval_or_outside_the_approved_scope(project):
    contents = {"moshaf_1.0/test.parquet": PAYLOAD}
    with pytest.raises(StorageError, match="approval"):
        run(project, [expected()], {}, approval_ref=" ")
    with pytest.raises(StorageError, match="approved scope"):  # a test-reciter Mushaf
        run(project, [expected("moshaf_1.0/test.parquet")], contents)


def test_stored_files_are_never_downloaded_again_or_overwritten(project):
    _, dataset_dir, manifest = project
    f = expected()
    (dataset_dir / "moshaf_4.0").mkdir()
    (dataset_dir / f.path_in_repo).write_bytes(b"existing")
    with pytest.raises(StorageError, match="already stored"):
        run(project, [f], {f.path_in_repo: PAYLOAD})
    assert (dataset_dir / f.path_in_repo).read_bytes() == b"existing"


def test_space_check_runs_before_anything_starts(project, monkeypatch):
    root, _, _ = project
    monkeypatch.setattr(st.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    fetch = fetcher({})
    with pytest.raises(StorageError, match="not enough space"):
        run(project, [expected()], {}, fetch=fetch)
    assert fetch.calls == [] and interim_is_empty(root)


def test_free_space_includes_the_margin(tmp_path, monkeypatch):
    monkeypatch.setattr(st.shutil, "disk_usage", lambda p: type("U", (), {"free": 100})())
    assert check_free_space(tmp_path / "missing" / "dir", 60, margin_bytes=40) == 100
    with pytest.raises(StorageError):
        check_free_space(tmp_path, 61, margin_bytes=40)


def test_fetcher_writing_outside_the_run_folder_is_refused(project, tmp_path):
    outside = tmp_path / "elsewhere.bin"

    def stray(f, run_dir):
        outside.write_bytes(PAYLOAD)
        return outside

    report = run(project, [expected()], {}, fetch=stray)
    assert "outside the run folder" in report.error and not outside.exists()


def test_manifest_refuses_duplicate_paths(project, tmp_path):
    root, dataset_dir, manifest = project
    f = expected()
    temp = tmp_path / "t.incomplete"
    temp.write_bytes(PAYLOAD)
    entry = install_verified(
        temp, f, dataset_dir=dataset_dir, manifest=manifest, dataset="d", revision="r",
        approval_ref="G4",
    )  # fmt: skip
    with pytest.raises(StorageError, match="already in the storage manifest"):
        manifest.add(entry)


# -- partial files and the deletion log (G5 needs its own approval) -------------------------------


def test_partials_are_found_by_name_and_deleted_with_a_log(tmp_path):
    cache = tmp_path / ".cache" / "download" / "moshaf_5.0"
    cache.mkdir(parents=True)
    (cache / "abc.incomplete").write_bytes(b"12345")
    (cache / "keep.parquet").write_bytes(b"kept")
    assert [(p.name, n) for p, n in find_partials(tmp_path)] == [("abc.incomplete", 5)]
    log = tmp_path / "deletions.jsonl"
    with pytest.raises(StorageError, match="approval"):
        delete_partials(tmp_path, log_path=log, dataset="d", revision="r", who="owner",
                        approval_ref="")  # fmt: skip
    removed = delete_partials(
        tmp_path, log_path=log, dataset="d", revision="r", who="owner", approval_ref="G5"
    )
    assert removed == [("abc.incomplete", 5)] and (cache / "keep.parquet").exists()
    record = json.loads(log.read_text(encoding="utf-8"))
    assert (record["file_count"], record["total_bytes"], record["approval_ref"]) == (1, 5, "G5")
    assert set(record) == {
        "date", "dataset", "revision", "file_count", "total_bytes", "files", "reason", "who",
        "approval_ref",
    }  # fmt: skip


def test_validation_scope_is_the_three_validation_mushafs():
    from ml.data.mualem_split import RECITER_SPLIT

    validation = sorted(r for r, s in RECITER_SPLIT.items() if s == "validation")
    assert validation == [4, 12, 27]
    assert st.VALIDATION_MUSHAFS == ("moshaf_4.0", "moshaf_12.0", "moshaf_27.0")


# -- S-1: files already on disk, published hashes (D-047) -------------------------------------


def test_existing_files_are_recorded_with_published_hashes_without_opening_them(
    project, monkeypatch
):
    root, dataset_dir, manifest = project
    f = expected("moshaf_1.0/train-0.parquet")
    (dataset_dir / "moshaf_1.0").mkdir()
    (dataset_dir / f.path_in_repo).write_bytes(PAYLOAD)
    opened = []
    real_open = st.Path.open

    def spy(self, *a, **k):
        if self.name.endswith(".parquet"):
            opened.append(self.name)
        return real_open(self, *a, **k)

    monkeypatch.setattr(st.Path, "open", spy)
    monkeypatch.setattr(st, "sha256_of", lambda p: pytest.fail("must not hash"))
    entries = record_existing(
        [f], dataset_dir=dataset_dir, manifest=manifest, dataset="d", revision="r",
        approval_ref="D-047",
    )  # fmt: skip
    assert opened == []
    assert entries[0].sha256_source == st.SHA256_PUBLISHED
    assert manifest.entries()[0].path.endswith("moshaf_1.0/train-0.parquet")


def test_existing_files_need_matching_sizes_and_nothing_is_recorded_otherwise(project):
    _, dataset_dir, manifest = project
    good, bad = expected("moshaf_0.0/a.parquet"), expected("moshaf_0.0/b.parquet")
    (dataset_dir / "moshaf_0.0").mkdir()
    (dataset_dir / good.path_in_repo).write_bytes(PAYLOAD)
    (dataset_dir / bad.path_in_repo).write_bytes(PAYLOAD + b"!")
    with pytest.raises(StorageError, match="published"):
        record_existing(
            [good, bad], dataset_dir=dataset_dir, manifest=manifest, dataset="d", revision="r",
            approval_ref="D-047",
        )  # fmt: skip
    assert manifest.entries() == []
    with pytest.raises(StorageError, match="approval"):
        record_existing(
            [good], dataset_dir=dataset_dir, manifest=manifest, dataset="d", revision="r",
            approval_ref="",
        )  # fmt: skip
