"""Cross-process one-run limit for frozen test runs (``file_lock``, ``TestRunLog``, ``run_guard``).

Real OS processes (``spawn``) and threads race to consume one authorization or register one
configuration. Exactly one may win. Synthetic hashes and temporary folders only; no audio.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from ml.acoustic.file_lock import ExclusiveFileLock, LockTimeout, create_once
from ml.acoustic.protocol_stats import TestRunLog, TestRunRefused
from ml.acoustic.run_guard import (
    ClipAccessGuard,
    ClipAccessRefused,
    RunPurpose,
    TestRunAuthorization,
    consumed_marker,
)

HASH = "ab" * 32
WORKERS = 6


def registered(tmp_path, config_hash: str = HASH) -> TestRunLog:
    log = TestRunLog(tmp_path / "test_runs.json")
    log.register(config_hash=config_hash, hardware="synthetic", audio_licence_status="synthetic")
    return log


def authorize(log: TestRunLog, config_hash: str = HASH) -> TestRunAuthorization:
    return TestRunAuthorization.from_log(
        log, config_hash=config_hash, authorized_by="user", approval_ref="synthetic-test"
    )


# -- workers (module level, so spawned processes can import them) ---------------------------


def _wait(start_at: float) -> None:
    while time.time() < start_at:
        time.sleep(0.001)


def consume_worker(args: tuple[TestRunAuthorization, float]) -> str:
    authorization, start_at = args
    guard = ClipAccessGuard(RunPurpose.FROZEN_TEST, authorization)
    _wait(start_at)
    try:
        guard.open_run()
    except ClipAccessRefused:
        return "refused"
    return "opened"


def register_worker(args: tuple[str, str, float]) -> str:
    log_path, config_hash, start_at = args
    _wait(start_at)
    try:
        TestRunLog(__import__("pathlib").Path(log_path)).register(
            config_hash=config_hash, hardware="synthetic", audio_licence_status="synthetic"
        )
    except TestRunRefused:
        return "refused"
    return "registered"


def _in_processes(fn, payloads):
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(payloads)) as pool:
        return pool.map(fn, payloads)


# -- single process ------------------------------------------------------------------------------


def test_create_once_is_exclusive(tmp_path):
    path = tmp_path / "m" / "x.json"
    assert create_once(path, {"a": 1}) is True
    assert create_once(path, {"a": 2}) is False
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}


def test_consumption_is_permanent_and_blocks_new_authorizations(tmp_path):
    log = registered(tmp_path)
    first = ClipAccessGuard(RunPurpose.FROZEN_TEST, authorize(log))
    first.open_run()
    marker = consumed_marker(log.path, HASH)
    record = json.loads(marker.read_text(encoding="utf-8"))
    assert record["config_hash"] == HASH and record["approval_ref"] == "synthetic-test"
    with pytest.raises(ClipAccessRefused, match="already started"):
        authorize(log)  # a fresh authorization for a consumed hash
    with pytest.raises(ClipAccessRefused, match="already opened"):
        first.open_run()


def test_two_authorizations_built_before_consumption_still_open_only_one_run(tmp_path):
    log = registered(tmp_path)
    a, b = authorize(log), authorize(log)
    ClipAccessGuard(RunPurpose.FROZEN_TEST, a).open_run()
    with pytest.raises(ClipAccessRefused, match="already started"):
        ClipAccessGuard(RunPurpose.FROZEN_TEST, b).open_run()


def test_threads_race_for_one_authorization(tmp_path):
    authorization = authorize(registered(tmp_path))
    start_at = time.time() + 0.3
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(consume_worker, [(authorization, start_at)] * 16))
    assert results.count("opened") == 1 and results.count("refused") == 15


def test_a_stale_lock_is_never_broken_automatically(tmp_path, monkeypatch):
    log = registered(tmp_path)
    log.lock_path.write_text("{}", encoding="utf-8")  # left by a "crashed" process
    monkeypatch.setattr(TestRunLog, "LOCK_TIMEOUT_S", 0.2)
    with pytest.raises(LockTimeout, match="never removed automatically"):
        log.register(config_hash="cd" * 32, hardware="h", audio_licence_status="s")
    assert log.lock_path.exists()
    log.lock_path.unlink()
    assert [e["config_hash"] for e in log.entries()] == [HASH]


def test_lock_is_released_after_an_exception(tmp_path):
    lock = tmp_path / "x.lock"
    with pytest.raises(RuntimeError):
        with ExclusiveFileLock(lock, timeout_s=1):
            raise RuntimeError("boom")
    assert not lock.exists()


def test_lock_serialises_threads(tmp_path):
    lock_path = tmp_path / "counter.lock"
    counter = tmp_path / "counter.txt"
    counter.write_text("0", encoding="utf-8")

    def bump(_: int) -> None:
        with ExclusiveFileLock(lock_path, timeout_s=20):
            value = int(counter.read_text(encoding="utf-8"))
            time.sleep(0.001)
            counter.write_text(str(value + 1), encoding="utf-8")

    threads = [threading.Thread(target=bump, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert counter.read_text(encoding="utf-8") == "20"


# -- separate OS processes ----------------------------------------------------------------------


def test_processes_race_for_one_authorization(tmp_path):
    authorization = authorize(registered(tmp_path))
    start_at = time.time() + 6.0  # every process is up before the race starts
    results = _in_processes(consume_worker, [(authorization, start_at)] * WORKERS)
    assert results.count("opened") == 1, results
    assert results.count("refused") == WORKERS - 1
    assert consumed_marker(tmp_path / "test_runs.json", HASH).exists()


def test_processes_race_to_register_one_configuration(tmp_path):
    log_path = str(tmp_path / "test_runs.json")
    start_at = time.time() + 6.0
    results = _in_processes(register_worker, [(log_path, HASH, start_at)] * WORKERS)
    assert results.count("registered") == 1, results
    entries = TestRunLog(tmp_path / "test_runs.json").entries()
    assert [e["config_hash"] for e in entries] == [HASH]


def test_processes_registering_different_configurations_lose_no_entry(tmp_path):
    log_path = str(tmp_path / "test_runs.json")
    hashes = [f"{i:02x}" * 32 for i in range(WORKERS)]
    start_at = time.time() + 6.0
    results = _in_processes(register_worker, [(log_path, h, start_at) for h in hashes])
    assert results == ["registered"] * WORKERS
    entries = TestRunLog(tmp_path / "test_runs.json").entries()
    assert sorted(e["config_hash"] for e in entries) == sorted(hashes)
