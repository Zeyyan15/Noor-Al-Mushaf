"""Recitation Library endpoints (D-057): non-blocking while the shard check runs."""

from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.recitation_library import (
    LibraryUnavailableError,
    RecitationLibrary,
    get_recitation_library,
)


class _FakeLibrary:
    def __init__(self, ready: bool, error: bool = False) -> None:
        self.ready, self.error, self.calls = ready, error, 0

    def progress(self) -> tuple[bool, int, int]:
        if self.error:
            raise LibraryUnavailableError("missing")
        return (True, 10, 10) if self.ready else (False, 3, 10)

    def available_surahs(self, ayah_counts: dict[int, int]) -> dict[int, int]:
        self.calls += 1
        return {81: 8, 82: 10}

    def recordings(self, surah: int, ayah_count: int):  # noqa: ANN201
        self.calls += 1
        return [], [{"moshaf_id": "0.0", "reciter_english_name": "x"}]


def _client(lib: object) -> TestClient:
    app.dependency_overrides[get_recitation_library] = lambda: lib
    return TestClient(app)


def teardown_function() -> None:
    app.dependency_overrides.pop(get_recitation_library, None)


def test_list_answers_at_once_with_progress_while_checking() -> None:
    lib = _FakeLibrary(ready=False)
    body = _client(lib).get("/api/v1/library/surahs").json()
    assert body["ready"] is False and body["checked"] == 3 and body["total"] == 10
    assert body["surahs"] == []
    assert lib.calls == 0  # nothing blocked on the shard check


def test_list_when_ready_reports_counts() -> None:
    body = _client(_FakeLibrary(ready=True)).get("/api/v1/library/surahs").json()
    assert body["ready"] is True
    assert body["surahs"] == [
        {"surah_number": 81, "recordings": 8},
        {"surah_number": 82, "recordings": 10},
    ]


def test_surah_detail_answers_at_once_while_checking() -> None:
    lib = _FakeLibrary(ready=False)
    body = _client(lib).get("/api/v1/library/surahs/81").json()
    assert body["ready"] is False and body["recordings"] == [] and body["ayah_count"] == 29
    assert lib.calls == 0


def test_unavailable_library_is_a_503() -> None:
    response = _client(_FakeLibrary(ready=False, error=True)).get("/api/v1/library/surahs")
    assert response.status_code == 503


class _SlowReader:
    opened = 0
    lock = threading.Lock()

    def __init__(self) -> None:
        with _SlowReader.lock:
            _SlowReader.opened += 1
        time.sleep(0.05)
        self.segment_indexes = {"1"}


def test_concurrent_requests_open_each_shard_once() -> None:
    lib = RecitationLibrary()
    lib._loaded = True
    lib._split = {"0.0": "train", "2.1": "train"}
    lib._open_reader = lambda moshaf: _SlowReader()  # type: ignore[method-assign]
    _SlowReader.opened = 0
    threads = [threading.Thread(target=lib._reader, args=("0.0",)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert _SlowReader.opened == 1
    assert lib.progress()[1:] == (1, 2)  # one of two shards checked so far
    lib._reader("2.1")
    assert lib.progress() == (True, 2, 2)


def test_warm_up_failure_reports_unavailable() -> None:
    lib = RecitationLibrary()
    lib._warm_error = "the local recordings could not be checked"
    lib._warm_thread = threading.Thread(target=lambda: None)
    try:
        lib.progress()
    except LibraryUnavailableError:
        return
    raise AssertionError("expected LibraryUnavailableError")


def test_only_train_and_validation_reciters_are_offered() -> None:
    from ml.data.mualem_split import RECITER_SPLIT

    lib = get_recitation_library()
    try:
        lib._load()
    except LibraryUnavailableError:
        return  # dataset not on this computer
    test_reciters = {r for r, s in RECITER_SPLIT.items() if s == "test"}
    assert test_reciters  # the protected set exists
    assert set(lib._split.values()) <= {"train", "validation"}
