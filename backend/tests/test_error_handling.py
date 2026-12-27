"""A10: backend error handling and recovery catalogue.

Each test is tagged with its failure ID from ``docs/A10_FAILURE_TESTS.md``. The A6
tests in ``test_recitation_api.py`` already cover the check order and most HTTP
mappings in detail; this file adds what A10 needs on top:

* the background expiry sweep (an abandoned session is released even if no
  further request ever arrives);
* one table that sends every defined invalid-input / recoverable failure and
  checks the A1 ``ErrorBody`` schema, the HTTP status, that no stack trace,
  exception text or audio leaks, and that no position is reported on failure;
* recovery after each recoverable failure (the next chunk is processed).

All audio is synthetic; the provider is a test double that recognises nothing.
No model, microphone, disk or network is used.
"""

from __future__ import annotations

import asyncio
import logging
import re
import struct
import threading
from collections.abc import Callable, Iterator
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1.recitation import (
    get_recitation_service,
    get_sweep_interval_seconds,
    sweep_periodically,
)
from backend.app.api.v1.schemas import ErrorBody, TrackingUpdate
from backend.app.core.config import get_settings
from backend.app.core.recitation_config import RecitationLimits, load_recitation_config
from backend.app.main import SWEEP_TASK_NAME, app
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_sessions import RecitationService
from ml.tracking.contracts import (
    AUDIO_CONTENT_TYPE,
    AudioChunk,
    ProviderCapabilities,
    ProviderHealth,
    ProviderInfo,
    ProviderUnavailableError,
    RecognitionResult,
    RecognitionTimings,
    Token,
)
from ml.tracking.vocabulary import (
    ErrorCode,
    ProviderKind,
    RecognitionStatus,
    SessionState,
    TrackingStatus,
    UnitType,
)

SESSIONS = "/api/v1/recitation/sessions"
FATIHA = "1:1-1:7"
LIMITS = RecitationLimits(
    max_chunk_samples=16000,
    max_chunks_per_session=50,
    max_session_age_seconds=7200,
    inactivity_timeout_seconds=600,
    max_concurrent_sessions=3,
    ended_session_retention_seconds=600,
    max_retained_ended_sessions=10,
)
# Anything that would show a stack trace, an exception class or a source path.
LEAK_PATTERNS = re.compile(
    r"Traceback|File \"|\.py\b|Exception|Error:|KeyError|RuntimeError|secret-provider-text",
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Stream:
    def __init__(self, session_id: UUID) -> None:
        self.session_id = session_id
        self.closed = False


class Provider:
    """TEST DOUBLE. Returns whatever the test sets in ``behaviour``; recognises nothing."""

    def __init__(self) -> None:
        self.info = ProviderInfo(
            provider_id="a10-test-double",
            version="0",
            kind=ProviderKind.SCRIPTED,
            capabilities=ProviderCapabilities(
                unit_type=UnitType.WORD,
                emits_tokens=True,
                emits_token_timing=False,
                emits_confidence=False,
                emits_frame_posteriors=False,
            ),
        )
        self.streams: list[Stream] = []
        self.behaviour: Callable[[Provider, AudioChunk], RecognitionResult] = Provider.no_speech

    def load(self) -> None:
        pass

    def health(self) -> ProviderHealth:
        return ProviderHealth(ready=True)

    def open_stream(self, session_id: UUID) -> Stream:
        stream = Stream(session_id)
        self.streams.append(stream)
        return stream

    def close_stream(self, handle: Stream) -> None:
        handle.closed = True

    def process(self, handle: Stream, chunk: AudioChunk) -> RecognitionResult:
        return self.behaviour(self, chunk)

    def make(self, chunk: AudioChunk, status: RecognitionStatus, **kw) -> RecognitionResult:
        return RecognitionResult(
            provider_id=self.info.provider_id,
            provider_kind=self.info.kind,
            provider_version=self.info.version,
            sequence_number=chunk.sequence_number,
            status=status,
            timings=RecognitionTimings(inference_ms=1.0),
            **kw,
        )

    def no_speech(self, chunk: AudioChunk) -> RecognitionResult:
        return self.make(chunk, RecognitionStatus.NO_SPEECH)

    def words(self, chunk: AudioChunk, texts: list[str]) -> RecognitionResult:
        tokens = tuple(Token(text=t, unit_type=UnitType.WORD) for t in texts)
        return self.make(chunk, RecognitionStatus.OK, tokens=tokens)

    @property
    def open_streams(self) -> int:
        return sum(1 for s in self.streams if not s.closed)


class Rig:
    def __init__(self, timeout_ms: int = 2000) -> None:
        self.provider = Provider()
        self.clock = Clock()
        self.service = RecitationService(
            provider=self.provider,
            limits=LIMITS,
            timeout_ms=timeout_ms,
            content=get_quran_content_service(),
            clock=self.clock,
        )
        self.client = TestClient(app)

    def create(self) -> str:
        response = self.client.post(SESSIONS, json={"passage_id": FATIHA})
        assert response.status_code == 201, response.text
        return response.json()["session_id"]

    def send(self, sid: str, seq: int, body: bytes | None = None, **headers: str):
        if body is None:
            body = struct.pack(">8000h", *([100] * 8000))
        sent = {
            "Content-Type": AUDIO_CONTENT_TYPE,
            "X-Sequence-Number": str(seq),
            "X-Stream-Start-Ms": str(seq * 500),
        }
        sent.update({k.replace("_", "-"): v for k, v in headers.items()})
        return self.client.post(f"{SESSIONS}/{sid}/audio", content=body, headers=sent)


@pytest.fixture
def rig_factory() -> Iterator[Callable[..., Rig]]:
    rigs: list[Rig] = []

    def build(**kw) -> Rig:
        rig = Rig(**kw)
        rigs.append(rig)
        app.dependency_overrides[get_recitation_service] = lambda: rig.service
        return rig

    yield build
    app.dependency_overrides.pop(get_recitation_service, None)
    for rig in rigs:
        rig.service.shutdown()


@pytest.fixture
def rig(rig_factory) -> Rig:
    return rig_factory()


def fatiha_words() -> list[str]:
    passage = get_quran_content_service().get_assembled_passage(FATIHA)
    return [w.display_text for w in passage.words]


def assert_safe_error(response, status: int, code: ErrorCode) -> ErrorBody:
    """A1 schema, exact status and code, and nothing internal or audio-like leaked."""
    assert response.status_code == status, response.text
    body = ErrorBody.model_validate(response.json())  # A1 ErrorBody, extra keys forbidden
    assert body.error_code is code
    assert body.message and len(body.message) < 300
    assert not LEAK_PATTERNS.search(response.text), response.text
    # A failure never reports a position as if it were a processed update.
    assert "position" not in response.json() and "status" not in response.json()
    return body


# ---------------------------------------------------------------------------
# B-SWEEP: background expiry releases abandoned sessions (A10)
# ---------------------------------------------------------------------------


def test_sweep_interval_is_configured() -> None:
    config = load_recitation_config(get_settings())
    assert config.sweep_interval_seconds == 30
    assert get_sweep_interval_seconds() == 30


def test_background_sweep_releases_an_abandoned_session_without_any_request(rig: Rig) -> None:
    """B-SWEEP-1: a closed tab or lost network never sends End; the timer still frees it."""
    sid = rig.create()
    assert rig.send(sid, 0).status_code == 200
    assert rig.provider.open_streams == 1
    rig.clock.now += LIMITS.inactivity_timeout_seconds  # idle past the limit

    async def run_briefly() -> None:
        task = asyncio.create_task(sweep_periodically(rig.service, 0.01))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if rig.provider.open_streams == 0:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_briefly())
    assert rig.provider.open_streams == 0
    assert rig.service.live_session_count == 0
    session = rig.service._sessions[UUID(sid)]
    assert session.state is SessionState.EXPIRED
    assert session.tracker is None and session.aligner is None and session.stream is None
    # The client learns this on its next request: 409, never a processed result.
    assert_safe_error(rig.send(sid, 1), 409, ErrorCode.SESSION_NOT_ACTIVE)


def test_background_sweep_leaves_active_sessions_alone(rig: Rig) -> None:
    sid = rig.create()
    rig.clock.now += LIMITS.inactivity_timeout_seconds - 1

    async def run_briefly() -> None:
        task = asyncio.create_task(sweep_periodically(rig.service, 0.01))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_briefly())
    assert rig.provider.open_streams == 1
    assert rig.send(sid, 0).status_code == 200


def test_background_sweep_survives_a_failing_sweep(rig: Rig, monkeypatch, caplog) -> None:
    """B-SWEEP-2: one failing sweep is logged by type name only and the loop continues."""
    calls = {"n": 0}

    def flaky() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("secret-provider-text")

    monkeypatch.setattr(rig.service, "sweep", flaky)

    async def run_briefly() -> None:
        task = asyncio.create_task(sweep_periodically(rig.service, 0.01))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if calls["n"] >= 3:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with caplog.at_level(logging.WARNING):
        asyncio.run(run_briefly())
    assert calls["n"] >= 3
    assert "RuntimeError" in caplog.text
    assert "secret-provider-text" not in caplog.text


def test_app_lifespan_starts_and_stops_the_sweeper() -> None:
    """The real app starts the sweeper at startup and cancels it cleanly at shutdown."""

    async def task_names() -> list[str]:
        return [t.get_name() for t in asyncio.all_tasks()]

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert SWEEP_TASK_NAME in client.portal.call(task_names)
    # Leaving the block runs shutdown; the cancelled sweeper must not raise there.


# ---------------------------------------------------------------------------
# Failure catalogue: every defined failure, A1 schema, no leaks, no position
# ---------------------------------------------------------------------------

BIG = struct.pack(">8000h", *([100] * 8000))


def _raise(exc: Exception):
    def behaviour(provider: Provider, chunk: AudioChunk) -> RecognitionResult:
        raise exc

    return behaviour


# (failure ID, how to provoke it, expected status, expected code, carries `recitation`?)
CHUNK_FAILURES = [
    ("B-01 unknown session", "unknown", 404, ErrorCode.SESSION_NOT_FOUND, False),
    ("B-02 malformed session id", "malformed-id", 404, ErrorCode.SESSION_NOT_FOUND, False),
    ("B-03 unsupported format", "content-type", 415, ErrorCode.UNSUPPORTED_AUDIO_FORMAT, False),
    ("B-04 malformed header", "bad-header", 400, ErrorCode.INVALID_HEADER, False),
    ("B-05 odd byte length", "odd", 400, ErrorCode.MALFORMED_AUDIO, True),
    ("B-06 empty body", "empty", 422, ErrorCode.EMPTY_AUDIO, True),
    ("B-07 unusable audio", "unusable", 422, ErrorCode.UNUSABLE_AUDIO, True),
    ("B-08 provider unavailable", "unavailable", 503, ErrorCode.PROVIDER_UNAVAILABLE, True),
    ("B-09 provider exception", "provider-raises", 500, ErrorCode.RECOGNITION_FAILED, True),
    ("B-10 provider error result", "provider-error", 500, ErrorCode.RECOGNITION_FAILED, True),
    ("B-11 duplicate chunk", "duplicate", 409, ErrorCode.DUPLICATE_SEQUENCE, False),
    ("B-12 sequence gap", "gap", 409, ErrorCode.SEQUENCE_GAP, False),
    ("B-13 oversized chunk", "oversized", 413, ErrorCode.PAYLOAD_TOO_LARGE, False),
]


def _provoke(rig: Rig, sid: str, how: str):
    """Send chunk 1 in the failing way (chunk 0 has already been accepted)."""
    if how == "unknown":
        return rig.send("00000000-0000-4000-8000-000000000000", 1)
    if how == "malformed-id":
        return rig.send("not-a-session", 1)
    if how == "content-type":
        return rig.send(sid, 1, Content_Type="audio/wav")
    if how == "bad-header":
        return rig.send(sid, 1, X_Stream_Start_Ms="soon")
    if how == "odd":
        return rig.send(sid, 1, b"\x00\x01\x02")
    if how == "empty":
        return rig.send(sid, 1, b"")
    if how == "unusable":
        rig.provider.behaviour = lambda p, c: p.make(
            c, RecognitionStatus.INVALID_AUDIO, error_code=ErrorCode.UNUSABLE_AUDIO
        )
        return rig.send(sid, 1)
    if how == "unavailable":
        rig.provider.behaviour = _raise(ProviderUnavailableError("secret-provider-text"))
        return rig.send(sid, 1)
    if how == "provider-raises":
        rig.provider.behaviour = _raise(RuntimeError("secret-provider-text"))
        return rig.send(sid, 1)
    if how == "provider-error":
        rig.provider.behaviour = lambda p, c: p.make(
            c, RecognitionStatus.ERROR, error_code=ErrorCode.RECOGNITION_FAILED
        )
        return rig.send(sid, 1)
    if how == "duplicate":
        return rig.send(sid, 0)
    if how == "gap":
        return rig.send(sid, 3)
    if how == "oversized":
        return rig.send(sid, 1, struct.pack(">20000h", *([1] * 20000)))
    raise AssertionError(how)


@pytest.mark.parametrize(
    ("failure_id", "how", "status", "code", "has_recitation"),
    CHUNK_FAILURES,
    ids=[f[0] for f in CHUNK_FAILURES],
)
def test_failure_catalogue_is_safe_and_recoverable(
    rig: Rig, failure_id, how, status, code, has_recitation
) -> None:
    words = fatiha_words()
    rig.provider.behaviour = lambda p, c: p.words(c, words[:3])
    sid = rig.create()
    first = TrackingUpdate.model_validate(rig.send(sid, 0).json())
    before = (first.last_valid_position, first.last_valid_word_id)

    body = assert_safe_error(_provoke(rig, sid, how), status, code)
    assert (body.recitation is not None) is has_recitation
    if body.recitation is not None:
        # The rejection carries the unchanged last confirmed highlight, never a new one.
        assert body.recitation.status in (
            TrackingStatus.INVALID_AUDIO,
            TrackingStatus.PROCESSING_ERROR,
        )
        assert (body.recitation.last_valid_position, body.recitation.last_valid_word_id) == before

    # Recovery: the session is still usable; the next expected chunk is processed.
    rig.provider.behaviour = Provider.no_speech
    session = rig.client.get(f"{SESSIONS}/{sid}").json()
    assert session["state"] == "ACTIVE"
    assert (session["last_valid_position"], session["last_valid_word_id"]) == before
    next_seq = session["last_sequence_number"] + 1
    recovered = rig.send(sid, next_seq)
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["last_valid_position"] == before[0]


def test_provider_timeout_is_503_safe_and_recoverable(rig_factory) -> None:
    """B-14: a timed-out provider is 503 PROVIDER_TIMEOUT; the next chunk recovers."""
    rig = rig_factory(timeout_ms=100)
    release = threading.Event()

    def slow(provider: Provider, chunk: AudioChunk) -> RecognitionResult:
        release.wait(5)
        return provider.no_speech(chunk)

    sid = rig.create()
    rig.provider.behaviour = slow
    body = assert_safe_error(rig.send(sid, 0), 503, ErrorCode.PROVIDER_TIMEOUT)
    assert body.recitation is not None
    assert body.recitation.status is TrackingStatus.PROCESSING_ERROR
    release.set()
    rig.provider.behaviour = Provider.no_speech
    assert rig.send(sid, 1).status_code == 200


def test_unexpected_failure_is_500_internal_error_and_releases_everything(
    rig: Rig, monkeypatch
) -> None:
    """B-15 (D-034): plain INTERNAL_ERROR, no `recitation`, session closed, no leak."""
    sid = rig.create()

    def broken(*args, **kwargs):
        raise KeyError("secret-provider-text")

    monkeypatch.setattr(rig.service, "_run_pipeline", broken)
    body = assert_safe_error(rig.send(sid, 0), 500, ErrorCode.INTERNAL_ERROR)
    assert body.recitation is None
    assert rig.provider.open_streams == 0
    assert rig.service.live_session_count == 0
    assert_safe_error(rig.send(sid, 1), 409, ErrorCode.SESSION_NOT_ACTIVE)


def test_unexpected_failure_anywhere_in_a_route_is_a_safe_500(rig: Rig, monkeypatch) -> None:
    """B-16: the catch-all handler returns the A1 body, never the exception text."""

    def broken(*args, **kwargs):
        raise RuntimeError("secret-provider-text")

    monkeypatch.setattr(rig.service, "get_session", broken)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.get(f"{SESSIONS}/00000000-0000-4000-8000-000000000000")
    body = assert_safe_error(response, 500, ErrorCode.INTERNAL_ERROR)
    assert body.recitation is None


@pytest.mark.parametrize("action", ["pause", "resume", "end"])
def test_lifecycle_actions_on_expired_session_are_explicit(rig: Rig, action: str) -> None:
    """B-17: pause, resume or end on an expired session: 409, explicit code, A1 body."""
    sid = rig.create()
    rig.clock.now += LIMITS.inactivity_timeout_seconds
    rig.service.sweep()
    response = rig.client.post(f"{SESSIONS}/{sid}/{action}")
    if action == "end":
        # Ending an already-ended session is idempotent (A6): 200, no new position.
        assert response.status_code == 200, response.text
        assert response.json()["state"] in ("EXPIRED", "ENDED")
    else:
        assert_safe_error(response, 409, ErrorCode.SESSION_NOT_ACTIVE)


def test_forgotten_session_is_404_session_not_found(rig: Rig) -> None:
    """B-18: after retention (or a backend restart) the server no longer knows the ID."""
    sid = rig.create()
    rig.clock.now += LIMITS.inactivity_timeout_seconds
    rig.service.sweep()
    rig.clock.now += LIMITS.ended_session_retention_seconds
    rig.service.sweep()
    assert_safe_error(rig.send(sid, 0), 404, ErrorCode.SESSION_NOT_FOUND)
    assert_safe_error(rig.client.get(f"{SESSIONS}/{sid}"), 404, ErrorCode.SESSION_NOT_FOUND)


# ---------------------------------------------------------------------------
# D-037: unknown routes and unsupported methods use the A1 ErrorBody
# ---------------------------------------------------------------------------

UNKNOWN_SESSION = "00000000-0000-4000-8000-000000000000"


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/nope",  # unknown API route
        "/api/v1/recitation/sessions/x/y/z",  # deeper than any API route
        "/api/v2/surahs",  # unknown API version
        "/",  # non-API route: the backend serves no pages, same policy app-wide
        "/favicon.ico",
    ],
)
def test_unknown_route_is_404_route_not_found(path: str) -> None:
    client = TestClient(app)
    for method in ("get", "post", "delete"):
        body = assert_safe_error(getattr(client, method)(path), 404, ErrorCode.ROUTE_NOT_FOUND)
        assert body.recitation is None and body.details is None
        assert set(getattr(client, method)(path).json()) == {"error_code", "message"}


@pytest.mark.parametrize(
    ("method", "path", "allow"),
    [
        ("delete", "/api/v1/surahs", {"GET"}),
        ("post", "/api/v1/passages/1:1-1:7", {"GET"}),
        ("put", f"{SESSIONS}/{UNKNOWN_SESSION}/pause", {"POST"}),
        ("get", f"{SESSIONS}/{UNKNOWN_SESSION}/audio", {"POST"}),
        ("patch", f"{SESSIONS}/{UNKNOWN_SESSION}", {"GET"}),
        ("get", "/health", None),  # sanity: an allowed method is not a 405
    ],
)
def test_unsupported_method_is_405_with_allow_header(method: str, path: str, allow) -> None:
    response = getattr(TestClient(app), method)(path)
    if allow is None:
        assert response.status_code == 200
        return
    assert_safe_error(response, 405, ErrorCode.METHOD_NOT_ALLOWED)
    # Standard HTTP: 405 carries Allow, listing the methods the route supports.
    advertised = {m.strip() for m in response.headers["allow"].split(",")}
    assert advertised == allow
    # The method check happens before any session lookup: nothing about the session leaks.
    assert "session" not in response.json()["message"].lower()


def test_unknown_session_keeps_session_not_found(rig: Rig) -> None:
    """D-037 must not change application 404s (A6 behaviour unchanged)."""
    for response in (
        rig.client.get(f"{SESSIONS}/{UNKNOWN_SESSION}"),
        rig.client.post(f"{SESSIONS}/{UNKNOWN_SESSION}/pause"),
        rig.client.post(f"{SESSIONS}/{UNKNOWN_SESSION}/end"),
        rig.send(UNKNOWN_SESSION, 0),
        rig.client.get(f"{SESSIONS}/not-a-uuid"),
    ):
        assert_safe_error(response, 404, ErrorCode.SESSION_NOT_FOUND)


def test_unknown_passage_keeps_passage_not_found() -> None:
    assert_safe_error(
        TestClient(app).get("/api/v1/passages/1:8-1:9"), 404, ErrorCode.PASSAGE_NOT_FOUND
    )


def test_route_errors_are_not_counted_as_processing_failures() -> None:
    """New codes are request-level only: neither an audio nor a processing category."""
    from ml.tracking.vocabulary import INVALID_AUDIO_CODES, PROCESSING_ERROR_CODES

    for code in (ErrorCode.ROUTE_NOT_FOUND, ErrorCode.METHOD_NOT_ALLOWED):
        assert code not in INVALID_AUDIO_CODES and code not in PROCESSING_ERROR_CODES
