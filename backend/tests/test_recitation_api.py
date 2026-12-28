"""A6: recitation session and audio-chunk API (API-02/03/04/05/11/12).

The app has no recognition provider in A6, so the processing path is exercised
with **test-only provider doubles** defined in this file and injected through a
FastAPI dependency override. They are not the A7 scripted provider, are never
registered in the application, and prove only that the session, validation and
error pipeline is correct, not that any speech is recognised. All audio is
synthetic; no microphone, model or network is used.
"""

from __future__ import annotations

import builtins
import io
import logging
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1.recitation import get_recitation_service
from backend.app.api.v1.schemas import (
    PROVIDER_DISCLOSURE_LABELS,
    EndSessionResponse,
    ErrorBody,
    SessionResponse,
    TrackingUpdate,
)
from backend.app.core.config import get_settings
from backend.app.core.recitation_config import RecitationLimits, load_recitation_config
from backend.app.core.recognition_config import (
    RecognitionSettings,
    ScriptedProviderForbiddenError,
)
from backend.app.main import app
from backend.app.services.audio_wire import l16_big_endian_to_pcm_s16le
from backend.app.services.provider_registry import (
    PROVIDER_FACTORIES,
    ProviderConfigurationError,
    build_provider,
)
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_sessions import (
    REASON_PROVIDER_NOT_CONFIGURED,
    REASON_PROVIDER_NOT_READY,
    REASON_SESSION_CAPACITY,
    SESSION_CAPACITY_MESSAGE,
    RecitationService,
)
from ml.data.quran_passages import AssembledPassage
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
FULL_CHUNK_SAMPLES = 8000

# ---------------------------------------------------------------------------
# Test-only doubles
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeStream:
    def __init__(self, session_id: UUID) -> None:
        self._session_id = session_id
        self.closed = False

    @property
    def session_id(self) -> UUID:
        return self._session_id


Behaviour = Callable[["DoubleProvider", AudioChunk], RecognitionResult]


class DoubleProvider:
    """TEST DOUBLE. Returns whatever the test scripts; recognises nothing."""

    def __init__(self) -> None:
        self.info = ProviderInfo(
            provider_id="a6-test-double",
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
        self.ready = True
        self.open_error: Exception | None = None
        self.streams: list[FakeStream] = []
        self.received: list[bytes] = []  # test memory only, for byte-order checks
        self.behaviour: Behaviour = lambda p, c: p.no_speech(c)

    def load(self) -> None:
        pass

    def health(self) -> ProviderHealth:
        if self.ready:
            return ProviderHealth(ready=True)
        return ProviderHealth(ready=False, error_code=ErrorCode.PROVIDER_UNAVAILABLE)

    def open_stream(self, session_id: UUID) -> FakeStream:
        if self.open_error is not None:
            raise self.open_error
        stream = FakeStream(session_id)
        self.streams.append(stream)
        return stream

    def close_stream(self, handle: FakeStream) -> None:
        handle.closed = True

    def process(self, handle: FakeStream, chunk: AudioChunk) -> RecognitionResult:
        assert not handle.closed, "processing on a closed stream"
        self.received.append(chunk.samples)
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


TEST_LIMITS = RecitationLimits(
    max_chunk_samples=16000,
    max_chunks_per_session=50,
    max_session_age_seconds=7200,
    inactivity_timeout_seconds=600,
    max_concurrent_sessions=3,
    ended_session_retention_seconds=600,
    max_retained_ended_sessions=10,
)


class Harness:
    def __init__(self, client: TestClient, service: RecitationService, provider, clock) -> None:
        self.client = client
        self.service = service
        self.provider: DoubleProvider = provider
        self.clock: FakeClock = clock

    def create(self, passage_id: str = FATIHA, **extra) -> dict:
        response = self.client.post(SESSIONS, json={"passage_id": passage_id, **extra})
        assert response.status_code == 201, response.text
        return response.json()

    def send(
        self,
        session_id: str,
        seq: int,
        body: bytes | None = None,
        *,
        stream_ms: int | None = None,
        content_type: str | None = AUDIO_CONTENT_TYPE,
        headers: dict[str, str] | None = None,
        capture_ts: float | None = 12.5,
    ):
        if body is None:
            body = be_samples([100] * FULL_CHUNK_SAMPLES)
        sent = {
            "X-Sequence-Number": str(seq),
            "X-Stream-Start-Ms": str(seq * 500 if stream_ms is None else stream_ms),
        }
        if capture_ts is not None:
            sent["X-Capture-Start-Ts"] = str(capture_ts)
        if content_type is not None:
            sent["Content-Type"] = content_type
        sent.update(headers or {})
        return self.client.post(f"{SESSIONS}/{session_id}/audio", content=body, headers=sent)

    def session(self, session_id: str):
        return self.service._sessions[UUID(session_id)]


def make_harness(limits: RecitationLimits = TEST_LIMITS, timeout_ms: int = 2000, **kw):
    provider = DoubleProvider()
    clock = FakeClock()
    service = RecitationService(
        provider=provider,
        limits=limits,
        timeout_ms=timeout_ms,
        content=get_quran_content_service(),
        clock=clock,
        **kw,
    )
    return provider, clock, service


@pytest.fixture
def harness_factory() -> Iterator[Callable[..., Harness]]:
    services: list[RecitationService] = []

    def build(**kw) -> Harness:
        provider, clock, service = make_harness(**kw)
        services.append(service)
        app.dependency_overrides[get_recitation_service] = lambda: service
        return Harness(TestClient(app), service, provider, clock)

    yield build
    app.dependency_overrides.pop(get_recitation_service, None)
    for service in services:
        service.shutdown()


@pytest.fixture
def h(harness_factory) -> Harness:
    return harness_factory()


def be_samples(values: list[int]) -> bytes:
    return struct.pack(f">{len(values)}h", *values)


def error(response, status: int, code: ErrorCode) -> ErrorBody:
    assert response.status_code == status, response.text
    body = ErrorBody.model_validate(response.json())
    assert body.error_code is code
    return body


def fatiha_words() -> list[str]:
    passage: AssembledPassage = get_quran_content_service().get_assembled_passage(FATIHA)
    return [w.display_text for w in passage.words]


# ---------------------------------------------------------------------------
# Configuration, registry and the real (provider-less) app
# ---------------------------------------------------------------------------


def test_default_config_has_no_provider_and_documented_limits() -> None:
    config = load_recitation_config(get_settings())
    assert config.recognition.provider_id is None and config.recognition.provider_kind is None
    assert config.recognition.timeout_ms == 2000
    limits = config.limits
    assert limits.max_chunk_samples == 16000 and limits.max_chunk_bytes == 32000
    assert limits.max_chunks_per_session == 7200
    assert limits.max_session_age_seconds == 7200
    assert limits.inactivity_timeout_seconds == 600
    assert limits.max_concurrent_sessions == 8


def test_scripted_provider_config_is_refused_in_production() -> None:
    settings = {
        "app": {"environment": "production"},
        "recitation": {
            "provider": {"id": "x", "kind": "SCRIPTED"},
            "provider_timeout_ms": 2000,
            "limits": TEST_LIMITS.model_dump(),
        },
    }
    with pytest.raises(ScriptedProviderForbiddenError):
        load_recitation_config(settings)


def test_registry_fails_closed(tmp_path, monkeypatch) -> None:
    # A7: the scripted provider (development/test only) is registered. The real CTC
    # provider (G10, D-055) is registered too; without its model it refuses to start.
    from backend.app.services import provider_registry

    monkeypatch.setattr(provider_registry, "C1_WEIGHTS_DIR", tmp_path)
    assert set(PROVIDER_FACTORIES) == {"scripted", "ctc-baseline"}
    with pytest.raises(ProviderConfigurationError, match="could not load its model"):
        PROVIDER_FACTORIES["ctc-baseline"](object())  # type: ignore[arg-type]
    assert build_provider(RecognitionSettings(timeout_ms=1)) is None
    configured = RecognitionSettings(
        provider_id="a6-test-double", provider_kind=ProviderKind.SCRIPTED, timeout_ms=1
    )
    double = {"a6-test-double": lambda _context: DoubleProvider()}
    context = object()  # the double's factory ignores it
    with pytest.raises(ProviderConfigurationError):
        build_provider(configured, context=context)  # not registered: no fallback
    with pytest.raises(ProviderConfigurationError):
        build_provider(configured, double)  # no context
    with pytest.raises(ProviderConfigurationError):
        build_provider(
            RecognitionSettings(
                provider_id="a6-test-double",
                provider_kind=ProviderKind.TEMPORARY_BASELINE,
                timeout_ms=1,
            ),
            double,
            context=context,
        )
    assert build_provider(configured, double, context=context) is not None


def test_real_app_without_provider_answers_503_and_opens_nothing() -> None:
    client = TestClient(app)
    response = client.post(SESSIONS, json={"passage_id": FATIHA})
    body = error(response, 503, ErrorCode.PROVIDER_UNAVAILABLE)
    assert body.details == {"reason": REASON_PROVIDER_NOT_CONFIGURED}
    assert get_recitation_service().live_session_count == 0


def test_real_app_still_validates_passages_without_provider() -> None:
    client = TestClient(app)
    error(client.post(SESSIONS, json={"passage_id": "2:1-2:5"}), 422, ErrorCode.OUT_OF_MVP_SCOPE)


# ---------------------------------------------------------------------------
# API-02 / API-04: create and read
# ---------------------------------------------------------------------------


def test_create_session(h: Harness) -> None:
    body = SessionResponse.model_validate(h.create())
    assert body.session_id.version == 4
    assert body.passage_id == FATIHA
    assert body.state is SessionState.CREATED
    assert body.latest_status is TrackingStatus.WAITING
    assert body.last_valid_position is None and body.last_valid_word_id is None
    assert body.last_sequence_number is None
    assert body.provider.kind is ProviderKind.SCRIPTED
    assert body.provider.disclosure_label == PROVIDER_DISCLOSURE_LABELS[ProviderKind.SCRIPTED]
    assert body.audio_format.byte_order == "big-endian"
    assert body.audio_format.content_type == AUDIO_CONTENT_TYPE
    assert len(h.provider.streams) == 1


def test_session_ids_are_unique(h: Harness) -> None:
    ids = {h.create()["session_id"] for _ in range(3)}
    assert len(ids) == 3


def test_juz30_session(h: Harness) -> None:
    assert h.create("78:1-114:6")["passage_id"] == "78:1-114:6"


@pytest.mark.parametrize(
    ("payload", "status", "code"),
    [
        ({"passage_id": "1:8-1:9"}, 404, ErrorCode.PASSAGE_NOT_FOUND),
        ({"passage_id": "2:1-2:5"}, 422, ErrorCode.OUT_OF_MVP_SCOPE),
        ({"passage_id": "1:7-1:1"}, 422, ErrorCode.INVALID_PASSAGE_RANGE),
        ({"passage_id": "abc"}, 422, ErrorCode.VALIDATION_ERROR),
        ({}, 422, ErrorCode.VALIDATION_ERROR),
        ({"passage_id": FATIHA, "extra": 1}, 422, ErrorCode.VALIDATION_ERROR),
        ({"passage_id": FATIHA, "resume_from_position": -1}, 422, ErrorCode.VALIDATION_ERROR),
        ({"passage_id": FATIHA, "resume_from_position": 29}, 422, ErrorCode.VALIDATION_ERROR),
    ],
)
def test_create_session_rejects_bad_requests(h: Harness, payload, status, code) -> None:
    error(h.client.post(SESSIONS, json=payload), status, code)
    assert h.provider.streams == []


def test_create_session_resume_from_position_is_highlight_only(h: Harness) -> None:
    body = h.create(resume_from_position=4)
    assert body["last_valid_position"] == 4 and body["last_valid_word_id"] == "1:2:1"
    assert body["latest_status"] == "WAITING"


def test_create_session_provider_not_ready_or_failing(h: Harness) -> None:
    h.provider.ready = False
    body = error(
        h.client.post(SESSIONS, json={"passage_id": FATIHA}), 503, ErrorCode.PROVIDER_UNAVAILABLE
    )
    assert body.details == {"reason": REASON_PROVIDER_NOT_READY}
    h.provider.ready = True
    h.provider.open_error = RuntimeError("secret detail")
    response = h.client.post(SESSIONS, json={"passage_id": FATIHA})
    error(response, 503, ErrorCode.PROVIDER_UNAVAILABLE)
    assert "secret" not in response.text
    assert h.service.live_session_count == 0


def test_concurrent_session_limit(harness_factory) -> None:
    h = harness_factory()
    first = h.create()["session_id"]
    h.create()
    h.create()
    response = h.client.post(SESSIONS, json={"passage_id": FATIHA})
    body = error(response, 503, ErrorCode.PROVIDER_UNAVAILABLE)  # D-035: no "busy" code in A1
    assert body.details == {"reason": REASON_SESSION_CAPACITY}
    assert body.message == SESSION_CAPACITY_MESSAGE
    assert "busy" in body.message and "try again" in body.message.lower()
    assert "provider" not in body.message.lower() and "recognition" not in body.message.lower()
    assert h.provider.streams[-1].session_id is not None and len(h.provider.streams) == 3
    h.client.post(f"{SESSIONS}/{first}/end")
    h.create()  # a freed slot is usable again


@pytest.mark.parametrize("session_id", ["3fa85f64-5717-4562-b3fc-2c963f66afa6", "nope", "1"])
def test_unknown_or_malformed_session_is_404_everywhere(h: Harness, session_id: str) -> None:
    error(h.client.get(f"{SESSIONS}/{session_id}"), 404, ErrorCode.SESSION_NOT_FOUND)
    for action in ("end", "pause", "resume"):
        error(h.client.post(f"{SESSIONS}/{session_id}/{action}"), 404, ErrorCode.SESSION_NOT_FOUND)
    error(h.send(session_id, 0), 404, ErrorCode.SESSION_NOT_FOUND)


def test_get_session(h: Harness) -> None:
    sid = h.create()["session_id"]
    body = SessionResponse.model_validate(h.client.get(f"{SESSIONS}/{sid}").json())
    assert str(body.session_id) == sid and body.state is SessionState.CREATED


# ---------------------------------------------------------------------------
# API-03: valid chunks and byte order
# ---------------------------------------------------------------------------


def test_full_chunk_is_processed(h: Harness) -> None:
    sid = h.create()["session_id"]
    response = h.send(sid, 0)
    assert response.status_code == 200, response.text
    update = TrackingUpdate.model_validate(response.json())
    assert update.sequence_number == 0 and update.status is TrackingStatus.WAITING
    assert update.position is None and update.error_code is None
    assert update.provider_kind is ProviderKind.SCRIPTED
    assert update.stream_start_ms == 0 and update.capture_start_ts == 12.5
    assert update.timings.server_total_ms >= update.timings.alignment_ms >= 0
    state = h.client.get(f"{SESSIONS}/{sid}").json()
    assert state["state"] == "ACTIVE" and state["last_sequence_number"] == 0
    assert len(h.provider.received[0]) == FULL_CHUNK_SAMPLES * 2


def test_partial_and_minimal_chunks_are_processed(h: Harness) -> None:
    sid = h.create()["session_id"]
    assert h.send(sid, 0, be_samples([1] * 3001)).status_code == 200
    assert h.send(sid, 1, be_samples([5]), stream_ms=188).status_code == 200


def test_capture_timestamp_is_optional(h: Harness) -> None:
    sid = h.create()["session_id"]
    response = h.send(sid, 0, capture_ts=None)
    assert response.status_code == 200 and response.json()["capture_start_ts"] is None


def test_big_endian_body_is_converted_to_little_endian_once(h: Harness) -> None:
    values = [0x0102, -2, 32767, -32768, 0, 256, -256, 1]
    sid = h.create()["session_id"]
    assert h.send(sid, 0, be_samples(values)).status_code == 200
    assert h.provider.received == [struct.pack(f"<{len(values)}h", *values)]


def test_wire_conversion_is_exact_and_rejects_odd_lengths() -> None:
    values = list(range(-32768, 32768, 97))
    assert l16_big_endian_to_pcm_s16le(be_samples(values)) == struct.pack(
        f"<{len(values)}h", *values
    )
    assert l16_big_endian_to_pcm_s16le(b"\x12\x34") == b"\x34\x12"
    with pytest.raises(ValueError):
        l16_big_endian_to_pcm_s16le(b"\x01\x02\x03")


def test_scripted_words_move_the_highlight_through_the_tracker(h: Harness) -> None:
    words = fatiha_words()
    h.provider.behaviour = lambda p, c: p.words(
        c, words[c.sequence_number * 2 : c.sequence_number * 2 + 2]
    )
    sid = h.create()["session_id"]
    positions = []
    for seq in range(6):
        update = h.send(sid, seq).json()
        assert update["status"] in {"POSITION_AVAILABLE", "UNCERTAIN", "WAITING"}
        if update["status"] == "POSITION_AVAILABLE":
            positions.append(update["position"])
            assert update["word_id"] == update["last_valid_word_id"]
    assert positions and positions == sorted(positions) and positions[-1] >= 8
    state = h.client.get(f"{SESSIONS}/{sid}").json()
    assert state["last_valid_position"] == positions[-1]


# ---------------------------------------------------------------------------
# API-03: steps 3-6 (not consumed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content_type",
    [
        None,
        "audio/L16;rate=44100;channels=1",
        "audio/L16;rate=16000;channels=2",
        "audio/wav",
        "application/octet-stream",
        "audio/L16",
    ],
)
def test_unsupported_content_type_is_415_and_not_consumed(h: Harness, content_type) -> None:
    sid = h.create()["session_id"]
    error(h.send(sid, 0, content_type=content_type), 415, ErrorCode.UNSUPPORTED_AUDIO_FORMAT)
    assert h.send(sid, 0).status_code == 200


@pytest.mark.parametrize(
    "content_type", ["audio/L16;rate=16000", "AUDIO/l16; RATE=16000; Channels=1"]
)
def test_equivalent_content_types_are_accepted(h: Harness, content_type: str) -> None:
    sid = h.create()["session_id"]
    assert h.send(sid, 0, content_type=content_type).status_code == 200


@pytest.mark.parametrize(
    ("headers", "code"),
    [
        ({"X-Sequence-Number": ""}, ErrorCode.INVALID_HEADER),
        ({"X-Sequence-Number": "-1"}, ErrorCode.INVALID_HEADER),
        ({"X-Sequence-Number": "1.5"}, ErrorCode.INVALID_HEADER),
        ({"X-Sequence-Number": "abc"}, ErrorCode.INVALID_HEADER),
        ({"X-Stream-Start-Ms": "-5"}, ErrorCode.INVALID_HEADER),
        ({"X-Capture-Start-Ts": "nan"}, ErrorCode.INVALID_HEADER),
        ({"X-Capture-Start-Ts": "inf"}, ErrorCode.INVALID_HEADER),
        ({"X-Capture-Start-Ts": "-3"}, ErrorCode.INVALID_HEADER),
        ({"X-Capture-Start-Ts": "soon"}, ErrorCode.INVALID_HEADER),
        ({"X-Capture-Start-Ts": "1" * 40}, ErrorCode.INVALID_HEADER),
    ],
)
def test_invalid_headers_are_400_and_not_consumed(h: Harness, headers, code) -> None:
    sid = h.create()["session_id"]
    error(h.send(sid, 0, headers=headers), 400, code)
    assert h.send(sid, 0).status_code == 200


@pytest.mark.parametrize("missing", ["X-Sequence-Number", "X-Stream-Start-Ms"])
def test_missing_required_header_is_400(h: Harness, missing: str) -> None:
    sid = h.create()["session_id"]
    headers = {
        "X-Sequence-Number": "0",
        "X-Stream-Start-Ms": "0",
        "Content-Type": AUDIO_CONTENT_TYPE,
    }
    del headers[missing]
    response = h.client.post(f"{SESSIONS}/{sid}/audio", content=be_samples([1]), headers=headers)
    error(response, 400, ErrorCode.MISSING_HEADER)
    assert h.send(sid, 0).status_code == 200


def test_oversized_chunk_is_413_and_not_consumed(h: Harness) -> None:
    sid = h.create()["session_id"]
    body = error(h.send(sid, 0, be_samples([1] * 16001)), 413, ErrorCode.PAYLOAD_TOO_LARGE)
    assert body.details == {"max_bytes": 32000} and body.recitation is None
    assert h.provider.received == []
    assert h.send(sid, 0, be_samples([1] * 16000)).status_code == 200


def test_oversized_streamed_body_without_length_is_413(h: Harness) -> None:
    sid = h.create()["session_id"]

    def parts() -> Iterator[bytes]:
        for _ in range(5):
            yield b"\x00" * 8000

    response = h.client.post(
        f"{SESSIONS}/{sid}/audio",
        content=parts(),
        headers={
            "X-Sequence-Number": "0",
            "X-Stream-Start-Ms": "0",
            "Content-Type": AUDIO_CONTENT_TYPE,
        },
    )
    error(response, 413, ErrorCode.PAYLOAD_TOO_LARGE)
    assert h.provider.received == []


def test_duplicate_chunk_is_409_and_reports_the_expected_number(h: Harness) -> None:
    sid = h.create()["session_id"]
    assert h.send(sid, 0).status_code == 200
    body = error(h.send(sid, 0), 409, ErrorCode.DUPLICATE_SEQUENCE)
    assert body.details == {"expected_sequence_number": 1} and body.recitation is None
    assert len(h.provider.received) == 1  # the duplicate is not processed again


def test_gap_and_out_of_order_chunks_are_409_and_not_consumed(h: Harness) -> None:
    sid = h.create()["session_id"]
    body = error(h.send(sid, 1), 409, ErrorCode.SEQUENCE_GAP)
    assert body.details == {"expected_sequence_number": 0}
    assert h.send(sid, 0).status_code == 200
    error(h.send(sid, 3), 409, ErrorCode.SEQUENCE_GAP)
    assert h.send(sid, 1).status_code == 200
    assert h.send(sid, 2).status_code == 200


def test_stream_time_must_not_overlap_the_previous_chunk(h: Harness) -> None:
    sid = h.create()["session_id"]
    assert h.send(sid, 0, stream_ms=0).status_code == 200  # 8000 samples = 500 ms
    body = error(h.send(sid, 1, stream_ms=499), 400, ErrorCode.INVALID_HEADER)
    assert body.details == {"min_stream_start_ms": 500}
    assert h.send(sid, 1, stream_ms=500).status_code == 200


def test_check_order_session_before_headers_before_format_before_size(h: Harness) -> None:
    sid = h.create()["session_id"]
    big = be_samples([1] * 20000)
    error(
        h.send("nope", 0, big, content_type=None, headers={"X-Sequence-Number": "x"}),
        404,
        ErrorCode.SESSION_NOT_FOUND,
    )
    error(
        h.send(sid, 0, big, content_type=None, headers={"X-Sequence-Number": "x"}),
        400,
        ErrorCode.INVALID_HEADER,
    )
    error(h.send(sid, 0, big, content_type=None), 415, ErrorCode.UNSUPPORTED_AUDIO_FORMAT)
    error(h.send(sid, 5, big), 413, ErrorCode.PAYLOAD_TOO_LARGE)
    error(h.send(sid, 5), 409, ErrorCode.SEQUENCE_GAP)


# ---------------------------------------------------------------------------
# API-03: steps 7-10 (consumed, with `recitation`)
# ---------------------------------------------------------------------------


def test_empty_body_is_422_and_consumed(h: Harness) -> None:
    sid = h.create()["session_id"]
    body = error(h.send(sid, 0, b""), 422, ErrorCode.EMPTY_AUDIO)
    assert body.recitation is not None and body.recitation.sequence_number == 0
    assert body.recitation.status is TrackingStatus.INVALID_AUDIO
    assert h.provider.received == []
    assert h.send(sid, 1).status_code == 200


def test_odd_length_body_is_400_and_consumed(h: Harness) -> None:
    sid = h.create()["session_id"]
    body = error(h.send(sid, 0, b"\x01\x02\x03"), 400, ErrorCode.MALFORMED_AUDIO)
    assert body.recitation is not None and body.recitation.status is TrackingStatus.INVALID_AUDIO
    assert h.provider.received == []
    error(h.send(sid, 0), 409, ErrorCode.DUPLICATE_SEQUENCE)
    assert h.send(sid, 1).status_code == 200


@pytest.mark.parametrize(
    ("behaviour", "status", "code", "app_status"),
    [
        (
            lambda p, c: p.make(
                c, RecognitionStatus.INVALID_AUDIO, error_code=ErrorCode.UNUSABLE_AUDIO
            ),
            422,
            ErrorCode.UNUSABLE_AUDIO,
            TrackingStatus.INVALID_AUDIO,
        ),
        (
            lambda p, c: p.make(
                c, RecognitionStatus.ERROR, error_code=ErrorCode.RECOGNITION_FAILED
            ),
            500,
            ErrorCode.RECOGNITION_FAILED,
            TrackingStatus.PROCESSING_ERROR,
        ),
        (
            lambda p, c: p.make(
                c, RecognitionStatus.ERROR, error_code=ErrorCode.PROVIDER_UNAVAILABLE
            ),
            503,
            ErrorCode.PROVIDER_UNAVAILABLE,
            TrackingStatus.PROCESSING_ERROR,
        ),
    ],
)
def test_provider_failure_results_map_to_http_errors(
    h: Harness, behaviour, status, code, app_status
) -> None:
    h.provider.behaviour = behaviour
    sid = h.create()["session_id"]
    body = error(h.send(sid, 0), status, code)
    assert body.recitation is not None and body.recitation.status is app_status
    assert body.recitation.sequence_number == 0


def _raise(exc: Exception) -> Behaviour:
    def behaviour(p, c):
        raise exc

    return behaviour


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (ProviderUnavailableError("gone"), 503, ErrorCode.PROVIDER_UNAVAILABLE),
        (RuntimeError("model blew up with secret text"), 500, ErrorCode.RECOGNITION_FAILED),
    ],
)
def test_provider_exceptions_map_to_http_errors(h: Harness, exc, status, code) -> None:
    h.provider.behaviour = _raise(exc)
    sid = h.create()["session_id"]
    response = h.send(sid, 0)
    body = error(response, status, code)
    assert body.recitation is not None
    assert "secret" not in response.text and "gone" not in response.text
    h.provider.behaviour = lambda p, c: p.no_speech(c)
    assert h.send(sid, 1).status_code == 200


def test_provider_result_for_the_wrong_chunk_is_rejected(h: Harness) -> None:
    def wrong(p, c):
        return p.make(
            AudioChunk(c.session_id, c.sequence_number + 1, 0, b"\0\0"), RecognitionStatus.NO_SPEECH
        )

    h.provider.behaviour = wrong
    sid = h.create()["session_id"]
    error(h.send(sid, 0), 500, ErrorCode.RECOGNITION_FAILED)


def test_provider_timeout_is_503_and_a_fresh_stream_is_used(harness_factory) -> None:
    h = harness_factory(timeout_ms=100)
    release = threading.Event()

    def slow(p, c):
        release.wait(5)
        return p.no_speech(c)

    h.provider.behaviour = slow
    sid = h.create()["session_id"]
    started = time.perf_counter()
    body = error(h.send(sid, 0), 503, ErrorCode.PROVIDER_TIMEOUT)
    assert time.perf_counter() - started < 3
    assert body.recitation is not None and body.recitation.status is TrackingStatus.PROCESSING_ERROR
    first = h.provider.streams[0]
    h.provider.behaviour = lambda p, c: p.no_speech(c)
    release.set()
    assert h.send(sid, 1).status_code == 200
    assert len(h.provider.streams) == 2 and not h.provider.streams[1].closed
    deadline = time.time() + 3
    while not first.closed and time.time() < deadline:
        time.sleep(0.01)
    assert first.closed  # the abandoned stream is closed once its call finishes


class _FailingAligner:
    """TEST DOUBLE aligner whose sessions always raise."""

    def __init__(self) -> None:
        from ml.tracking.text_aligner import TextTokenAligner

        self._real = TextTokenAligner()

    component = property(lambda self: self._real.component)

    def accepts(self, capabilities) -> bool:
        return True

    def start(self, passage):
        class Session:
            def update(self, result, anchor):
                raise RuntimeError("aligner failure")

            def close(self) -> None:
                pass

        return Session()


class _FailingTracker:
    """TEST DOUBLE tracker wrapper whose update raises after the real start."""

    def __init__(self) -> None:
        from ml.tracking.word_tracker import PassageWordTracker

        self._real = PassageWordTracker()

    component = property(lambda self: self._real.component)

    def start(self, passage, *, resume_from_position=None):
        session = self._real.start(passage, resume_from_position=resume_from_position)

        def boom(hypotheses):
            raise RuntimeError("tracker failure")

        session.update = boom  # type: ignore[method-assign]
        return session


def test_aligner_failure_is_500_alignment_failed(harness_factory) -> None:
    h = harness_factory(aligner=_FailingAligner())
    sid = h.create()["session_id"]
    body = error(h.send(sid, 0), 500, ErrorCode.ALIGNMENT_FAILED)
    assert body.recitation is not None


def test_tracker_failure_is_500_tracking_failed(harness_factory) -> None:
    h = harness_factory(tracker=_FailingTracker())
    sid = h.create()["session_id"]
    body = error(h.send(sid, 0), 500, ErrorCode.TRACKING_FAILED)
    assert body.recitation is not None and body.recitation.last_valid_position is None


def test_unforeseen_failure_is_500_and_closes_the_session(h: Harness, monkeypatch) -> None:
    sid = h.create()["session_id"]

    def broken(*args, **kwargs):
        raise KeyError("unexpected")

    monkeypatch.setattr(h.service, "_run_pipeline", broken)
    body = error(h.send(sid, 0), 500, ErrorCode.INTERNAL_ERROR)  # D-034
    assert body.recitation is None  # A1 schema: INTERNAL_ERROR never carries `recitation`
    assert "session was closed" in body.message
    assert h.client.get(f"{SESSIONS}/{sid}").json()["state"] == "EXPIRED"
    assert h.provider.streams[0].closed
    session = h.session(sid)
    assert session.tracker is None and session.aligner is None and session.stream is None
    error(h.send(sid, 1), 409, ErrorCode.SESSION_NOT_ACTIVE)
    error(h.client.post(f"{SESSIONS}/{sid}/pause"), 409, ErrorCode.SESSION_NOT_ACTIVE)
    assert h.service.live_session_count == 0  # the capacity slot is released


def test_failures_keep_the_last_valid_highlight(h: Harness) -> None:
    words = fatiha_words()
    h.provider.behaviour = lambda p, c: p.words(
        c, words[c.sequence_number * 2 : c.sequence_number * 2 + 2]
    )
    sid = h.create()["session_id"]
    last = None
    seq = 0
    while last is None and seq < 6:
        update = h.send(sid, seq).json()
        last = update["last_valid_position"]
        seq += 1
    assert last is not None
    h.provider.behaviour = lambda p, c: p.make(
        c, RecognitionStatus.ERROR, error_code=ErrorCode.RECOGNITION_FAILED
    )
    body = error(h.send(sid, seq), 500, ErrorCode.RECOGNITION_FAILED)
    assert body.recitation is not None and body.recitation.last_valid_position == last
    session = h.client.get(f"{SESSIONS}/{sid}").json()
    assert session["last_valid_position"] == last
    assert session["latest_status"] == "PROCESSING_ERROR"


# ---------------------------------------------------------------------------
# API-11 / API-12 / API-05: pause, resume, end
# ---------------------------------------------------------------------------


def test_pause_and_resume(h: Harness) -> None:
    sid = h.create()["session_id"]
    assert h.send(sid, 0).status_code == 200
    paused = h.client.post(f"{SESSIONS}/{sid}/pause")
    assert paused.status_code == 200 and paused.json()["latest_status"] == "PAUSED"
    assert h.client.post(f"{SESSIONS}/{sid}/pause").json()["latest_status"] == "PAUSED"
    error(h.send(sid, 1), 409, ErrorCode.SESSION_PAUSED)
    assert len(h.provider.received) == 1
    resumed = h.client.post(f"{SESSIONS}/{sid}/resume")
    assert resumed.status_code == 200 and resumed.json()["latest_status"] == "WAITING"
    assert h.session(sid).tracker.anchor().pause_boundary  # D-027: no same-breath across a pause
    assert h.send(sid, 1).status_code == 200  # numbering continues after the pause
    assert h.client.post(f"{SESSIONS}/{sid}/resume").json()["latest_status"] == "WAITING"


def test_pause_before_any_audio(h: Harness) -> None:
    sid = h.create()["session_id"]
    body = h.client.post(f"{SESSIONS}/{sid}/pause").json()
    assert body["state"] == "CREATED" and body["latest_status"] == "PAUSED"


def test_end_session_releases_everything(h: Harness) -> None:
    sid = h.create()["session_id"]
    assert h.send(sid, 0).status_code == 200
    response = h.client.post(f"{SESSIONS}/{sid}/end")
    assert response.status_code == 200
    body = EndSessionResponse.model_validate(response.json())
    assert body.state is SessionState.ENDED and body.audio_state_discarded is True
    assert h.provider.streams[0].closed
    session = h.session(sid)
    assert session.tracker is None and session.aligner is None and session.stream is None
    error(h.send(sid, 1), 409, ErrorCode.SESSION_NOT_ACTIVE)
    error(h.client.post(f"{SESSIONS}/{sid}/pause"), 409, ErrorCode.SESSION_NOT_ACTIVE)
    error(h.client.post(f"{SESSIONS}/{sid}/resume"), 409, ErrorCode.SESSION_NOT_ACTIVE)
    assert h.client.get(f"{SESSIONS}/{sid}").json()["state"] == "ENDED"
    assert h.client.post(f"{SESSIONS}/{sid}/end").status_code == 200  # idempotent


def test_end_while_paused(h: Harness) -> None:
    sid = h.create()["session_id"]
    h.client.post(f"{SESSIONS}/{sid}/pause")
    assert h.client.post(f"{SESSIONS}/{sid}/end").json()["state"] == "ENDED"


# ---------------------------------------------------------------------------
# Expiry and limits
# ---------------------------------------------------------------------------


def test_inactive_session_expires_and_is_released(h: Harness) -> None:
    sid = h.create()["session_id"]
    h.clock.advance(599)
    assert h.send(sid, 0).status_code == 200  # activity resets the timer
    h.clock.advance(600)
    assert h.client.get(f"{SESSIONS}/{sid}").json()["state"] == "EXPIRED"
    assert h.provider.streams[0].closed and h.session(sid).tracker is None
    error(h.send(sid, 1), 409, ErrorCode.SESSION_NOT_ACTIVE)
    h.clock.advance(600)
    error(h.client.get(f"{SESSIONS}/{sid}"), 404, ErrorCode.SESSION_NOT_FOUND)


def test_long_pause_expires(h: Harness) -> None:
    sid = h.create()["session_id"]
    h.client.post(f"{SESSIONS}/{sid}/pause")
    h.clock.advance(601)
    error(h.client.post(f"{SESSIONS}/{sid}/resume"), 409, ErrorCode.SESSION_NOT_ACTIVE)


def test_session_age_limit(h: Harness) -> None:
    sid = h.create()["session_id"]
    for seq in range(14):
        h.clock.advance(500)
        assert h.send(sid, seq).status_code == 200
    h.clock.advance(500)  # 7,500 s after creation
    error(h.send(sid, 14), 409, ErrorCode.SESSION_NOT_ACTIVE)


def test_chunk_limit_per_session(harness_factory) -> None:
    h = harness_factory(limits=TEST_LIMITS.model_copy(update={"max_chunks_per_session": 3}))
    sid = h.create()["session_id"]
    for seq in range(3):
        assert h.send(sid, seq).status_code == 200
    assert h.client.get(f"{SESSIONS}/{sid}").json()["state"] == "EXPIRED"
    error(h.send(sid, 3), 409, ErrorCode.SESSION_NOT_ACTIVE)


def test_expired_sessions_free_capacity(h: Harness) -> None:
    for _ in range(3):
        h.create()
    h.clock.advance(601)
    h.create()
    assert h.service.live_session_count == 1


def test_retained_ended_sessions_are_bounded(harness_factory) -> None:
    h = harness_factory(
        limits=TEST_LIMITS.model_copy(
            update={"max_retained_ended_sessions": 2, "max_concurrent_sessions": 10}
        )
    )
    ids = [h.create()["session_id"] for _ in range(4)]
    for sid in ids:
        h.clock.advance(1)
        h.client.post(f"{SESSIONS}/{sid}/end")
    h.service.sweep()
    assert len(h.service._sessions) == 2
    error(h.client.get(f"{SESSIONS}/{ids[0]}"), 404, ErrorCode.SESSION_NOT_FOUND)


def test_shutdown_closes_every_stream(h: Harness) -> None:
    h.create()
    h.create()
    h.service.shutdown()
    assert all(stream.closed for stream in h.provider.streams)
    assert h.service.live_session_count == 0


# ---------------------------------------------------------------------------
# Privacy (D-005): no audio in logs, responses, disk, network or session state
# ---------------------------------------------------------------------------

MARKER_VALUES = [0x5A3C, 0x7E11, -0x2B2B, 0x1234] * 50
MARKER = be_samples(MARKER_VALUES)


def _marker_forms() -> list[str]:
    le = struct.pack(f"<{len(MARKER_VALUES)}h", *MARKER_VALUES)
    return [
        MARKER[:16].hex(),
        le[:16].hex(),
        repr(MARKER[:8])[2:-1],
        repr(le[:8])[2:-1],
        ", ".join(str(v) for v in MARKER_VALUES[:4]),
        str(MARKER_VALUES[0]),
    ]


def _run_full_flow(h: Harness) -> list[str]:
    texts = []
    sid = h.create()["session_id"]
    calls = [
        lambda: h.send(sid, 0, MARKER),
        lambda: h.send(sid, 0, MARKER),  # duplicate
        lambda: h.send(sid, 1, MARKER + b"\x01"),  # malformed
        lambda: h.send(sid, 2, MARKER, content_type="audio/wav"),
        lambda: h.client.post(f"{SESSIONS}/{sid}/pause"),
        lambda: h.send(sid, 2, MARKER),
        lambda: h.client.post(f"{SESSIONS}/{sid}/resume"),
        lambda: h.send(sid, 2, MARKER, stream_ms=5000),
        lambda: h.client.get(f"{SESSIONS}/{sid}"),
    ]
    for call in calls:
        texts.append(call().text)
    h.provider.behaviour = _raise(RuntimeError(MARKER[:16].hex()))
    texts.append(h.send(sid, 3, MARKER, stream_ms=9000).text)
    texts.append(h.client.post(f"{SESSIONS}/{sid}/end").text)
    return texts


def test_audio_never_reaches_logs_or_responses(h: Harness, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    texts = _run_full_flow(h)
    logged = "\n".join(f"{r.getMessage()} {r.exc_text or ''} {r.args!r}" for r in caplog.records)
    for form in _marker_forms():
        assert form not in logged
        for text in texts:
            assert form not in text


def test_no_disk_or_network_access_while_handling_audio(h: Harness, monkeypatch) -> None:
    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(flag in str(mode) for flag in "wax+"):
            raise AssertionError(f"write attempted: {file}")
        return real_open(file, mode, *args, **kwargs)

    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    get_quran_content_service().get_assembled_passage(FATIHA)  # warm the corpus first
    # Start the test client's event loop first: on Windows asyncio opens a local
    # self-pipe socket at loop start-up, which is test machinery, not the app.
    with h.client:
        monkeypatch.setattr(builtins, "open", guarded_open)
        monkeypatch.setattr(io, "open", guarded_open)
        monkeypatch.setattr(socket.socket, "connect", no_network)
        monkeypatch.setattr(socket, "create_connection", no_network)
        _run_full_flow(h)


def test_sessions_hold_no_audio(h: Harness) -> None:
    sid = h.create()["session_id"]
    assert h.send(sid, 0, MARKER).status_code == 200
    session = h.session(sid)
    for name, value in vars(session).items():
        assert not isinstance(value, bytes | bytearray | memoryview), name


def test_errors_never_carry_provider_text(h: Harness) -> None:
    h.provider.behaviour = lambda p, c: p.make(
        c,
        RecognitionStatus.ERROR,
        error_code=ErrorCode.RECOGNITION_FAILED,
        message="provider says: private detail",
    )
    sid = h.create()["session_id"]
    response = h.send(sid, 0)
    assert response.status_code == 500 and "private detail" not in response.text
