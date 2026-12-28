"""Tests for the A1 API contract, provider configuration policy and vocabulary parity."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from backend.app.api.v1 import schemas
from backend.app.api.v1.contract import (
    ENDPOINTS,
    ERROR_CODE_HTTP_STATUS,
    build_contract_app,
    check_audio_content_type,
    openapi_draft,
)
from backend.app.core.recognition_config import (
    RecognitionSettings,
    ScriptedProviderForbiddenError,
    UnknownEnvironmentError,
    validate_recognition_settings,
)
from backend.app.main import app as real_app
from ml.tracking.contracts import AUDIO_CONTENT_TYPE, InvalidAudioError, TrackingDecision
from ml.tracking.vocabulary import (
    INVALID_AUDIO_CODES,
    PROCESSED_CHUNK_STATUSES,
    PROCESSING_ERROR_CODES,
    ErrorCode,
    ProviderKind,
    SessionState,
    TrackingEvent,
    TrackingStatus,
    UncertaintyReason,
)

ROOT = Path(__file__).resolve().parents[2]
TS_CONTRACT = ROOT / "frontend" / "src" / "api" / "contracts.ts"
OPENAPI_DRAFT = ROOT / "docs" / "api" / "openapi-v1-draft.json"

# ---------------------------------------------------------------------------
# Provider configuration policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("environment", ["production", "staging", " Production ", "STAGING"])
def test_scripted_provider_cannot_be_configured_for_production(environment: str) -> None:
    settings = RecognitionSettings(
        provider_id="scripted", provider_kind=ProviderKind.SCRIPTED, timeout_ms=1000
    )
    with pytest.raises(ScriptedProviderForbiddenError):
        validate_recognition_settings(settings, environment)


@pytest.mark.parametrize("environment", ["development", "test"])
def test_scripted_provider_allowed_for_development_and_tests(environment: str) -> None:
    settings = RecognitionSettings(
        provider_id="scripted", provider_kind=ProviderKind.SCRIPTED, timeout_ms=1000
    )
    assert validate_recognition_settings(settings, environment) is settings


def test_unknown_environment_fails_closed() -> None:
    settings = RecognitionSettings(timeout_ms=1000)
    with pytest.raises(UnknownEnvironmentError):
        validate_recognition_settings(settings, "prod")


def test_recognition_settings_shape() -> None:
    with pytest.raises(ValidationError):
        RecognitionSettings(provider_id="x", timeout_ms=1000)
    with pytest.raises(ValidationError):
        RecognitionSettings(provider_id="x", provider_kind=ProviderKind.SCRIPTED)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        RecognitionSettings(timeout_ms=1000, model_path="x")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Endpoint contract and OpenAPI draft
# ---------------------------------------------------------------------------


def test_openapi_draft_covers_every_contract_endpoint() -> None:
    paths = openapi_draft()["paths"]
    assert isinstance(paths, dict)
    for endpoint in ENDPOINTS:
        operation = paths[endpoint.path][endpoint.method.lower()]
        documented = {int(code) for code in operation["responses"] if code.isdigit()}
        assert endpoint.success_status in documented, endpoint.api_id
        assert set(endpoint.errors) <= documented, endpoint.api_id


def test_audio_endpoint_declares_format_by_content_type_only() -> None:
    operation = openapi_draft()["paths"]["/api/v1/recitation/sessions/{session_id}/audio"]["post"]
    assert list(operation["requestBody"]["content"]) == [AUDIO_CONTENT_TYPE]
    headers = {p["name"]: p["required"] for p in operation["parameters"] if p["in"] == "header"}
    assert headers == {
        "X-Sequence-Number": True,
        "X-Stream-Start-Ms": True,
        "X-Capture-Start-Ts": False,
    }


@pytest.mark.parametrize(
    "value",
    [
        "audio/L16;rate=16000;channels=1",
        "audio/l16; rate=16000",
        'AUDIO/L16; Rate="16000"; Channels=1',
    ],
)
def test_accepted_audio_content_types(value: str) -> None:
    check_audio_content_type(value)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "application/octet-stream",
        "audio/L16",
        "audio/L16;rate=44100;channels=1",
        "audio/L16;rate=16000;channels=2",
        "audio/L24;rate=16000;channels=1",
        "audio/L16;rate=16000;channels=1;foo=bar",
        "audio/L16;rate",
    ],
)
def test_rejected_audio_content_types_are_415(value: str | None) -> None:
    with pytest.raises(InvalidAudioError) as info:
        check_audio_content_type(value)
    assert info.value.error_code is ErrorCode.UNSUPPORTED_AUDIO_FORMAT
    assert ERROR_CODE_HTTP_STATUS[info.value.error_code] == 415


def test_every_error_code_has_exactly_one_http_status() -> None:
    assert set(ERROR_CODE_HTTP_STATUS) == set(ErrorCode)


def test_http_policy_for_audio_outcomes() -> None:
    for code in INVALID_AUDIO_CODES:
        assert ERROR_CODE_HTTP_STATUS[code] in {400, 415, 422}, code
    assert ERROR_CODE_HTTP_STATUS[ErrorCode.UNSUPPORTED_AUDIO_FORMAT] == 415
    assert ERROR_CODE_HTTP_STATUS[ErrorCode.PROVIDER_UNAVAILABLE] == 503
    for code in PROCESSING_ERROR_CODES:
        assert ERROR_CODE_HTTP_STATUS[code] in {500, 503}, code
    audio = next(e for e in ENDPOINTS if e.api_id == "API-03")
    assert audio.success_status == 200
    assert set(audio.error_codes) >= INVALID_AUDIO_CODES | PROCESSING_ERROR_CODES


def test_committed_openapi_draft_matches_the_contract() -> None:
    assert json.loads(OPENAPI_DRAFT.read_text(encoding="utf-8")) == openapi_draft()


def test_contract_stubs_are_not_implementations() -> None:
    client = TestClient(build_contract_app())
    assert client.get("/api/v1/surahs").status_code == 501
    assert client.get("/api/v1/passages/1:1-1:7").status_code == 501


IMPLEMENTED_API_PATHS = {
    "/api/v1/surahs",
    "/api/v1/passages/{passage_id}",
    # A6: API-02/03/04/05/11/12.
    "/api/v1/recitation/sessions",
    "/api/v1/recitation/sessions/{session_id}",
    "/api/v1/recitation/sessions/{session_id}/audio",
    "/api/v1/recitation/sessions/{session_id}/end",
    "/api/v1/recitation/sessions/{session_id}/pause",
    "/api/v1/recitation/sessions/{session_id}/resume",
    # Tajweed prototype (additive): API-19.
    "/api/v1/recitation/sessions/{session_id}/tajweed",
    # A11 (D-039): API-06/07/09/13-18.
    "/api/v1/recitation/sessions/{session_id}/progress",
    "/api/v1/reading-progress",
    "/api/v1/preferences",
    "/api/v1/anonymous-clients",
    "/api/v1/anonymous-clients/me",
    # Recitation Library (D-057): read-only reference recordings.
    "/api/v1/library/surahs",
    "/api/v1/library/surahs/{surah}",
    "/api/v1/library/surahs/{surah}/recordings/{moshaf_id}/audio",
}
"""Endpoints implemented so far (A2, A6, A11). Extend this set as later milestones land."""


def test_only_implemented_endpoints_are_mounted_in_the_real_app() -> None:
    from backend.app.api.v1 import contract

    real_routes = [route for route in real_app.routes if hasattr(route, "endpoint")]
    real_paths = {route.path for route in real_routes}
    assert {p for p in real_paths if p.startswith("/api/")} == IMPLEMENTED_API_PATHS
    assert "/health" in real_paths
    stub_endpoints = {route.endpoint for route in contract.router.routes}
    assert not stub_endpoints & {route.endpoint for route in real_routes}


# ---------------------------------------------------------------------------
# Vocabulary parity with the frontend
# ---------------------------------------------------------------------------


def _ts_const_array(name: str) -> list[str]:
    source = TS_CONTRACT.read_text(encoding="utf-8")
    match = re.search(rf"export const {name} = \[(.*?)\] as const;", source, re.S)
    assert match, f"{name} not found in contracts.ts"
    return re.findall(r'"([A-Z_]+)"', match.group(1))


@pytest.mark.parametrize(
    ("ts_name", "enum_type"),
    [
        ("TRACKING_STATUSES", TrackingStatus),
        ("SESSION_STATES", SessionState),
        ("PROVIDER_KINDS", ProviderKind),
        ("TRACKING_EVENTS", TrackingEvent),
        ("UNCERTAINTY_REASONS", UncertaintyReason),
        ("ERROR_CODES", ErrorCode),
        ("PROCESSED_CHUNK_STATUSES", list(PROCESSED_CHUNK_STATUSES)),
    ],
)
def test_frontend_vocabulary_matches_backend(ts_name: str, enum_type: object) -> None:
    expected = [member.value for member in enum_type]  # type: ignore[attr-defined]
    actual = _ts_const_array(ts_name)
    if isinstance(enum_type, list):
        assert sorted(actual) == sorted(expected)
    else:
        assert actual == expected


def test_frontend_contract_has_no_imports_or_model_terms() -> None:
    source = TS_CONTRACT.read_text(encoding="utf-8")
    assert not re.search(r"^\s*import\s", source, re.M)
    for term in ("log_probs", "frame_posteriors", "unit_inventory", "whisper", "wav2vec"):
        assert term not in source.lower()


# ---------------------------------------------------------------------------
# Schema rules: privacy, integrity, D-006
# ---------------------------------------------------------------------------

_ALL_MODELS: list[type[BaseModel]] = [
    obj
    for obj in vars(schemas).values()
    if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel
]


def _property_names(schema: object) -> set[str]:
    names: set[str] = set()
    if isinstance(schema, dict):
        if isinstance(schema.get("properties"), dict):
            names |= set(schema["properties"])
        for value in schema.values():
            names |= _property_names(value)
    elif isinstance(schema, list):
        for value in schema:
            names |= _property_names(value)
    return names


def test_no_schema_carries_audio_content_or_normalised_text() -> None:
    for model in _ALL_MODELS:
        schema = model.model_json_schema()
        assert '"binary"' not in json.dumps(schema), model.__name__
        names = _property_names(schema)
        assert not names & {"samples", "audio", "audio_bytes", "pcm", "text_norm"}, model.__name__


def _update(**overrides: object) -> schemas.TrackingUpdate:
    values: dict[str, object] = {
        "session_id": uuid4(),
        "sequence_number": 0,
        "status": TrackingStatus.UNCERTAIN,
        "position": None,
        "word_id": None,
        "last_valid_position": 4,
        "last_valid_word_id": "1:2:1",
        "score": None,
        "score_calibrated": False,
        "uncertainty_reason": UncertaintyReason.LOW_MARGIN,
        "error_code": None,
        "events": [],
        "provider_id": "scripted",
        "provider_kind": ProviderKind.SCRIPTED,
        "stream_start_ms": 0,
        "capture_start_ts": None,
        "timings": {"inference_ms": 1, "alignment_ms": 1, "server_total_ms": 2},
    }
    values.update(overrides)
    return schemas.TrackingUpdate.model_validate(values)


def test_tracking_update_moves_position_only_when_available() -> None:
    assert _update().last_valid_position == 4
    with pytest.raises(ValidationError):
        _update(position=5, word_id="1:2:2")
    available = _update(
        status=TrackingStatus.POSITION_AVAILABLE,
        position=5,
        word_id="1:2:2",
        last_valid_position=5,
        last_valid_word_id="1:2:2",
        uncertainty_reason=None,
    )
    assert available.position == 5


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (TrackingStatus.INVALID_AUDIO, ErrorCode.EMPTY_AUDIO),
        (TrackingStatus.PROCESSING_ERROR, ErrorCode.PROVIDER_UNAVAILABLE),
        (TrackingStatus.PROCESSING_ERROR, ErrorCode.RECOGNITION_FAILED),
        (TrackingStatus.PAUSED, None),
    ],
)
def test_http_200_never_reports_failure_or_pause(
    status: TrackingStatus, code: ErrorCode | None
) -> None:
    with pytest.raises(ValidationError):
        _update(status=status, error_code=code, uncertainty_reason=None)


def test_processed_chunk_carries_no_error_code() -> None:
    with pytest.raises(ValidationError):
        _update(error_code=ErrorCode.RECOGNITION_FAILED)


def test_error_body_recitation_context_matches_code() -> None:
    context = {
        "sequence_number": 4,
        "status": TrackingStatus.PROCESSING_ERROR,
        "last_valid_position": 2,
        "last_valid_word_id": "1:1:3",
    }
    body = schemas.ErrorBody(
        error_code=ErrorCode.PROVIDER_UNAVAILABLE, message="retry", recitation=context
    )
    assert body.recitation is not None and body.recitation.last_valid_position == 2
    with pytest.raises(ValidationError):
        schemas.ErrorBody(error_code=ErrorCode.EMPTY_AUDIO, message="x", recitation=context)
    with pytest.raises(ValidationError):
        schemas.ErrorBody(error_code=ErrorCode.SEQUENCE_GAP, message="x", recitation=context)
    with pytest.raises(ValidationError):
        schemas.ErrorBody(
            error_code=ErrorCode.EMPTY_AUDIO,
            message="x",
            recitation={**context, "status": TrackingStatus.UNCERTAIN},
        )


def test_tracking_update_carries_every_tracker_decision_field() -> None:
    decision_fields = {f.name for f in dataclasses.fields(TrackingDecision)}
    assert decision_fields <= set(schemas.TrackingUpdate.model_fields)


def test_provider_disclosure_label_is_fixed_per_kind() -> None:
    schemas.ProviderDescriptor(
        provider_id="s",
        kind=ProviderKind.SCRIPTED,
        version="1",
        disclosure_label=schemas.PROVIDER_DISCLOSURE_LABELS[ProviderKind.SCRIPTED],
    )
    with pytest.raises(ValidationError):
        schemas.ProviderDescriptor(
            provider_id="t",
            kind=ProviderKind.TEMPORARY_BASELINE,
            version="1",
            disclosure_label=None,
        )


def test_passage_id_pattern() -> None:
    schemas.CreateSessionRequest(passage_id="78:1-114:6")
    for bad in ("1:1", "0:1-1:7", "1:1-1:7;drop", "a:b-c:d"):
        with pytest.raises(ValidationError):
            schemas.CreateSessionRequest(passage_id=bad)
