"""API v1 endpoint contract and OpenAPI draft builder (Implementation Phase 1, A1).

CONTRACT ONLY. The router below exists so that FastAPI can generate the
OpenAPI draft (``docs/api/openapi-v1-draft.json``). Every handler answers
501 Not Implemented. The router is **not** included in ``backend.app.main``;
real endpoints are implemented in A2 (content), A6 (sessions, audio) and A11
(progress). Regenerate the draft with::

    .venv\\Scripts\\python.exe -m backend.app.api.v1.contract > docs\\api\\openapi-v1-draft.json

HTTP policy (``D-033``): 200 only for a successfully processed chunk; invalid
audio is 400/415/422; provider unavailability is 503; unexpected processing
failures are 500. ``ERROR_CODE_HTTP_STATUS`` is the single mapping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Annotated, NoReturn
from uuid import UUID

from fastapi import APIRouter, Body, FastAPI, Header, HTTPException, Path

from backend.app.api.v1.schemas import (
    PASSAGE_ID_PATTERN,
    ClientStateResponse,
    CreateSessionRequest,
    DeleteClientResponse,
    DeleteProgressResponse,
    EndSessionResponse,
    ErrorBody,
    OptInResponse,
    PassageResponse,
    PreferencesBody,
    PreferencesResponse,
    ProgressSettingRequest,
    ReadingProgressItem,
    ReadingProgressResponse,
    SaveProgressRequest,
    SessionResponse,
    SurahListResponse,
    TajweedReport,
    TrackingUpdate,
)
from ml.tracking.contracts import (
    AUDIO_CONTENT_TYPE,
    AUDIO_MEDIA_TYPE,
    REQUIRED_CHANNELS,
    REQUIRED_SAMPLE_RATE_HZ,
    InvalidAudioError,
)
from ml.tracking.vocabulary import ErrorCode

API_PREFIX = "/api/v1"

ERROR_CODE_HTTP_STATUS: dict[ErrorCode, int] = {
    # Invalid audio content or format (application status INVALID_AUDIO).
    ErrorCode.MALFORMED_AUDIO: 400,
    ErrorCode.UNSUPPORTED_AUDIO_FORMAT: 415,
    ErrorCode.EMPTY_AUDIO: 422,
    ErrorCode.UNUSABLE_AUDIO: 422,
    # Processing failures (application status PROCESSING_ERROR).
    ErrorCode.PROVIDER_UNAVAILABLE: 503,
    ErrorCode.PROVIDER_TIMEOUT: 503,
    ErrorCode.PREPROCESSING_FAILED: 500,
    ErrorCode.RECOGNITION_FAILED: 500,
    ErrorCode.ALIGNMENT_FAILED: 500,
    ErrorCode.TRACKING_FAILED: 500,
    # Request and protocol errors.
    ErrorCode.MISSING_HEADER: 400,
    ErrorCode.INVALID_HEADER: 400,
    ErrorCode.PASSAGE_NOT_FOUND: 404,
    ErrorCode.SESSION_NOT_FOUND: 404,
    ErrorCode.SESSION_NOT_ACTIVE: 409,
    ErrorCode.SESSION_PAUSED: 409,
    ErrorCode.SEQUENCE_GAP: 409,
    ErrorCode.DUPLICATE_SEQUENCE: 409,
    ErrorCode.PAYLOAD_TOO_LARGE: 413,
    ErrorCode.VALIDATION_ERROR: 422,
    ErrorCode.INVALID_PASSAGE_ID: 422,
    ErrorCode.INVALID_PASSAGE_RANGE: 422,
    ErrorCode.OUT_OF_MVP_SCOPE: 422,
    ErrorCode.POSITION_NOT_VALIDATED: 422,
    ErrorCode.ROUTE_NOT_FOUND: 404,  # D-037: the path matches no route
    ErrorCode.METHOD_NOT_ALLOWED: 405,  # D-037: the route exists; the method does not
    ErrorCode.ANONYMOUS_TOKEN_INVALID: 401,  # D-039: missing/unknown/deleted/expired token
    ErrorCode.PROGRESS_DISABLED: 409,  # D-039: saving where you stopped is turned off
    ErrorCode.STORAGE_UNAVAILABLE: 503,  # D-039: the database cannot be reached
    ErrorCode.INTERNAL_ERROR: 500,
}
"""Every error code has exactly one HTTP status."""


def check_audio_content_type(content_type: str | None) -> None:
    """Accept only ``audio/L16`` with ``rate=16000`` and one channel (RFC 2586).

    ``channels`` may be omitted (RFC 2586 default: 1). Media type and parameter
    names are case-insensitive. Raises ``InvalidAudioError`` with
    ``UNSUPPORTED_AUDIO_FORMAT`` (HTTP 415) otherwise. Contract helper for A6.
    """
    if not content_type:
        raise InvalidAudioError(ErrorCode.UNSUPPORTED_AUDIO_FORMAT, "Content-Type is required")
    media_type, *raw_params = (part.strip() for part in content_type.split(";"))
    params: dict[str, str] = {}
    for raw in raw_params:
        name, sep, value = raw.partition("=")
        if not sep or not name.strip():
            raise InvalidAudioError(ErrorCode.UNSUPPORTED_AUDIO_FORMAT, "bad Content-Type")
        params[name.strip().lower()] = value.strip().strip('"')
    expected = {"rate": str(REQUIRED_SAMPLE_RATE_HZ), "channels": str(REQUIRED_CHANNELS)}
    params.setdefault("channels", expected["channels"])
    if media_type.lower() != AUDIO_MEDIA_TYPE.lower() or params != expected:
        raise InvalidAudioError(
            ErrorCode.UNSUPPORTED_AUDIO_FORMAT,
            f"audio must be sent as Content-Type: {AUDIO_CONTENT_TYPE}",
        )


@dataclass(frozen=True)
class EndpointContract:
    api_id: str
    method: str
    path: str
    milestone: str
    success_status: int
    error_codes: tuple[ErrorCode, ...]
    draft: bool = False

    @property
    def errors(self) -> dict[int, tuple[ErrorCode, ...]]:
        grouped: dict[int, tuple[ErrorCode, ...]] = {}
        for code in self.error_codes:
            status = ERROR_CODE_HTTP_STATUS[code]
            grouped[status] = (*grouped.get(status, ()), code)
        return grouped


_SESSION = f"{API_PREFIX}/recitation/sessions"
_PASSAGE_ERRORS = (
    ErrorCode.PASSAGE_NOT_FOUND,
    ErrorCode.INVALID_PASSAGE_ID,
    ErrorCode.INVALID_PASSAGE_RANGE,
    ErrorCode.OUT_OF_MVP_SCOPE,
)

_PROGRESS = f"{API_PREFIX}/reading-progress"
_PREFERENCES = f"{API_PREFIX}/preferences"
_CLIENTS = f"{API_PREFIX}/anonymous-clients"
_STORAGE_ERRORS = (ErrorCode.ANONYMOUS_TOKEN_INVALID, ErrorCode.STORAGE_UNAVAILABLE)
"""Every A11 endpoint that needs the opt-in bearer token can fail with these."""

ENDPOINTS: tuple[EndpointContract, ...] = (
    EndpointContract(
        "API-10", "GET", f"{API_PREFIX}/surahs", "A2", 200, (ErrorCode.INTERNAL_ERROR,)
    ),
    EndpointContract(
        "API-01",
        "GET",
        f"{API_PREFIX}/passages/{{passage_id}}",
        "A2",
        200,
        (*_PASSAGE_ERRORS, ErrorCode.INTERNAL_ERROR),
    ),
    EndpointContract(
        "API-02",
        "POST",
        _SESSION,
        "A6",
        201,
        (*_PASSAGE_ERRORS, ErrorCode.VALIDATION_ERROR, ErrorCode.PROVIDER_UNAVAILABLE),
    ),
    EndpointContract(
        "API-03",
        "POST",
        f"{_SESSION}/{{session_id}}/audio",
        "A6",
        200,
        (
            ErrorCode.MISSING_HEADER,
            ErrorCode.INVALID_HEADER,
            ErrorCode.MALFORMED_AUDIO,
            ErrorCode.SESSION_NOT_FOUND,
            ErrorCode.SESSION_NOT_ACTIVE,
            ErrorCode.SESSION_PAUSED,
            ErrorCode.SEQUENCE_GAP,
            ErrorCode.DUPLICATE_SEQUENCE,
            ErrorCode.PAYLOAD_TOO_LARGE,
            ErrorCode.UNSUPPORTED_AUDIO_FORMAT,
            ErrorCode.EMPTY_AUDIO,
            ErrorCode.UNUSABLE_AUDIO,
            ErrorCode.PREPROCESSING_FAILED,
            ErrorCode.RECOGNITION_FAILED,
            ErrorCode.ALIGNMENT_FAILED,
            ErrorCode.TRACKING_FAILED,
            ErrorCode.INTERNAL_ERROR,
            ErrorCode.PROVIDER_UNAVAILABLE,
            ErrorCode.PROVIDER_TIMEOUT,
        ),
    ),
    EndpointContract(
        "API-04", "GET", f"{_SESSION}/{{session_id}}", "A6", 200, (ErrorCode.SESSION_NOT_FOUND,)
    ),
    EndpointContract(  # additive (Tajweed prototype); no existing endpoint changes
        "API-19",
        "GET",
        f"{_SESSION}/{{session_id}}/tajweed",
        "TAJWEED-MVP",
        200,
        (ErrorCode.SESSION_NOT_FOUND,),
    ),
    EndpointContract(
        "API-05",
        "POST",
        f"{_SESSION}/{{session_id}}/end",
        "A6",
        200,
        (ErrorCode.SESSION_NOT_FOUND,),
    ),
    EndpointContract(
        "API-11",
        "POST",
        f"{_SESSION}/{{session_id}}/pause",
        "A6",
        200,
        (ErrorCode.SESSION_NOT_FOUND, ErrorCode.SESSION_NOT_ACTIVE),
    ),
    EndpointContract(
        "API-12",
        "POST",
        f"{_SESSION}/{{session_id}}/resume",
        "A6",
        200,
        (ErrorCode.SESSION_NOT_FOUND, ErrorCode.SESSION_NOT_ACTIVE),
    ),
    EndpointContract(
        "API-06",
        "POST",
        f"{_SESSION}/{{session_id}}/progress",
        "A11",
        200,
        (
            *_STORAGE_ERRORS,
            ErrorCode.SESSION_NOT_FOUND,
            ErrorCode.VALIDATION_ERROR,
            ErrorCode.POSITION_NOT_VALIDATED,
            ErrorCode.PROGRESS_DISABLED,
        ),
    ),
    EndpointContract("API-07", "GET", _PROGRESS, "A11", 200, _STORAGE_ERRORS),
    EndpointContract("API-14", "DELETE", _PROGRESS, "A11", 200, _STORAGE_ERRORS),
    EndpointContract("API-09", "GET", _PREFERENCES, "A11", 200, _STORAGE_ERRORS),
    EndpointContract(
        "API-13", "PUT", _PREFERENCES, "A11", 200, (*_STORAGE_ERRORS, ErrorCode.VALIDATION_ERROR)
    ),
    EndpointContract("API-15", "POST", _CLIENTS, "A11", 201, (ErrorCode.STORAGE_UNAVAILABLE,)),
    EndpointContract("API-16", "GET", f"{_CLIENTS}/me", "A11", 200, _STORAGE_ERRORS),
    EndpointContract(
        "API-17",
        "PATCH",
        f"{_CLIENTS}/me",
        "A11",
        200,
        (*_STORAGE_ERRORS, ErrorCode.VALIDATION_ERROR),
    ),
    EndpointContract("API-18", "DELETE", f"{_CLIENTS}/me", "A11", 200, _STORAGE_ERRORS),
)
"""API-08 (reading history) is not built: excluded from A11 by D-038 (11)."""


def error_responses(api_id: str) -> dict[int | str, dict[str, object]]:
    contract = next(e for e in ENDPOINTS if e.api_id == api_id)
    return {
        status: {
            "model": ErrorBody,
            "description": "error_code: " + ", ".join(code.value for code in codes),
        }
        for status, codes in sorted(contract.errors.items())
    }


def _not_implemented(api_id: str) -> NoReturn:
    raise HTTPException(status_code=501, detail=f"{api_id} is an A1 contract stub")


PassageIdPath = Annotated[str, Path(pattern=PASSAGE_ID_PATTERN, examples=["1:1-1:7"])]

router = APIRouter(prefix=API_PREFIX)


@router.get(
    "/surahs",
    response_model=SurahListResponse,
    responses=error_responses("API-10"),
    summary="API-10: Surah list with MVP-scope flag",
    tags=["content"],
)
def list_surahs() -> SurahListResponse:
    _not_implemented("API-10")


@router.get(
    "/passages/{passage_id}",
    response_model=PassageResponse,
    responses=error_responses("API-01"),
    summary="API-01: assembled canonical passage",
    tags=["content"],
)
def get_passage(passage_id: PassageIdPath) -> PassageResponse:
    _not_implemented("API-01")


@router.post(
    "/recitation/sessions",
    status_code=201,
    response_model=SessionResponse,
    responses=error_responses("API-02"),
    summary="API-02: create a recitation session",
    tags=["recitation"],
)
def create_session(request: CreateSessionRequest) -> SessionResponse:
    _not_implemented("API-02")


@router.post(
    "/recitation/sessions/{session_id}/audio",
    response_model=TrackingUpdate,
    responses=error_responses("API-03"),
    summary="API-03: submit one audio chunk (raw L16 body; never stored)",
    description=(
        "200 only when the chunk was processed (POSITION_AVAILABLE, UNCERTAIN, WAITING, "
        "OFF_PASSAGE). Invalid audio: 400/415/422. Provider unavailable or timed out: 503. "
        "Unexpected processing failure: 500. Once the sequence number is accepted, error "
        "bodies carry `recitation` with the application status and the retained highlight."
    ),
    tags=["recitation"],
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                AUDIO_CONTENT_TYPE: {
                    "schema": {
                        "type": "string",
                        "format": "binary",
                        "description": (
                            "16-bit linear PCM, big-endian (RFC 2586 audio/L16), 16 kHz, "
                            "mono. Processed in memory only; never written to disk, "
                            "database or logs."
                        ),
                    }
                }
            },
        }
    },
)
def submit_audio_chunk(
    session_id: UUID,
    x_sequence_number: Annotated[int, Header(alias="X-Sequence-Number", ge=0)],
    x_stream_start_ms: Annotated[int, Header(alias="X-Stream-Start-Ms", ge=0)],
    x_capture_start_ts: Annotated[
        float | None,
        Header(
            alias="X-Capture-Start-Ts",
            description="Client monotonic-clock ms (performance.now()); echoed only",
        ),
    ] = None,
) -> TrackingUpdate:
    _not_implemented("API-03")


@router.get(
    "/recitation/sessions/{session_id}",
    response_model=SessionResponse,
    responses=error_responses("API-04"),
    summary="API-04: session state and last valid position",
    tags=["recitation"],
)
def get_session(session_id: UUID) -> SessionResponse:
    _not_implemented("API-04")


@router.get(
    "/recitation/sessions/{session_id}/tajweed",
    response_model=TajweedReport,
    responses=error_responses("API-19"),
    summary="API-19: Tajweed prototype results (unvalidated; needs real recognition)",
    tags=["recitation"],
)
def get_tajweed(session_id: UUID) -> TajweedReport:
    _not_implemented("API-19")


@router.post(
    "/recitation/sessions/{session_id}/end",
    response_model=EndSessionResponse,
    responses=error_responses("API-05"),
    summary="API-05: end the session and discard all audio state",
    tags=["recitation"],
)
def end_session(session_id: UUID) -> EndSessionResponse:
    _not_implemented("API-05")


@router.post(
    "/recitation/sessions/{session_id}/pause",
    response_model=SessionResponse,
    responses=error_responses("API-11"),
    summary="API-11: deliberate user pause (status PAUSED; highlight kept)",
    tags=["recitation"],
)
def pause_session(session_id: UUID) -> SessionResponse:
    _not_implemented("API-11")


@router.post(
    "/recitation/sessions/{session_id}/resume",
    response_model=SessionResponse,
    responses=error_responses("API-12"),
    summary="API-12: resume after a deliberate pause (status WAITING)",
    tags=["recitation"],
)
def resume_session(session_id: UUID) -> SessionResponse:
    _not_implemented("API-12")


Bearer = Annotated[
    str | None,
    Header(
        alias="Authorization",
        description="`Bearer <token>` from API-15. Never sent in a URL (D-039).",
    ),
]


@router.post(
    "/recitation/sessions/{session_id}/progress",
    response_model=ReadingProgressItem,
    responses=error_responses("API-06"),
    summary="API-06: save the session's own server-confirmed position (where you stopped)",
    tags=["progress"],
)
def save_progress(
    session_id: UUID, request: Annotated[SaveProgressRequest, Body()], authorization: Bearer = None
) -> ReadingProgressItem:
    _not_implemented("API-06")


@router.get(
    "/reading-progress",
    response_model=ReadingProgressResponse,
    responses=error_responses("API-07"),
    summary="API-07: saved positions (where you stopped) for this opted-in browser",
    tags=["progress"],
)
def list_reading_progress(authorization: Bearer = None) -> ReadingProgressResponse:
    _not_implemented("API-07")


@router.delete(
    "/reading-progress",
    response_model=DeleteProgressResponse,
    responses=error_responses("API-14"),
    summary="API-14: delete saved positions only (preferences and token stay)",
    tags=["progress"],
)
def delete_reading_progress(authorization: Bearer = None) -> DeleteProgressResponse:
    _not_implemented("API-14")


@router.get(
    "/preferences",
    response_model=PreferencesResponse,
    responses=error_responses("API-09"),
    summary="API-09: display preferences (text size, contrast)",
    tags=["preferences"],
)
def get_preferences(authorization: Bearer = None) -> PreferencesResponse:
    _not_implemented("API-09")


@router.put(
    "/preferences",
    response_model=PreferencesResponse,
    responses=error_responses("API-13"),
    summary="API-13: save display preferences",
    tags=["preferences"],
)
def put_preferences(
    request: Annotated[PreferencesBody, Body()], authorization: Bearer = None
) -> PreferencesResponse:
    _not_implemented("API-13")


@router.post(
    "/anonymous-clients",
    response_model=OptInResponse,
    status_code=201,
    responses=error_responses("API-15"),
    summary="API-15: opt in to saving; returns a bearer token once",
    tags=["privacy"],
)
def opt_in() -> OptInResponse:
    _not_implemented("API-15")


@router.get(
    "/anonymous-clients/me",
    response_model=ClientStateResponse,
    responses=error_responses("API-16"),
    summary="API-16: whether saving is on, and the retention period",
    tags=["privacy"],
)
def client_state(authorization: Bearer = None) -> ClientStateResponse:
    _not_implemented("API-16")


@router.patch(
    "/anonymous-clients/me",
    response_model=ClientStateResponse,
    responses=error_responses("API-17"),
    summary="API-17: turn saving on or off (existing data is kept)",
    tags=["privacy"],
)
def set_progress_enabled(
    request: Annotated[ProgressSettingRequest, Body()], authorization: Bearer = None
) -> ClientStateResponse:
    _not_implemented("API-17")


@router.delete(
    "/anonymous-clients/me",
    response_model=DeleteClientResponse,
    responses=error_responses("API-18"),
    summary="API-18: turn off and delete all saved data; the token stops working",
    tags=["privacy"],
)
def delete_client(authorization: Bearer = None) -> DeleteClientResponse:
    _not_implemented("API-18")


def build_contract_app() -> FastAPI:
    """Build a throwaway app holding only the contract stubs, for OpenAPI generation."""
    app = FastAPI(
        title="Noor-Al-Mushaf API v1 (A1 contract draft)",
        version="0.1.0-a1",
        description=(
            "Contract only: every endpoint answers 501 until implemented "
            "(A2, A6, A11). Errors use ErrorBody."
        ),
    )
    app.include_router(router)
    return app


def openapi_draft() -> dict[str, object]:
    return build_contract_app().openapi()


if __name__ == "__main__":
    print(json.dumps(openapi_draft(), indent=2, ensure_ascii=False, sort_keys=True))
