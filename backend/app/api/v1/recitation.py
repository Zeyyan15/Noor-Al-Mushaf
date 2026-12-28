"""Recitation session endpoints: API-02/03/04/05/11/12 (Implementation Phase 1, A6).

Paths, response models and error codes follow the approved A1 contract
(``backend/app/api/v1/contract.py``, ``docs/PHASE1_ARCHITECTURE.md`` §4-§5).
Session IDs are taken as plain path strings so that a malformed ID is answered
404 ``SESSION_NOT_FOUND`` (no session can have it), as the contract lists.

API-03 reads the raw ``audio/L16`` body itself, after the header, format and
size checks, and never more than the A6 chunk limit. The body is passed to the
session service and is not logged, stored or echoed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Mapping
from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool

from backend.app.api.v1.contract import API_PREFIX, error_responses
from backend.app.api.v1.schemas import (
    CreateSessionRequest,
    EndSessionResponse,
    SessionResponse,
    TajweedReport,
    TajweedResultOut,
    TrackingUpdate,
)
from backend.app.core.config import get_settings
from backend.app.core.recitation_config import load_recitation_config
from backend.app.services.provider_registry import (
    ProviderContext,
    build_provider,
    omission_check_config,
    recognition_options,
    select_aligner,
)
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_sessions import RecitationService
from ml.analysis.tajweed import RULE_NAMES
from ml.analysis.tajweed_live import check_tajweed_activation, mvp_live_settings
from ml.tracking.contracts import AUDIO_CONTENT_TYPE, ProviderKind

router = APIRouter(prefix=f"{API_PREFIX}/recitation/sessions", tags=["recitation"])
logger = logging.getLogger(__name__)


def get_sweep_interval_seconds() -> float:
    """A10: interval of the background expiry sweep (``recitation.sweep_interval_seconds``)."""
    return load_recitation_config(get_settings()).sweep_interval_seconds


async def sweep_periodically(service: RecitationService, interval_s: float) -> None:
    """A10: expire idle or over-age sessions on a timer, not only when a request arrives.

    Releases the provider stream, aligner and tracker of a session the client
    abandoned (closed tab, lost network). Runs until cancelled at shutdown; a
    failing sweep is logged by type name only and the loop continues.
    """
    while True:
        await asyncio.sleep(interval_s)
        try:
            await asyncio.to_thread(service.sweep)
        except Exception as exc:  # never stop the loop; no details logged
            logger.warning("Session sweep failed: %s", type(exc).__name__)


def build_recitation_service(
    settings: dict, environ: Mapping[str, str] | None = None
) -> RecitationService:
    """Validate the recitation config and build the service. Raises on any bad selection.

    No fallback: an unknown provider, a provider that cannot be built, or the
    scripted provider outside development/test stops here with an error.
    """
    config = load_recitation_config(settings, environ)
    content = get_quran_content_service()
    provider = build_provider(
        config.recognition,
        context=ProviderContext(
            app_environment=config.app_environment,
            content=content,
            scripted_script=config.scripted_script,
        ),
    )
    env = os.environ if environ is None else environ
    options = recognition_options(env)  # Issue 2 switches (D-062)
    approval = env.get("TAJWEED_ASSESSMENT_APPROVAL")
    tajweed = None
    if approval:
        # D-007: off unless a validation approval is recorded; refuses a malformed value.
        check_tajweed_activation(approval)
        tajweed = mvp_live_settings()
    timeout_ms = config.recognition.timeout_ms
    if provider is not None and provider.info.kind is ProviderKind.TEMPORARY_BASELINE:
        # D-055: a CPU model run over a 2.5 s window can take over 2 s on the 2-core
        # laptop; a longer limit avoids failing a session that is merely slow.
        timeout_ms = int(env.get("CTC_TIMEOUT_MS", "8000"))
    return RecitationService(
        provider=provider,
        limits=config.limits,
        timeout_ms=timeout_ms,
        content=content,
        aligner=select_aligner(provider, options),  # G10 (D-055): S3 posterior aligner
        tajweed=tajweed,
        omission=omission_check_config(options),
    )


@lru_cache(maxsize=1)
def get_recitation_service() -> RecitationService:
    """FastAPI dependency: the process-wide session service.

    Built at application startup (``main.lifespan``), so a bad provider
    configuration stops the server from starting instead of failing later.
    """
    return build_recitation_service(get_settings())


def shutdown_recitation_service() -> None:
    """Close every session and its provider stream (server shutdown)."""
    if get_recitation_service.cache_info().currsize:
        get_recitation_service().shutdown()
        get_recitation_service.cache_clear()


Service = Annotated[RecitationService, Depends(get_recitation_service)]


@router.post(
    "",
    status_code=201,
    response_model=SessionResponse,
    responses=error_responses("API-02"),
    summary="API-02: create a recitation session",
)
def create_session(request: CreateSessionRequest, service: Service) -> SessionResponse:
    return service.create_session(request.passage_id, request.resume_from_position)


@router.post(
    "/{session_id}/audio",
    response_model=TrackingUpdate,
    responses=error_responses("API-03"),
    summary="API-03: submit one audio chunk (raw L16 body; never stored)",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {AUDIO_CONTENT_TYPE: {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def submit_audio_chunk(session_id: str, request: Request, service: Service) -> TrackingUpdate:
    received_at = time.perf_counter()
    headers = service.check_chunk_request(
        session_id,
        request.headers,
        request.headers.get("content-type"),
        request.headers.get("content-length"),
    )
    limit = service.limits.max_chunk_bytes
    buffer = bytearray()
    async for part in request.stream():
        buffer += part
        if len(buffer) > limit:
            buffer.clear()
            raise service.payload_too_large()
    body = bytes(buffer)
    buffer.clear()
    try:
        return await run_in_threadpool(
            service.process_chunk, session_id, headers, body, received_at
        )
    finally:
        del body


@router.get(
    "/{session_id}",
    response_model=SessionResponse,
    responses=error_responses("API-04"),
    summary="API-04: session state and last valid position",
)
def get_session(session_id: str, service: Service) -> SessionResponse:
    return service.get_session(session_id)


@router.get(
    "/{session_id}/tajweed",
    response_model=TajweedReport,
    responses=error_responses("API-19"),
    summary="API-19: Tajweed prototype results (unvalidated; needs real recognition)",
)
def get_tajweed(session_id: str, service: Service) -> TajweedReport:
    report = service.tajweed_report(session_id)
    results = [
        TajweedResultOut(
            word_id=r.word_id,
            rule=r.rule.value,
            rule_name=RULE_NAMES[r.rule],
            outcome=r.outcome.value,
            measured_counts=r.measured_counts,
            required_counts=r.required_counts,
            evidence=r.evidence,
            guidance=r.guidance,
            validated=False,
        )
        for r in report["results"]
    ]
    return TajweedReport(session_id=session_id, **{**report, "results": results})


@router.post(
    "/{session_id}/end",
    response_model=EndSessionResponse,
    responses=error_responses("API-05"),
    summary="API-05: end the session and discard all audio state",
)
def end_session(session_id: str, service: Service) -> EndSessionResponse:
    return service.end(session_id)


@router.post(
    "/{session_id}/pause",
    response_model=SessionResponse,
    responses=error_responses("API-11"),
    summary="API-11: deliberate user pause (status PAUSED; highlight kept)",
)
def pause_session(session_id: str, service: Service) -> SessionResponse:
    return service.pause(session_id)


@router.post(
    "/{session_id}/resume",
    response_model=SessionResponse,
    responses=error_responses("API-12"),
    summary="API-12: resume after a deliberate pause (status WAITING)",
)
def resume_session(session_id: str, service: Service) -> SessionResponse:
    return service.resume(session_id)
