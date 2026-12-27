"""A11 routes: opt-in saved progress and display preferences (D-038, D-039).

The opt-in token is read from ``Authorization: Bearer <token>`` only, never
from a URL, and is never logged or echoed. The database is optional for the rest
of the app: if it is down, only these routes answer 503 STORAGE_UNAVAILABLE.
"""

from __future__ import annotations

import asyncio
import logging
from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Body, Depends, Header

from backend.app.api.v1.contract import API_PREFIX, error_responses
from backend.app.api.v1.recitation import get_recitation_service
from backend.app.api.v1.schemas import (
    ClientStateResponse,
    DeleteClientResponse,
    DeleteProgressResponse,
    OptInResponse,
    PreferencesBody,
    PreferencesResponse,
    ProgressSettingRequest,
    ReadingProgressItem,
    ReadingProgressResponse,
    SaveProgressRequest,
)
from backend.app.core.config import get_settings
from backend.app.db.engine import get_engine, make_session_factory
from backend.app.services.recitation_sessions import RecitationError, RecitationService
from backend.app.services.user_storage import (
    ClientState,
    ProgressItem,
    StorageError,
    UserStorageService,
)
from ml.tracking.vocabulary import ErrorCode

logger = logging.getLogger(__name__)
router = APIRouter(prefix=API_PREFIX)

POSITION_NOT_CONFIRMED_MESSAGE = (
    "Only a position the server confirmed in this session can be saved as where you stopped"
)


def storage_settings() -> dict:
    return get_settings().get("storage", {})


@lru_cache
def get_user_storage() -> UserStorageService:
    retention = int(storage_settings().get("retention_days", 90))
    return UserStorageService(make_session_factory(get_engine()), retention_days=retention)


def get_cleanup_interval_seconds() -> float:
    return float(storage_settings().get("cleanup_interval_seconds", 3600))


async def purge_periodically(storage: UserStorageService, interval_s: float) -> None:
    """D-038 (7): delete data inactive for the retention period, on a timer.

    Runs until cancelled at shutdown. A failure (e.g. no database) is logged by
    type name only and retried at the next interval.
    """
    while True:
        try:
            removed = await asyncio.to_thread(storage.purge_expired)
            if removed:
                logger.info("Retention cleanup removed %d inactive client(s)", removed)
        except Exception as exc:  # StorageError when the database is down
            logger.warning("Retention cleanup skipped: %s", type(exc).__name__)
        await asyncio.sleep(interval_s)


Storage = Annotated[UserStorageService, Depends(get_user_storage)]
Recitation = Annotated[RecitationService, Depends(get_recitation_service)]
Authorization = Annotated[str | None, Header()]


def bearer(authorization: str | None) -> str | None:
    """The token from ``Bearer <token>``, or None. Never logged."""
    if not authorization:
        return None
    scheme, _, value = authorization.partition(" ")
    return value.strip() if scheme.lower() == "bearer" and value.strip() else None


def _state(storage: UserStorageService, state: ClientState) -> ClientStateResponse:
    return ClientStateResponse(
        progress_enabled=state.progress_enabled,
        retention_days=storage.retention_days,
        last_activity_at=state.last_activity_at,
    )


def _item(item: ProgressItem) -> ReadingProgressItem:
    return ReadingProgressItem(
        passage_id=item.passage_id,
        last_valid_position=item.last_valid_position,
        last_valid_word_id=item.last_valid_word_id,
        saved_at=item.saved_at,
    )


# -- opt-in client (privacy controls) ---------------------------------------------------


@router.post(
    "/anonymous-clients",
    response_model=OptInResponse,
    status_code=201,
    responses=error_responses("API-15"),
    summary="API-15: opt in to saving; returns a bearer token once",
    tags=["privacy"],
)
def opt_in(storage: Storage) -> OptInResponse:
    token, state = storage.opt_in()
    return OptInResponse(
        token=token, progress_enabled=state.progress_enabled, retention_days=storage.retention_days
    )


@router.get(
    "/anonymous-clients/me",
    response_model=ClientStateResponse,
    responses=error_responses("API-16"),
    summary="API-16: whether saving is on, and the retention period",
    tags=["privacy"],
)
def client_state(storage: Storage, authorization: Authorization = None) -> ClientStateResponse:
    return _state(storage, storage.client_state(bearer(authorization)))


@router.patch(
    "/anonymous-clients/me",
    response_model=ClientStateResponse,
    responses=error_responses("API-17"),
    summary="API-17: turn saving on or off (existing data is kept)",
    tags=["privacy"],
)
def set_progress_enabled(
    request: Annotated[ProgressSettingRequest, Body()],
    storage: Storage,
    authorization: Authorization = None,
) -> ClientStateResponse:
    state = storage.set_progress_enabled(bearer(authorization), request.progress_enabled)
    return _state(storage, state)


@router.delete(
    "/anonymous-clients/me",
    response_model=DeleteClientResponse,
    responses=error_responses("API-18"),
    summary="API-18: turn off and delete all saved data; the token stops working",
    tags=["privacy"],
)
def delete_client(storage: Storage, authorization: Authorization = None) -> DeleteClientResponse:
    storage.delete_client(bearer(authorization))
    return DeleteClientResponse(deleted=True)


# -- preferences ------------------------------------------------------------------------


@router.get(
    "/preferences",
    response_model=PreferencesResponse,
    responses=error_responses("API-09"),
    summary="API-09: display preferences (text size, contrast)",
    tags=["preferences"],
)
def get_preferences(storage: Storage, authorization: Authorization = None) -> PreferencesResponse:
    prefs = storage.get_preferences(bearer(authorization))
    return PreferencesResponse(
        text_size=prefs.text_size, contrast=prefs.contrast, stored=prefs.stored  # type: ignore[arg-type]
    )


@router.put(
    "/preferences",
    response_model=PreferencesResponse,
    responses=error_responses("API-13"),
    summary="API-13: save display preferences",
    tags=["preferences"],
)
def put_preferences(
    request: Annotated[PreferencesBody, Body()],
    storage: Storage,
    authorization: Authorization = None,
) -> PreferencesResponse:
    prefs = storage.put_preferences(bearer(authorization), request.text_size, request.contrast)
    return PreferencesResponse(
        text_size=prefs.text_size, contrast=prefs.contrast, stored=True  # type: ignore[arg-type]
    )


# -- progress ---------------------------------------------------------------------------


@router.get(
    "/reading-progress",
    response_model=ReadingProgressResponse,
    responses=error_responses("API-07"),
    summary="API-07: saved positions (where you stopped) for this opted-in browser",
    tags=["progress"],
)
def list_reading_progress(
    storage: Storage, authorization: Authorization = None
) -> ReadingProgressResponse:
    enabled, items = storage.list_progress(bearer(authorization))
    return ReadingProgressResponse(progress_enabled=enabled, items=[_item(i) for i in items])


@router.delete(
    "/reading-progress",
    response_model=DeleteProgressResponse,
    responses=error_responses("API-14"),
    summary="API-14: delete saved positions only (preferences and token stay)",
    tags=["progress"],
)
def delete_reading_progress(
    storage: Storage, authorization: Authorization = None
) -> DeleteProgressResponse:
    return DeleteProgressResponse(deleted_count=storage.delete_progress(bearer(authorization)))


@router.post(
    "/recitation/sessions/{session_id}/progress",
    response_model=ReadingProgressItem,
    responses=error_responses("API-06"),
    summary="API-06: save the session's own server-confirmed position (where you stopped)",
    tags=["progress"],
)
def save_progress(
    session_id: UUID,
    request: Annotated[SaveProgressRequest, Body()],
    storage: Storage,
    recitation: Recitation,
    authorization: Authorization = None,
) -> ReadingProgressItem:
    token = bearer(authorization)
    # Authenticate first, so an invalid token learns nothing about the session.
    storage.client_state(token)
    passage_id, position, word_id = recitation.confirmed_position(str(session_id))
    # D-038 (6): only the server's own POSITION_AVAILABLE position for this session,
    # for this passage. The client names the position; the server decides the word.
    if (
        position is None
        or word_id is None
        or passage_id != request.passage_id
        or position != request.last_valid_position
    ):
        raise RecitationError(ErrorCode.POSITION_NOT_VALIDATED, POSITION_NOT_CONFIRMED_MESSAGE)
    return _item(storage.save_progress(token, passage_id, position, word_id))


__all__ = ["StorageError", "router", "get_user_storage", "purge_periodically"]
