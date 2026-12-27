"""Error responses in the single ``ErrorBody`` shape (A1 contract, ``D-033``).

The HTTP status always comes from ``ERROR_CODE_HTTP_STATUS``. Messages are
fixed, safe strings: no file paths, stack traces, audio or personal data.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.api.v1.contract import ERROR_CODE_HTTP_STATUS
from backend.app.api.v1.schemas import ErrorBody, RecitationErrorContext
from backend.app.services.quran_content import ContentError
from backend.app.services.recitation_sessions import RecitationError
from backend.app.services.user_storage import StorageError
from ml.tracking.vocabulary import ErrorCode

logger = logging.getLogger(__name__)


def error_response(
    error_code: ErrorCode,
    message: str,
    *,
    details: dict[str, str | int | None] | None = None,
    recitation: RecitationErrorContext | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorBody(error_code=error_code, message=message, details=details, recitation=recitation)
    return JSONResponse(
        status_code=ERROR_CODE_HTTP_STATUS[error_code],
        headers=headers,
        # Omit absent optional top-level fields; keep required nulls inside `recitation`.
        content={k: v for k, v in body.model_dump(mode="json").items() if v is not None},
    )


async def _content_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ContentError)
    if exc.error_code is ErrorCode.INTERNAL_ERROR:
        logger.error("Content service failure: %s", type(exc.__cause__ or exc).__name__)
    return error_response(exc.error_code, exc.message)


async def _recitation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RecitationError)
    return error_response(
        exc.error_code, exc.message, details=exc.details, recitation=exc.recitation
    )


async def _storage_error(_: Request, exc: Exception) -> JSONResponse:
    """A11: fixed messages only; never the token, the database URL or SQL details."""
    assert isinstance(exc, StorageError)
    return error_response(exc.error_code, exc.message, headers=exc.headers)


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    return error_response(ErrorCode.VALIDATION_ERROR, "The request is not valid")


ROUTE_NOT_FOUND_MESSAGE = "The requested route does not exist"
METHOD_NOT_ALLOWED_MESSAGE = "This HTTP method is not allowed for the requested route"


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    """D-037: routing failures in the A1 ErrorBody shape.

    Starlette raises 404 when no route matches the path and 405 (with an
    ``Allow`` header) when the path matches but the method does not. Application
    errors such as an unknown session are ``RecitationError``/``ContentError``
    and never reach this handler, so ``SESSION_NOT_FOUND`` and
    ``PASSAGE_NOT_FOUND`` are unchanged. Any other ``HTTPException`` keeps
    FastAPI's default handling.
    """
    assert isinstance(exc, StarletteHTTPException)
    if exc.status_code == 404:
        return error_response(ErrorCode.ROUTE_NOT_FOUND, ROUTE_NOT_FOUND_MESSAGE)
    if exc.status_code == 405:
        # Keep standard HTTP semantics: the Allow header lists the route's methods.
        allow = (exc.headers or {}).get("Allow") or (exc.headers or {}).get("allow")
        return error_response(
            ErrorCode.METHOD_NOT_ALLOWED,
            METHOD_NOT_ALLOWED_MESSAGE,
            headers={"Allow": allow} if allow else None,
        )
    return await http_exception_handler(request, exc)


async def _unexpected_error(_: Request, exc: Exception) -> JSONResponse:
    logger.error("Unexpected error: %s", type(exc).__name__)
    return error_response(ErrorCode.INTERNAL_ERROR, "An unexpected error occurred")


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ContentError, _content_error)
    app.add_exception_handler(RecitationError, _recitation_error)
    app.add_exception_handler(StorageError, _storage_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _unexpected_error)
