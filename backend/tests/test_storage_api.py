"""A11 storage API checks that need NO database (D-038, D-039).

The database-backed behaviour is tested against real PostgreSQL in
``test_storage_postgres.py``. Here: the database being unreachable, token
header parsing, policy constants, and that the rest of the app works without
a database.
"""

from __future__ import annotations

import logging
import time
import typing

import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1.schemas import Contrast, ErrorBody, OptInResponse, TextSize
from backend.app.api.v1.storage import bearer, get_user_storage
from backend.app.core.config import get_settings
from backend.app.db.engine import make_engine, make_session_factory
from backend.app.db.models import CONTRASTS, DEFAULT_CONTRAST, DEFAULT_TEXT_SIZE, TEXT_SIZES
from backend.app.main import app
from backend.app.services.user_storage import UserStorageService, new_token

API = "/api/v1"
# Nothing listens on port 1: a guaranteed "database down".
DOWN_URL = "postgresql+psycopg://noor_user:secret-db-password@127.0.0.1:1/noor_test"


@pytest.fixture
def down_client():
    storage = UserStorageService(make_session_factory(make_engine(DOWN_URL, 1)))
    app.dependency_overrides[get_user_storage] = lambda: storage
    yield TestClient(app), storage
    app.dependency_overrides.pop(get_user_storage, None)


def test_policy_values_match_d038() -> None:
    storage = get_settings()["storage"]
    assert storage["retention_days"] == 90
    assert storage["cleanup_interval_seconds"] > 0
    assert set(typing.get_args(TextSize)) == set(TEXT_SIZES)
    assert set(typing.get_args(Contrast)) == set(CONTRASTS)
    assert DEFAULT_TEXT_SIZE in TEXT_SIZES and DEFAULT_CONTRAST in CONTRASTS


def test_tokens_are_random_256_bit_base64url() -> None:
    tokens = {new_token() for _ in range(200)}
    assert len(tokens) == 200
    for token in tokens:
        OptInResponse(token=token, progress_enabled=True, retention_days=90)
        assert len(token) == 43


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("", None),
        ("Bearer", None),
        ("Bearer   ", None),
        ("Basic abc", None),
        ("Bearer abc", "abc"),
        ("bearer abc", "abc"),
    ],
)
def test_bearer_header_parsing(header, expected) -> None:
    assert bearer(header) == expected


def test_database_down_is_503_with_a_fixed_message(down_client, caplog) -> None:
    client, _ = down_client
    caplog.set_level(logging.DEBUG)
    token = new_token()
    started = time.perf_counter()
    responses = [
        client.post(f"{API}/anonymous-clients"),
        client.get(f"{API}/preferences", headers={"Authorization": f"Bearer {token}"}),
        client.get(f"{API}/reading-progress", headers={"Authorization": f"Bearer {token}"}),
    ]
    assert time.perf_counter() - started < 15
    for response in responses:
        assert response.status_code == 503, response.text
        body = ErrorBody.model_validate(response.json())
        assert body.error_code.value == "STORAGE_UNAVAILABLE"
        for secret in ("secret-db-password", "127.0.0.1", "psycopg", "Operational", token):
            assert secret not in response.text
    for secret in ("secret-db-password", token):
        assert secret not in caplog.text


def test_missing_or_malformed_token_is_401_without_touching_the_database(down_client) -> None:
    client, _ = down_client
    for header in ({}, {"Authorization": "Bearer short"}, {"Authorization": "Basic x"}):
        response = client.get(f"{API}/preferences", headers=header)
        assert response.status_code == 401  # not 503: rejected before any database access
        assert response.json()["error_code"] == "ANONYMOUS_TOKEN_INVALID"


def test_reading_works_without_a_database(down_client) -> None:
    client, _ = down_client
    assert client.get(f"{API}/surahs").status_code == 200
    assert client.get(f"{API}/passages/1:1-1:7").status_code == 200


def test_app_starts_and_stops_with_the_database_down(monkeypatch) -> None:
    """The retention task tolerates a missing database: the app still serves."""
    storage = UserStorageService(make_session_factory(make_engine(DOWN_URL, 1)))
    monkeypatch.setattr("backend.app.main.get_user_storage", lambda: storage)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
