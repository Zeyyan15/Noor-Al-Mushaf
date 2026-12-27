"""A11 storage against a REAL PostgreSQL 17 database (D-038, D-039).

These tests need the local Docker database (``docker compose up -d db``) and a
separate ``noor_test`` database, so the development data in ``noor_db`` is never
touched. The URL comes from ``TEST_DATABASE_URL`` (default: the local
``noor_test``). If PostgreSQL is not reachable, every test here is SKIPPED with
the reason shown; skipped tests are never reported as passed.

Each test runs on freshly migrated tables (Alembic ``upgrade head``) and empties
them first. No audio, Quran text or real person's data is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError

from backend.app.api.v1.recitation import get_recitation_service
from backend.app.api.v1.storage import get_user_storage, purge_periodically
from backend.app.core.recitation_config import RecitationLimits
from backend.app.db.engine import make_engine, make_session_factory
from backend.app.db.models import Base
from backend.app.main import app
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_sessions import RecitationService
from backend.app.services.user_storage import UserStorageService, hash_token
from ml.tracking.contracts import (
    AUDIO_CONTENT_TYPE,
    AudioChunk,
    ProviderCapabilities,
    ProviderHealth,
    ProviderInfo,
    RecognitionResult,
    RecognitionTimings,
    Token,
)
from ml.tracking.vocabulary import ProviderKind, RecognitionStatus, UnitType

ROOT = Path(__file__).resolve().parents[2]
TEST_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://noor_user:noor_dev_password@127.0.0.1:5432/noor_test",
)
API = "/api/v1"
SESSIONS = f"{API}/recitation/sessions"
FATIHA = "1:1-1:7"
SURAH_112 = "112:1-112:4"
TABLES = ("reading_progress", "reading_preferences", "anonymous_clients")


def _reachable() -> str | None:
    try:
        engine = make_engine(TEST_URL, connect_timeout_s=2)
        with engine.connect() as c:
            version = c.execute(text("show server_version")).scalar()
        engine.dispose()
    except Exception as exc:  # not reachable: skip with the reason (no URL shown)
        return f"PostgreSQL not reachable for A11 integration tests ({type(exc).__name__})"
    if not str(version).startswith("17."):
        return f"expected PostgreSQL 17, found {version}"
    return None


SKIP_REASON = _reachable()
pytestmark = pytest.mark.skipif(SKIP_REASON is not None, reason=SKIP_REASON or "")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def alembic_config() -> Config:
    config = Config(str(ROOT / "backend" / "alembic.ini"))
    config.attributes["url"] = TEST_URL
    config.attributes["configure_logger"] = False
    return config


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    eng = make_engine(TEST_URL)
    command.upgrade(alembic_config(), "head")
    yield eng
    eng.dispose()


@pytest.fixture
def clean(engine: Engine) -> Engine:
    with engine.begin() as c:
        c.execute(text(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE"))
    return engine


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kw: float) -> None:
        self.now += timedelta(**kw)


class Provider:
    """TEST DOUBLE: returns the canonical words the test asks for; recognises nothing."""

    def __init__(self) -> None:
        self.info = ProviderInfo(
            provider_id="a11-test-double",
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
        self.say: list[str] = []

    def load(self) -> None:
        pass

    def health(self) -> ProviderHealth:
        return ProviderHealth(ready=True)

    def open_stream(self, session_id: UUID):
        return object()

    def close_stream(self, handle) -> None:
        pass

    def process(self, handle, chunk: AudioChunk) -> RecognitionResult:
        texts, self.say = self.say, []
        base = {
            "provider_id": self.info.provider_id,
            "provider_kind": self.info.kind,
            "provider_version": self.info.version,
            "sequence_number": chunk.sequence_number,
            "timings": RecognitionTimings(inference_ms=1.0),
        }
        if not texts:
            return RecognitionResult(status=RecognitionStatus.NO_SPEECH, **base)
        tokens = tuple(Token(text=t, unit_type=UnitType.WORD) for t in texts)
        return RecognitionResult(status=RecognitionStatus.OK, tokens=tokens, **base)


class Rig:
    def __init__(self, engine: Engine) -> None:
        self.clock = Clock()
        self.storage = UserStorageService(
            make_session_factory(engine), retention_days=90, clock=self.clock
        )
        self.provider = Provider()
        self.recitation = RecitationService(
            provider=self.provider,
            limits=RecitationLimits(
                max_chunk_samples=16000,
                max_chunks_per_session=200,
                max_session_age_seconds=7200,
                inactivity_timeout_seconds=600,
                max_concurrent_sessions=8,
                ended_session_retention_seconds=600,
                max_retained_ended_sessions=32,
            ),
            timeout_ms=2000,
            content=get_quran_content_service(),
        )
        self.engine = engine
        self.client = TestClient(app)
        self.seq: dict[str, int] = {}

    # -- helpers --
    def opt_in(self) -> str:
        response = self.client.post(f"{API}/anonymous-clients")
        assert response.status_code == 201, response.text
        return response.json()["token"]

    @staticmethod
    def auth(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def start(self, passage_id: str = FATIHA, **extra) -> str:
        response = self.client.post(SESSIONS, json={"passage_id": passage_id, **extra})
        assert response.status_code == 201, response.text
        sid = response.json()["session_id"]
        self.seq[sid] = 0
        return sid

    def chunk(self, sid: str, words: list[str] | None = None) -> dict:
        self.provider.say = list(words or [])
        seq = self.seq[sid]
        response = self.client.post(
            f"{SESSIONS}/{sid}/audio",
            content=b"\x0b\xb8" * 8000,
            headers={
                "Content-Type": AUDIO_CONTENT_TYPE,
                "X-Sequence-Number": str(seq),
                "X-Stream-Start-Ms": str(seq * 500),
            },
        )
        assert response.status_code == 200, response.text
        self.seq[sid] += 1
        return response.json()

    def recite(self, sid: str, passage_id: str, count: int) -> dict:
        """Say the first ``count`` canonical words, one per chunk, until confirmed."""
        words = [
            w.display_text
            for w in get_quran_content_service().get_assembled_passage(passage_id).words
        ]
        update = {}
        for word in words[:count]:
            update = self.chunk(sid, [word])
        return update

    def save(self, token: str, sid: str, passage_id: str, position: int | None):
        return self.client.post(
            f"{SESSIONS}/{sid}/progress",
            json={"passage_id": passage_id, "last_valid_position": position},
            headers=self.auth(token),
        )

    def count(self, table: str) -> int:
        with self.engine.connect() as c:
            return int(c.execute(text(f"select count(*) from {table}")).scalar())


@pytest.fixture
def rig(clean: Engine) -> Iterator[Rig]:
    r = Rig(clean)
    app.dependency_overrides[get_user_storage] = lambda: r.storage
    app.dependency_overrides[get_recitation_service] = lambda: r.recitation
    yield r
    app.dependency_overrides.pop(get_user_storage, None)
    app.dependency_overrides.pop(get_recitation_service, None)
    r.recitation.shutdown()


def confirmed(rig: Rig, passage_id: str = FATIHA, words: int = 6) -> tuple[str, int, str]:
    """A session whose server-confirmed (POSITION_AVAILABLE) position is known."""
    sid = rig.start(passage_id)
    update = rig.recite(sid, passage_id, words)
    position, word_id = update["last_valid_position"], update["last_valid_word_id"]
    assert position is not None, update
    return sid, position, word_id


# ---------------------------------------------------------------------------
# Migrations and database constraints (PG-M)
# ---------------------------------------------------------------------------


def test_migration_matches_the_models_exactly(engine: Engine) -> None:
    with engine.connect() as c:
        diff = compare_metadata(MigrationContext.configure(c), Base.metadata)
    assert diff == [], diff


def test_migration_downgrade_and_upgrade_round_trip(engine: Engine) -> None:
    config = alembic_config()
    command.downgrade(config, "base")
    assert not set(TABLES) & set(inspect(engine).get_table_names())
    command.upgrade(config, "head")
    assert set(TABLES) <= set(inspect(engine).get_table_names())
    with engine.connect() as c:
        assert c.execute(text("select version_num from alembic_version")).scalar() == "a11_0001"
        assert str(c.execute(text("show server_version")).scalar()).startswith("17.")


def test_tables_hold_only_the_approved_columns(engine: Engine) -> None:
    """D-038 (4, 5): no audio, transcript, Quran text, name, email, IP or raw token column."""
    columns = {
        table: {col["name"] for col in inspect(engine).get_columns(table)} for table in TABLES
    }
    assert columns == {
        "anonymous_clients": {
            "id",
            "token_hash",
            "progress_enabled",
            "created_at",
            "last_activity_at",
        },
        "reading_preferences": {"client_id", "text_size", "contrast", "updated_at"},
        "reading_progress": {
            "client_id",
            "passage_id",
            "last_valid_position",
            "last_valid_word_id",
            "saved_at",
        },
    }


@pytest.mark.parametrize(
    "statement",
    [
        "insert into anonymous_clients (token_hash, progress_enabled, created_at, "
        "last_activity_at) values ('\\x00', true, now(), now())",  # hash not 32 bytes
        "insert into reading_preferences values (1, 'huge', 'standard', now())",
        "insert into reading_preferences values (1, 'medium', 'neon', now())",
        "insert into reading_progress values (1, '1:1-1:7', -1, '1:1:1', now())",
        "insert into reading_progress values (1, 'not-a-passage', 0, '1:1:1', now())",
        "insert into reading_progress values (1, '1:1-1:7', 0, 'word', now())",
        "insert into reading_progress values (999, '1:1-1:7', 0, '1:1:1', now())",  # no client
        "insert into reading_progress values (1, '1:1-1:7', 1, '1:1:2', now())",  # duplicate key
    ],
)
def test_database_constraints_reject_bad_rows(clean: Engine, statement: str) -> None:
    with clean.begin() as c:
        c.execute(
            text(
                "insert into anonymous_clients (token_hash, progress_enabled, created_at, "
                "last_activity_at) values (:h, true, now(), now())"
            ),
            {"h": b"\x01" * 32},
        )
        c.execute(text("insert into reading_progress values (1, '1:1-1:7', 0, '1:1:1', now())"))
    with pytest.raises(IntegrityError), clean.begin() as c:
        c.execute(text(statement))


def test_deleting_a_client_cascades_to_its_rows(rig: Rig) -> None:
    token = rig.opt_in()
    rig.client.put(
        f"{API}/preferences",
        json={"text_size": "large", "contrast": "high"},
        headers=rig.auth(token),
    )
    with rig.engine.begin() as c:
        c.execute(text("delete from anonymous_clients"))
    assert rig.count("reading_preferences") == 0


# ---------------------------------------------------------------------------
# Opt-in and the bearer token (PG-T)
# ---------------------------------------------------------------------------


def test_nothing_is_stored_before_opt_in(rig: Rig) -> None:
    for method, path, body in [
        ("get", f"{API}/preferences", None),
        ("put", f"{API}/preferences", {"text_size": "large", "contrast": "high"}),
        ("get", f"{API}/reading-progress", None),
        ("get", f"{API}/anonymous-clients/me", None),
    ]:
        response = getattr(rig.client, method)(path, **({"json": body} if body else {}))
        assert response.status_code == 401, response.text
        assert response.json()["error_code"] == "ANONYMOUS_TOKEN_INVALID"
        assert response.headers["www-authenticate"] == "Bearer"
    assert all(rig.count(t) == 0 for t in TABLES)


def test_opt_in_returns_a_256_bit_token_and_stores_only_its_hash(rig: Rig) -> None:
    response = rig.client.post(f"{API}/anonymous-clients")
    body = response.json()
    assert response.status_code == 201
    assert body["progress_enabled"] is True and body["retention_days"] == 90
    token = body["token"]
    assert len(token) == 43  # base64url of 32 bytes
    with rig.engine.connect() as c:
        stored = c.execute(text("select token_hash from anonymous_clients")).scalar()
        dump = " ".join(
            str(v) for row in c.execute(text("select * from anonymous_clients")) for v in row
        )
    assert bytes(stored) == hashlib.sha256(token.encode()).digest() == hash_token(token)
    assert token not in dump
    # Never echoed again.
    me = rig.client.get(f"{API}/anonymous-clients/me", headers=rig.auth(token))
    assert me.status_code == 200 and token not in me.text


@pytest.mark.parametrize(
    "header",
    ["", "Bearer", "Bearer short", "Basic abc", "Bearer " + "A" * 43, "Token " + "A" * 43],
)
def test_bad_or_unknown_tokens_get_the_same_401(rig: Rig, header: str) -> None:
    rig.opt_in()
    response = rig.client.get(f"{API}/preferences", headers={"Authorization": header})
    assert response.status_code == 401
    assert response.json() == {
        "error_code": "ANONYMOUS_TOKEN_INVALID",
        "message": response.json()["message"],
    }
    assert "A" * 43 not in response.text


def test_two_clients_cannot_see_each_others_data(rig: Rig) -> None:
    a, b = rig.opt_in(), rig.opt_in()
    rig.client.put(
        f"{API}/preferences", json={"text_size": "x-large", "contrast": "high"}, headers=rig.auth(a)
    )
    sid, pos, _ = confirmed(rig)
    assert rig.save(a, sid, FATIHA, pos).status_code == 200
    prefs_b = rig.client.get(f"{API}/preferences", headers=rig.auth(b)).json()
    assert prefs_b == {"text_size": "medium", "contrast": "standard", "stored": False}
    assert rig.client.get(f"{API}/reading-progress", headers=rig.auth(b)).json()["items"] == []
    rig.client.delete(f"{API}/anonymous-clients/me", headers=rig.auth(b))
    assert len(rig.client.get(f"{API}/reading-progress", headers=rig.auth(a)).json()["items"]) == 1


# ---------------------------------------------------------------------------
# Preferences (PG-P)
# ---------------------------------------------------------------------------


def test_preferences_default_save_and_load(rig: Rig) -> None:
    token = rig.opt_in()
    path = f"{API}/preferences"
    assert rig.client.get(path, headers=rig.auth(token)).json() == {
        "text_size": "medium",
        "contrast": "standard",
        "stored": False,
    }
    saved = rig.client.put(
        path, json={"text_size": "large", "contrast": "high"}, headers=rig.auth(token)
    )
    assert saved.status_code == 200 and saved.json()["stored"] is True
    again = rig.client.put(
        path, json={"text_size": "small", "contrast": "standard"}, headers=rig.auth(token)
    )
    assert again.status_code == 200
    assert rig.client.get(path, headers=rig.auth(token)).json() == {
        "text_size": "small",
        "contrast": "standard",
        "stored": True,
    }
    assert rig.count("reading_preferences") == 1


@pytest.mark.parametrize(
    "body",
    [
        {"text_size": "huge", "contrast": "standard"},
        {"text_size": "large", "contrast": "neon"},
        {"text_size": "large"},
        {"text_size": "large", "contrast": "high", "font": "x"},  # unknown setting
        {"text_size": 3, "contrast": "high"},
    ],
)
def test_invalid_preferences_are_422_and_change_nothing(rig: Rig, body: dict) -> None:
    token = rig.opt_in()
    response = rig.client.put(f"{API}/preferences", json=body, headers=rig.auth(token))
    assert response.status_code == 422 and response.json()["error_code"] == "VALIDATION_ERROR"
    assert rig.count("reading_preferences") == 0


# ---------------------------------------------------------------------------
# Progress: only server-confirmed positions (PG-R)
# ---------------------------------------------------------------------------


def test_a_confirmed_position_is_saved_with_the_servers_word_id(rig: Rig) -> None:
    token = rig.opt_in()
    sid, pos, word_id = confirmed(rig)
    response = rig.save(token, sid, FATIHA, pos)
    assert response.status_code == 200, response.text
    item = response.json()
    assert item["passage_id"] == FATIHA and item["last_valid_position"] == pos
    assert item["last_valid_word_id"] == word_id
    listing = rig.client.get(f"{API}/reading-progress", headers=rig.auth(token)).json()
    assert listing["progress_enabled"] is True and listing["items"] == [item]


def test_unconfirmed_or_mismatched_positions_are_never_saved(rig: Rig) -> None:
    token = rig.opt_in()
    # A session with no confirmed position yet (only silence and a non-Quran word).
    sid = rig.start()
    rig.chunk(sid)
    update = rig.chunk(sid, ["كتاب"])
    assert update["status"] != "POSITION_AVAILABLE" and update["last_valid_position"] is None
    for position in (0, 3):
        response = rig.save(token, sid, FATIHA, position)
        assert response.status_code == 422
        assert response.json()["error_code"] == "POSITION_NOT_VALIDATED"
    # A confirmed session, but the client names another position or passage.
    sid2, pos, _ = confirmed(rig)
    assert rig.save(token, sid2, FATIHA, pos + 1).status_code == 422
    assert rig.save(token, sid2, SURAH_112, pos).status_code == 422
    assert rig.count("reading_progress") == 0


def test_an_uncertain_answer_does_not_change_what_can_be_saved(rig: Rig) -> None:
    token = rig.opt_in()
    sid, pos, word_id = confirmed(rig)
    update = rig.chunk(sid, ["كتاب", "قلم"])  # not Quran words: no new confirmation
    assert update["status"] != "POSITION_AVAILABLE"
    assert update["last_valid_position"] == pos
    assert rig.save(token, sid, FATIHA, pos).json()["last_valid_word_id"] == word_id


def test_a_seeded_resume_position_alone_cannot_be_saved(rig: Rig) -> None:
    token = rig.opt_in()
    sid = rig.start(FATIHA, resume_from_position=10)
    response = rig.save(token, sid, FATIHA, 10)
    assert response.status_code == 422 and response.json()["error_code"] == "POSITION_NOT_VALIDATED"
    assert rig.count("reading_progress") == 0


def test_unknown_session_is_404_and_saves_nothing(rig: Rig) -> None:
    token = rig.opt_in()
    response = rig.save(token, "00000000-0000-4000-8000-000000000000", FATIHA, 0)
    assert response.status_code == 404 and response.json()["error_code"] == "SESSION_NOT_FOUND"
    assert rig.count("reading_progress") == 0


def test_invalid_token_is_checked_before_the_session(rig: Rig) -> None:
    sid, pos, _ = confirmed(rig)
    response = rig.client.post(
        f"{SESSIONS}/{sid}/progress", json={"passage_id": FATIHA, "last_valid_position": pos}
    )
    assert response.status_code == 401
    unknown = rig.client.post(
        f"{SESSIONS}/00000000-0000-4000-8000-000000000000/progress",
        json={"passage_id": FATIHA, "last_valid_position": pos},
    )
    assert unknown.status_code == 401  # same answer: nothing learned about sessions


def test_passages_keep_separate_rows_and_one_row_each(rig: Rig) -> None:
    token = rig.opt_in()
    sid1, p1, _ = confirmed(rig, FATIHA, 4)
    sid2, p2, w2 = confirmed(rig, SURAH_112, 3)
    assert rig.save(token, sid1, FATIHA, p1).status_code == 200
    assert rig.save(token, sid2, SURAH_112, p2).status_code == 200
    rig.clock.advance(minutes=5)
    sid3, p3, w3 = confirmed(rig, FATIHA, 8)
    assert rig.save(token, sid3, FATIHA, p3).status_code == 200
    items = {
        i["passage_id"]: i
        for i in rig.client.get(f"{API}/reading-progress", headers=rig.auth(token)).json()["items"]
    }
    assert set(items) == {FATIHA, SURAH_112}
    assert items[FATIHA]["last_valid_position"] == p3 and items[FATIHA]["last_valid_word_id"] == w3
    assert items[SURAH_112]["last_valid_word_id"] == w2  # not mixed with Al-Fatiha
    assert rig.count("reading_progress") == 2


def test_saving_works_after_the_session_ended(rig: Rig) -> None:
    token = rig.opt_in()
    sid, pos, _ = confirmed(rig)
    assert rig.client.post(f"{SESSIONS}/{sid}/end").status_code == 200
    assert rig.save(token, sid, FATIHA, pos).status_code == 200


# ---------------------------------------------------------------------------
# Turning off, deleting, and the invalidated token (PG-D)
# ---------------------------------------------------------------------------


def test_turning_saving_off_keeps_data_and_refuses_new_saves(rig: Rig) -> None:
    token = rig.opt_in()
    sid, pos, _ = confirmed(rig)
    assert rig.save(token, sid, FATIHA, pos).status_code == 200
    off = rig.client.patch(
        f"{API}/anonymous-clients/me", json={"progress_enabled": False}, headers=rig.auth(token)
    )
    assert off.status_code == 200 and off.json()["progress_enabled"] is False
    refused = rig.save(token, sid, FATIHA, pos)
    assert refused.status_code == 409 and refused.json()["error_code"] == "PROGRESS_DISABLED"
    listing = rig.client.get(f"{API}/reading-progress", headers=rig.auth(token)).json()
    assert listing["progress_enabled"] is False and len(listing["items"]) == 1  # kept
    rig.client.patch(
        f"{API}/anonymous-clients/me", json={"progress_enabled": True}, headers=rig.auth(token)
    )
    assert rig.save(token, sid, FATIHA, pos).status_code == 200


def test_delete_progress_only_keeps_preferences_and_token(rig: Rig) -> None:
    token = rig.opt_in()
    rig.client.put(
        f"{API}/preferences",
        json={"text_size": "large", "contrast": "high"},
        headers=rig.auth(token),
    )
    sid, pos, _ = confirmed(rig)
    rig.save(token, sid, FATIHA, pos)
    response = rig.client.delete(f"{API}/reading-progress", headers=rig.auth(token))
    assert response.json() == {"deleted_count": 1}
    assert rig.count("reading_progress") == 0 and rig.count("reading_preferences") == 1
    assert rig.client.get(f"{API}/preferences", headers=rig.auth(token)).status_code == 200


def test_delete_everything_and_the_old_token_cannot_access_or_recreate(rig: Rig) -> None:
    token = rig.opt_in()
    other = rig.opt_in()
    rig.client.put(
        f"{API}/preferences",
        json={"text_size": "large", "contrast": "high"},
        headers=rig.auth(token),
    )
    sid, pos, _ = confirmed(rig)
    rig.save(token, sid, FATIHA, pos)
    gone = rig.client.delete(f"{API}/anonymous-clients/me", headers=rig.auth(token))
    assert gone.status_code == 200 and gone.json() == {"deleted": True}
    assert rig.count("anonymous_clients") == 1  # only the other browser remains
    assert rig.count("reading_preferences") == 0 and rig.count("reading_progress") == 0
    attempts = [
        rig.client.get(f"{API}/preferences", headers=rig.auth(token)),
        rig.client.put(
            f"{API}/preferences",
            json={"text_size": "small", "contrast": "high"},
            headers=rig.auth(token),
        ),
        rig.client.get(f"{API}/reading-progress", headers=rig.auth(token)),
        rig.client.delete(f"{API}/reading-progress", headers=rig.auth(token)),
        rig.client.get(f"{API}/anonymous-clients/me", headers=rig.auth(token)),
        rig.client.patch(
            f"{API}/anonymous-clients/me", json={"progress_enabled": True}, headers=rig.auth(token)
        ),
        rig.client.delete(f"{API}/anonymous-clients/me", headers=rig.auth(token)),
        rig.save(token, sid, FATIHA, pos),
    ]
    assert [r.status_code for r in attempts] == [401] * len(attempts)
    assert rig.count("anonymous_clients") == 1
    assert rig.count("reading_preferences") == 0 and rig.count("reading_progress") == 0
    with rig.engine.connect() as c:
        hashes = [
            bytes(h) for h in c.execute(text("select token_hash from anonymous_clients")).scalars()
        ]
    assert hash_token(token) not in hashes and hash_token(other) in hashes


def test_a_failed_transaction_rolls_back_completely(rig: Rig) -> None:
    """A delete that fails part-way leaves every row and the activity time unchanged."""
    from sqlalchemy import delete as sql_delete

    from backend.app.db.models import ReadingProgress

    token = rig.opt_in()
    sid, pos, _ = confirmed(rig)
    rig.save(token, sid, FATIHA, pos)
    with rig.engine.connect() as c:
        before = c.execute(text("select last_activity_at from anonymous_clients")).scalar()
    rig.clock.advance(hours=1)

    def fails_halfway(db, client, now):
        db.execute(sql_delete(ReadingProgress).where(ReadingProgress.client_id == client.id))
        raise RuntimeError("simulated failure after the first delete")

    with pytest.raises(RuntimeError):
        rig.storage._authenticated(token, fails_halfway)
    assert rig.count("reading_progress") == 1
    with rig.engine.connect() as c:
        after = c.execute(text("select last_activity_at from anonymous_clients")).scalar()
    assert after == before


# ---------------------------------------------------------------------------
# 90-day retention (PG-E)
# ---------------------------------------------------------------------------


def test_activity_refreshes_retention_and_90_days_idle_deletes(rig: Rig) -> None:
    token = rig.opt_in()
    rig.client.put(
        f"{API}/preferences",
        json={"text_size": "large", "contrast": "high"},
        headers=rig.auth(token),
    )
    rig.clock.advance(days=89, hours=23)
    assert rig.client.get(f"{API}/preferences", headers=rig.auth(token)).status_code == 200
    rig.clock.advance(days=89)  # 89 days after that activity: still kept
    assert rig.client.get(f"{API}/preferences", headers=rig.auth(token)).status_code == 200
    rig.clock.advance(days=90)  # 90 days without activity
    response = rig.client.get(f"{API}/preferences", headers=rig.auth(token))
    assert response.status_code == 401
    assert all(rig.count(t) == 0 for t in TABLES)  # deleted on that request


def test_periodic_cleanup_deletes_only_clients_idle_90_days(rig: Rig) -> None:
    idle, active = rig.opt_in(), rig.opt_in()
    sid, pos, _ = confirmed(rig)
    rig.save(idle, sid, FATIHA, pos)
    rig.clock.advance(days=60)
    rig.client.get(f"{API}/anonymous-clients/me", headers=rig.auth(active))
    rig.clock.advance(days=30)  # idle: 90 days; active: 30 days
    assert rig.storage.purge_expired() == 1
    assert rig.count("anonymous_clients") == 1 and rig.count("reading_progress") == 0
    assert (
        rig.client.get(f"{API}/anonymous-clients/me", headers=rig.auth(active)).status_code == 200
    )


def test_cleanup_task_runs_on_a_timer(rig: Rig) -> None:
    rig.opt_in()
    rig.clock.advance(days=91)

    async def run_briefly() -> None:
        task = asyncio.create_task(purge_periodically(rig.storage, 0.01))
        for _ in range(300):
            await asyncio.sleep(0.01)
            if rig.count("anonymous_clients") == 0:
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_briefly())
    assert rig.count("anonymous_clients") == 0


# ---------------------------------------------------------------------------
# Privacy (PG-X)
# ---------------------------------------------------------------------------


def test_no_token_audio_or_quran_text_in_logs_or_database(rig: Rig, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    token = rig.opt_in()
    rig.client.put(
        f"{API}/preferences",
        json={"text_size": "large", "contrast": "high"},
        headers=rig.auth(token),
    )
    sid, pos, _ = confirmed(rig)
    rig.save(token, sid, FATIHA, pos)
    rig.client.get(f"{API}/preferences", headers={"Authorization": "Bearer " + token[:-1] + "x"})
    assert token not in caplog.text and "noor_dev_password" not in caplog.text
    words = {
        w.display_text for w in get_quran_content_service().get_assembled_passage(FATIHA).words
    }
    with rig.engine.connect() as c:
        cells = [
            str(v)
            for table in TABLES
            for row in c.execute(text(f"select * from {table}"))
            for v in row
        ]
    blob = " ".join(cells)
    assert token not in blob
    assert not any(w in blob for w in words)  # only stable IDs, never Quran text
