"""A11 storage service: opt-in reading progress and display preferences (D-038, D-039).

Rules enforced here:

* A client exists only after explicit opt-in (``opt_in``). The server makes a
  random 256-bit token, returns it once, and stores only ``sha256(token)``.
* The token is a bearer credential. It is never logged, never put in an error
  message, and is checked by hash lookup. A missing, malformed, unknown,
  deleted or expired token is ``ANONYMOUS_TOKEN_INVALID`` (401): the same answer
  in every case, so nothing is revealed about why.
* Every successful authenticated request is qualifying activity and refreshes
  ``last_activity_at``. A client inactive for ``retention_days`` is deleted with
  all its data, by ``purge_expired`` on a timer and also on its next request.
* Deleting a client removes its progress, preferences and token hash in one
  transaction. A deleted token cannot access or recreate data, because only
  ``opt_in`` creates clients, and it always makes a new random token.
* Database failures become ``STORAGE_UNAVAILABLE`` (503), logged by exception
  type name only (no URL, password, token or SQL parameters).

All SQL goes through SQLAlchemy with bound parameters.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TypeVar

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.db.models import (
    Revision,
    CONTRASTS,
    DEFAULT_CONTRAST,
    DEFAULT_TEXT_SIZE,
    TEXT_SIZES,
    AnonymousClient,
    ReadingPreferences,
    ReadingProgress,
)
from ml.tracking.vocabulary import ErrorCode

logger = logging.getLogger(__name__)

TOKEN_BYTES = 32  # 256 bits (D-038)
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")  # base64url of 32 bytes, unpadded

TOKEN_INVALID_MESSAGE = (
    "Saved data is not available for this browser. It may have been deleted or expired. "
    "Turn on saving again to start fresh."
)
PROGRESS_DISABLED_MESSAGE = "Saving where you stopped is turned off for this browser."
STORAGE_UNAVAILABLE_MESSAGE = "Saved settings are not available right now. Please try again later."

T = TypeVar("T")


class StorageError(Exception):
    """A contract error for an A11 storage endpoint (rendered as ``ErrorBody``)."""

    def __init__(
        self, error_code: ErrorCode, message: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(error_code.value)  # never the token or database details
        self.error_code = error_code
        self.message = message
        self.headers = headers


def token_invalid() -> StorageError:
    return StorageError(
        ErrorCode.ANONYMOUS_TOKEN_INVALID,
        TOKEN_INVALID_MESSAGE,
        headers={"WWW-Authenticate": "Bearer"},
    )


def hash_token(token: str) -> bytes:
    """SHA-256 of the token. The token has 256 random bits, so a fast hash is enough."""
    return hashlib.sha256(token.encode("ascii")).digest()


def new_token() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(TOKEN_BYTES)).rstrip(b"=").decode("ascii")


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class ClientState:
    progress_enabled: bool
    created_at: datetime
    last_activity_at: datetime


@dataclass(frozen=True, slots=True)
class Preferences:
    text_size: str
    contrast: str
    stored: bool  # False: defaults, nothing saved yet


@dataclass(frozen=True, slots=True)
class ProgressItem:
    passage_id: str
    last_valid_position: int
    last_valid_word_id: str
    saved_at: datetime


def as_utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def upsert(db: Session, table):
    return (sqlite_insert if db.get_bind().dialect.name == "sqlite" else insert)(table)


class UserStorageService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        retention_days: int = 90,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if retention_days <= 0:
            raise ValueError("retention_days must be positive")
        self._sessions = session_factory
        self.retention = timedelta(days=retention_days)
        self.retention_days = retention_days
        self.clock = clock

    # -- plumbing ----------------------------------------------------------------------

    def _guard(self, work: Callable[[], T]) -> T:
        try:
            return work()
        except StorageError:
            raise
        except SQLAlchemyError as exc:
            logger.warning("Storage unavailable: %s", type(exc).__name__)
            raise StorageError(ErrorCode.STORAGE_UNAVAILABLE, STORAGE_UNAVAILABLE_MESSAGE) from None

    def _authenticated(
        self, token: str | None, work: Callable[[Session, AnonymousClient, datetime], T]
    ) -> T:
        """Run ``work`` in one transaction for a valid, unexpired client."""
        if not token or not _TOKEN_RE.match(token):
            raise token_invalid()
        digest = hash_token(token)

        def run() -> T:
            now = self.clock()
            invalid = False
            result: T | None = None
            with self._sessions() as db, db.begin():
                client = db.scalars(
                    select(AnonymousClient)
                    .where(AnonymousClient.token_hash == digest)
                    .with_for_update()
                ).one_or_none()
                if client is None:
                    invalid = True
                elif now - as_utc(client.last_activity_at) >= self.retention:
                    db.delete(client)  # expired: removed now, not only by the sweep
                    invalid = True
                else:
                    client.last_activity_at = now  # qualifying activity (D-038 rule 7)
                    result = work(db, client, now)
            if invalid:
                raise token_invalid()
            return result  # type: ignore[return-value]

        return self._guard(run)

    # -- clients -----------------------------------------------------------------------

    def opt_in(self) -> tuple[str, ClientState]:
        """Explicit opt-in: create a client and return its token (shown once)."""

        def run() -> tuple[str, ClientState]:
            now = self.clock()
            token = new_token()
            with self._sessions() as db, db.begin():
                db.add(
                    AnonymousClient(
                        token_hash=hash_token(token),
                        progress_enabled=True,
                        created_at=now,
                        last_activity_at=now,
                    )
                )
            return token, ClientState(True, now, now)

        return self._guard(run)

    def client_state(self, token: str | None) -> ClientState:
        return self._authenticated(
            token,
            lambda db, c, now: ClientState(c.progress_enabled, as_utc(c.created_at), as_utc(c.last_activity_at)),
        )

    def set_progress_enabled(self, token: str | None, enabled: bool) -> ClientState:
        """Turn saving on or off. Existing data is kept (D-038 rule 9)."""

        def work(db: Session, client: AnonymousClient, now: datetime) -> ClientState:
            client.progress_enabled = enabled
            return ClientState(enabled, as_utc(client.created_at), as_utc(client.last_activity_at))

        return self._authenticated(token, work)

    def delete_client(self, token: str | None) -> None:
        """Turn off and delete: progress, preferences and the token hash, atomically."""

        def work(db: Session, client: AnonymousClient, now: datetime) -> None:
            # Explicit deletes (the foreign keys also cascade) in the same transaction.
            db.execute(delete(ReadingProgress).where(ReadingProgress.client_id == client.id))
            db.execute(delete(ReadingPreferences).where(ReadingPreferences.client_id == client.id))
            db.execute(delete(AnonymousClient).where(AnonymousClient.id == client.id))

        self._authenticated(token, work)

    def purge_expired(self) -> int:
        """Delete every client inactive for the retention period (with all its data)."""

        def run() -> int:
            cutoff = self.clock() - self.retention
            with self._sessions() as db, db.begin():
                result = db.execute(
                    delete(AnonymousClient).where(AnonymousClient.last_activity_at <= cutoff)
                )
                return int(result.rowcount or 0)

        return self._guard(run)

    # -- preferences -------------------------------------------------------------------

    def get_preferences(self, token: str | None) -> Preferences:
        def work(db: Session, client: AnonymousClient, now: datetime) -> Preferences:
            row = db.get(ReadingPreferences, client.id)
            if row is None:
                return Preferences(DEFAULT_TEXT_SIZE, DEFAULT_CONTRAST, stored=False)
            return Preferences(row.text_size, row.contrast, stored=True)

        return self._authenticated(token, work)

    def put_preferences(self, token: str | None, text_size: str, contrast: str) -> Preferences:
        if text_size not in TEXT_SIZES or contrast not in CONTRASTS:
            raise StorageError(ErrorCode.VALIDATION_ERROR, "The request is not valid")

        def work(db: Session, client: AnonymousClient, now: datetime) -> Preferences:
            stmt = upsert(db, ReadingPreferences).values(
                client_id=client.id, text_size=text_size, contrast=contrast, updated_at=now
            )
            db.execute(
                stmt.on_conflict_do_update(
                    index_elements=[ReadingPreferences.client_id],
                    set_={"text_size": text_size, "contrast": contrast, "updated_at": now},
                )
            )
            return Preferences(text_size, contrast, stored=True)

        return self._authenticated(token, work)

    # -- progress ----------------------------------------------------------------------

    def list_progress(self, token: str | None) -> tuple[bool, list[ProgressItem]]:
        def work(
            db: Session, client: AnonymousClient, now: datetime
        ) -> tuple[bool, list[ProgressItem]]:
            rows = db.scalars(
                select(ReadingProgress)
                .where(ReadingProgress.client_id == client.id)
                .order_by(ReadingProgress.saved_at.desc(), ReadingProgress.passage_id)
            ).all()
            items = [
                ProgressItem(r.passage_id, r.last_valid_position, r.last_valid_word_id, as_utc(r.saved_at))
                for r in rows
            ]
            return client.progress_enabled, items

        return self._authenticated(token, work)

    def delete_progress(self, token: str | None) -> int:
        """Delete saved positions only; preferences and the token stay."""

        def work(db: Session, client: AnonymousClient, now: datetime) -> int:
            result = db.execute(
                delete(ReadingProgress).where(ReadingProgress.client_id == client.id)
            )
            return int(result.rowcount or 0)

        return self._authenticated(token, work)

    def save_progress(
        self, token: str | None, passage_id: str, position: int, word_id: str
    ) -> ProgressItem:
        """Upsert the one row for this passage. The caller has checked the position is
        the session's own server-confirmed position (D-038 rule 6)."""

        def work(db: Session, client: AnonymousClient, now: datetime) -> ProgressItem:
            if not client.progress_enabled:
                raise StorageError(ErrorCode.PROGRESS_DISABLED, PROGRESS_DISABLED_MESSAGE)
            values = {
                "last_valid_position": position,
                "last_valid_word_id": word_id,
                "saved_at": now,
            }
            stmt = upsert(db, ReadingProgress).values(
                client_id=client.id, passage_id=passage_id, **values
            )
            db.execute(
                stmt.on_conflict_do_update(
                    index_elements=[ReadingProgress.client_id, ReadingProgress.passage_id],
                    set_=values,
                )
            )
            return ProgressItem(passage_id, position, word_id, now)

        return self._authenticated(token, work)

    def revision_queue(self, token: str | None, ayah: str | None = None, action: str = "list"):
        """Update one learner's revision card and return their queue, due first."""
        def work(db: Session, client: AnonymousClient, now: datetime):
            if ayah is not None:
                if not client.progress_enabled and action != "remove":
                    raise StorageError(ErrorCode.PROGRESS_DISABLED, PROGRESS_DISABLED_MESSAGE)
                row = db.get(Revision, (client.id, ayah))
                if action == "remove":
                    if row:
                        db.delete(row)
                else:
                    if not row:
                        row = Revision(client_id=client.id, ayah=ayah, attempts=0, streak=0,
                                       reviewed_at=now, next_review=now)
                        db.add(row)
                    if action in ("again", "recalled"):
                        row.attempts += 1
                        row.reviewed_at = now
                        row.streak = row.streak + 1 if action == "recalled" else 0
                        days = (0, 1, 3, 7, 14, 30)[min(row.streak, 5)]
                        row.next_review = now + timedelta(days=days)
                db.flush()
            rows = db.scalars(select(Revision).where(Revision.client_id == client.id)
                              .order_by(Revision.next_review, Revision.ayah))
            return [dict(ayah=r.ayah, attempts=r.attempts, streak=r.streak,
                         reviewed_at=as_utc(r.reviewed_at), next_review=as_utc(r.next_review))
                    for r in rows]
        return self._authenticated(token, work)
