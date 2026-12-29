"""A11 database tables (D-038, D-039). PostgreSQL 17; migrations in backend/migrations.

Only the data approved in D-038 is modelled:

* ``anonymous_clients``: the SHA-256 hash of an opt-in bearer token, the
  progress on/off switch and the timestamps needed for 90-day retention. The
  token itself, names, emails, IP addresses and device data are never stored.
* ``reading_preferences``: text size and contrast, one row per client.
* ``reading_progress``: at most one row per client and passage: passage ID,
  last server-confirmed word ID and position, and when it was saved. No Quran
  text, audio, transcripts or recognition output.

Children are removed with their client (``ON DELETE CASCADE``), so deleting a
client removes all of its data in one statement.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

TEXT_SIZES: tuple[str, ...] = ("small", "medium", "large", "x-large")
CONTRASTS: tuple[str, ...] = ("standard", "high")
DEFAULT_TEXT_SIZE = "medium"
DEFAULT_CONTRAST = "standard"

TOKEN_HASH_BYTES = 32  # SHA-256
PASSAGE_ID_REGEX = r"^[0-9]{1,3}:[0-9]{1,3}-[0-9]{1,3}:[0-9]{1,3}$"
WORD_ID_REGEX = r"^[0-9]{1,3}:[0-9]{1,3}:[0-9]{1,3}$"

NAMING = {
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)


class AnonymousClient(Base):
    __tablename__ = "anonymous_clients"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), Identity(always=True), primary_key=True)
    token_hash: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, unique=True)
    progress_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_activity_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint(f"octet_length(token_hash) = {TOKEN_HASH_BYTES}", name="token_hash_length"),
        CheckConstraint("last_activity_at >= created_at", name="activity_after_creation"),
        # The retention sweep deletes by inactivity: keep that query indexed.
        Index("ix_anonymous_clients_last_activity_at", "last_activity_at"),
    )


class ReadingPreferences(Base):
    __tablename__ = "reading_preferences"

    client_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("anonymous_clients.id", ondelete="CASCADE"),
        primary_key=True,
    )
    text_size: Mapped[str] = mapped_column(String(16), nullable=False)
    contrast: Mapped[str] = mapped_column(String(16), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint(_in("text_size", TEXT_SIZES), name="text_size_allowed"),
        CheckConstraint(_in("contrast", CONTRASTS), name="contrast_allowed"),
    )


class ReadingProgress(Base):
    __tablename__ = "reading_progress"

    client_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("anonymous_clients.id", ondelete="CASCADE"),
        primary_key=True,
    )
    passage_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    last_valid_position: Mapped[int] = mapped_column(Integer, nullable=False)
    last_valid_word_id: Mapped[str] = mapped_column(String(16), nullable=False)
    saved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint("last_valid_position >= 0", name="position_non_negative"),
        CheckConstraint(f"passage_id ~ '{PASSAGE_ID_REGEX}'", name="passage_id_format").ddl_if(dialect="postgresql"),
        CheckConstraint(f"passage_id REGEXP '{PASSAGE_ID_REGEX}'", name="passage_id_sqlite").ddl_if(dialect="sqlite"),
        CheckConstraint(f"last_valid_word_id ~ '{WORD_ID_REGEX}'", name="word_id_format").ddl_if(dialect="postgresql"),
        CheckConstraint(f"last_valid_word_id REGEXP '{WORD_ID_REGEX}'", name="word_id_sqlite").ddl_if(dialect="sqlite"),
    )


class Revision(Base):
    """Self-reported recall, kept separate from ASR observations."""
    __tablename__ = "revisions"
    client_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("anonymous_clients.id", ondelete="CASCADE"), primary_key=True
    )
    ayah: Mapped[str] = mapped_column(String(8), primary_key=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False)
    streak: Mapped[int] = mapped_column(Integer, nullable=False)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    next_review: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
