"""A11 storage tables: opt-in client, preferences, progress (D-038, D-039).

Revision ID: a11_0001
Revises:
Create Date: 2026-12-25
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a11_0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "anonymous_clients",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("token_hash", sa.LargeBinary(), nullable=False),
        sa.Column("progress_enabled", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_activity_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "octet_length(token_hash) = 32", name=op.f("ck_anonymous_clients_token_hash_length")
        ),
        sa.CheckConstraint(
            "last_activity_at >= created_at",
            name=op.f("ck_anonymous_clients_activity_after_creation"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_anonymous_clients")),
        sa.UniqueConstraint("token_hash", name=op.f("uq_anonymous_clients_token_hash")),
    )
    op.create_index(
        "ix_anonymous_clients_last_activity_at", "anonymous_clients", ["last_activity_at"]
    )
    op.create_table(
        "reading_preferences",
        sa.Column("client_id", sa.BigInteger(), nullable=False),
        sa.Column("text_size", sa.String(length=16), nullable=False),
        sa.Column("contrast", sa.String(length=16), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "text_size IN ('small', 'medium', 'large', 'x-large')",
            name=op.f("ck_reading_preferences_text_size_allowed"),
        ),
        sa.CheckConstraint(
            "contrast IN ('standard', 'high')", name=op.f("ck_reading_preferences_contrast_allowed")
        ),
        sa.ForeignKeyConstraint(
            ["client_id"],
            ["anonymous_clients.id"],
            name=op.f("fk_reading_preferences_client_id_anonymous_clients"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("client_id", name=op.f("pk_reading_preferences")),
    )
    op.create_table(
        "reading_progress",
        sa.Column("client_id", sa.BigInteger(), nullable=False),
        sa.Column("passage_id", sa.String(length=16), nullable=False),
        sa.Column("last_valid_position", sa.Integer(), nullable=False),
        sa.Column("last_valid_word_id", sa.String(length=16), nullable=False),
        sa.Column("saved_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "last_valid_position >= 0", name=op.f("ck_reading_progress_position_non_negative")
        ),
        sa.CheckConstraint(
            "passage_id ~ '^[0-9]{1,3}:[0-9]{1,3}-[0-9]{1,3}:[0-9]{1,3}$'",
            name=op.f("ck_reading_progress_passage_id_format"),
        ),
        sa.CheckConstraint(
            "last_valid_word_id ~ '^[0-9]{1,3}:[0-9]{1,3}:[0-9]{1,3}$'",
            name=op.f("ck_reading_progress_word_id_format"),
        ),
        sa.ForeignKeyConstraint(
            ["client_id"],
            ["anonymous_clients.id"],
            name=op.f("fk_reading_progress_client_id_anonymous_clients"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("client_id", "passage_id", name=op.f("pk_reading_progress")),
    )


def downgrade() -> None:
    op.drop_table("reading_progress")
    op.drop_table("reading_preferences")
    op.drop_index("ix_anonymous_clients_last_activity_at", table_name="anonymous_clients")
    op.drop_table("anonymous_clients")
