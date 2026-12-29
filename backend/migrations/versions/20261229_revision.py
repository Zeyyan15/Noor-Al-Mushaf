"""Opt-in revision cards."""
from alembic import op
import sqlalchemy as sa

revision = "study_0002"
down_revision = "a11_0001"


def upgrade():
    op.create_table(
        "revisions",
        sa.Column("client_id", sa.BigInteger(), sa.ForeignKey("anonymous_clients.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("ayah", sa.String(8), primary_key=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("streak", sa.Integer(), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("next_review", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade():
    op.drop_table("revisions")
