"""Accounts: users, their sign-in sessions and the owner of each assessment.

The cost estimate's copy in ``assessments.results`` is dropped: the
``cost_estimates`` rows are its only store.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | Sequence[str] | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("users_pkey")),
        sa.UniqueConstraint("email", name=op.f("users_email_key")),
    )
    op.create_table(
        "user_sessions",
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("user_sessions_user_id_fkey"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("token_hash", name=op.f("user_sessions_pkey")),
    )
    op.create_index(op.f("ix_user_sessions_expires_at"), "user_sessions", ["expires_at"])
    op.create_index(op.f("ix_user_sessions_user_id"), "user_sessions", ["user_id"])

    op.add_column("assessments", sa.Column("owner_id", sa.Uuid(), nullable=True))
    op.create_index(op.f("ix_assessments_owner_id"), "assessments", ["owner_id"])
    op.create_foreign_key(
        op.f("assessments_owner_id_fkey"),
        "assessments",
        "users",
        ["owner_id"],
        ["id"],
        ondelete="CASCADE",
    )

    op.execute("UPDATE assessments SET results = results - 'cost'")


def downgrade() -> None:
    # The cost JSON is not restored; the API before 0007 reads it, so old
    # assessments show no cost after a downgrade
    op.drop_constraint(op.f("assessments_owner_id_fkey"), "assessments", type_="foreignkey")
    op.drop_index(op.f("ix_assessments_owner_id"), table_name="assessments")
    op.drop_column("assessments", "owner_id")
    op.drop_index(op.f("ix_user_sessions_user_id"), table_name="user_sessions")
    op.drop_index(op.f("ix_user_sessions_expires_at"), table_name="user_sessions")
    op.drop_table("user_sessions")
    op.drop_table("users")
