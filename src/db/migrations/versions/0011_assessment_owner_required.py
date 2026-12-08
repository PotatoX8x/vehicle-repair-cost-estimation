"""Every assessment has an owner

Assessments made before accounts existed have none, and no one can open them.
They are deleted here with their photos and estimates; their photo files stay
in storage, since a migration cannot reach it. Delete them with their files
first (``src.retention.delete_assessments``) to leave none behind.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | Sequence[str] | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("DELETE FROM assessments WHERE owner_id IS NULL")
    op.alter_column("assessments", "owner_id", existing_type=sa.Uuid(), nullable=False)


def downgrade() -> None:
    op.alter_column("assessments", "owner_id", existing_type=sa.Uuid(), nullable=True)
