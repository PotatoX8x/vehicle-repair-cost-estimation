"""Wider repair ratio, for lots whose retail value is small next to the repair

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "cost_estimates",
        "repair_ratio",
        existing_type=sa.Numeric(precision=8, scale=4),
        type_=sa.Numeric(precision=12, scale=4),
    )


def downgrade() -> None:
    """Ratios too large for the narrower column are cleared."""
    op.execute("UPDATE cost_estimates SET repair_ratio = NULL WHERE repair_ratio >= 10000")
    op.alter_column(
        "cost_estimates",
        "repair_ratio",
        existing_type=sa.Numeric(precision=12, scale=4),
        type_=sa.Numeric(precision=8, scale=4),
    )
