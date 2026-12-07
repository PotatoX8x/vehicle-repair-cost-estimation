"""Rules the recommendation relies on: titles, registration, customs, warnings

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-05
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "advice_rules",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("code", sa.String(length=64), nullable=False),
        sa.Column("country", sa.String(length=2), nullable=False),
        sa.Column("topic", sa.String(length=16), nullable=False),
        sa.Column("condition", sa.String(length=32), nullable=True),
        sa.Column("value", sa.String(length=200), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("source_title", sa.String(length=200), nullable=False),
        sa.Column("source_url", sa.String(length=500), nullable=False),
        sa.Column("verified_on", sa.Date(), nullable=False),
        sa.CheckConstraint(
            "condition IN ('damage', 'airbags_deployed', 'run_and_drive', 'keys_present', "
            "'title_type', 'odometer_status')",
            name=op.f("advice_rules_condition_check"),
        ),
        sa.CheckConstraint(
            "topic IN ('title', 'registration', 'customs', 'warning')",
            name=op.f("advice_rules_topic_check"),
        ),
        sa.CheckConstraint(
            "(condition IS NULL) = (value IS NULL)", name=op.f("advice_rules_condition_value_check")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("advice_rules_pkey")),
        sa.UniqueConstraint("code", name=op.f("advice_rules_code_key")),
    )
    op.create_index(op.f("ix_advice_rules_country"), "advice_rules", ["country"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_advice_rules_country"), table_name="advice_rules")
    op.drop_table("advice_rules")
