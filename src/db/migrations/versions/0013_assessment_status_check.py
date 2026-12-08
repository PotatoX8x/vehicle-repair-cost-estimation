"""An assessment's status is one of AssessmentStatus

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-08
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0013"
down_revision: str | Sequence[str] | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_check_constraint(
        op.f("assessments_status_check"),
        "assessments",
        "status IN ('queued', 'running', 'done', 'failed')",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("assessments_status_check"), "assessments", type_="check")
