"""Whether the car runs is one of four conditions, not yes or no

``run_and_drive`` becomes ``run_condition``: run and drive, engine starts, does
not start, or unknown. Stored lots with run and drive keep it; the others become
unknown, as a car that was not run and drive may still have started.
Catalog conditions on it are rewritten to match.

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-08
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0014"
down_revision: str | Sequence[str] | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# The conditions with the run field's name left open
OTHERS = "'damage', 'airbags_deployed', {}, 'keys_present', 'title_type'"
# Each table's conditions besides those
TABLES = {"hidden_allowances": "", "advice_rules": ", 'odometer_status'"}


def upgrade() -> None:
    for table in TABLES:
        op.drop_constraint(op.f(f"{table}_condition_check"), table, type_="check")
        op.execute(
            f"UPDATE {table} SET condition = 'run_condition', value = CASE value "
            "WHEN 'true' THEN 'run_and_drive' ELSE 'does_not_start' END "
            "WHERE condition = 'run_and_drive'"
        )
    for table, extra in TABLES.items():
        op.create_check_constraint(
            op.f(f"{table}_condition_check"),
            table,
            f"condition IN ({OTHERS.format(repr('run_condition'))}{extra})",
        )
    op.execute(
        "UPDATE assessments SET lot = (lot - 'run_and_drive') || jsonb_build_object("
        "'run_condition', CASE WHEN lot -> 'run_and_drive' = 'true'::jsonb "
        "THEN 'run_and_drive' ELSE 'unknown' END) "
        "WHERE lot ? 'run_and_drive'"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE assessments SET lot = (lot - 'run_condition') || jsonb_build_object("
        "'run_and_drive', CASE lot ->> 'run_condition' WHEN 'run_and_drive' THEN 'true'::jsonb "
        "WHEN 'unknown' THEN 'null'::jsonb ELSE 'false'::jsonb END) "
        "WHERE lot ? 'run_condition'"
    )
    for table in TABLES:
        op.drop_constraint(op.f(f"{table}_condition_check"), table, type_="check")
        op.execute(
            f"UPDATE {table} SET condition = 'run_and_drive', value = CASE value "
            "WHEN 'run_and_drive' THEN 'true' ELSE 'false' END "
            "WHERE condition = 'run_condition'"
        )
    for table, extra in TABLES.items():
        op.create_check_constraint(
            op.f(f"{table}_condition_check"),
            table,
            f"condition IN ({OTHERS.format(repr('run_and_drive'))}{extra})",
        )
