"""US English codes: windshield, flat_tire and gas

Renames the part kind ``windscreen``, the damage type ``flat_tyre`` and the fuel
type ``petrol`` in the catalog, in stored cost lines, in the stage results and
in the lots of stored assessments. A stored value is renamed only where it is
the whole JSON string, so free text keeps its words.

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
down_revision: str | Sequence[str] | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KINDS = {"windscreen": "windshield"}
DAMAGE = {"flat_tyre": "flat_tire"}
# Whole JSON strings in results, cost lines and warnings: codes, and the part
# label stored with each detection before part names came from codes
RESULTS = {**KINDS, **DAMAGE, "Windscreen": "Windshield"}
LOTS = {"petrol": "gas"}


def _replaced(column: str, names: dict[str, str]) -> str:
    """SQL for the JSONB ``column`` with every whole string of ``names`` renamed."""
    text = f"{column}::text"
    for old, new in names.items():
        text = f"replace({text}, '\"{old}\"', '\"{new}\"')"
    return f"{text}::jsonb"


def _rename(kinds: dict[str, str], damage: dict[str, str], results: dict, lots: dict) -> None:
    connection = op.get_bind()
    for old, new in kinds.items():
        # part_kinds.code is referenced without ON UPDATE CASCADE: add the new
        # code, move the references, drop the old one
        connection.execute(
            sa.text(
                "INSERT INTO part_kinds (code, paintable) "
                "SELECT :new, paintable FROM part_kinds WHERE code = :old"
            ),
            {"old": old, "new": new},
        )
        for table in ("part_prices", "labour_times", "damage_rules", "cost_lines"):
            connection.execute(
                sa.text(f"UPDATE {table} SET part_kind = :new WHERE part_kind = :old"),
                {"old": old, "new": new},
            )
        connection.execute(sa.text("DELETE FROM part_kinds WHERE code = :old"), {"old": old})
        connection.execute(
            sa.text("UPDATE cost_lines SET part = :new WHERE part = :old"),
            {"old": old, "new": new},
        )
    for old, new in damage.items():
        connection.execute(
            sa.text("UPDATE damage_rules SET damage = :new WHERE damage = :old"),
            {"old": old, "new": new},
        )
    for column in ("damage", "reason", "notes"):
        op.execute(f"UPDATE cost_lines SET {column} = {_replaced(column, results)}")
    op.execute(f"UPDATE cost_estimates SET warnings = {_replaced('warnings', results)}")
    # A new updated_at, so browsers do not keep the old results (ETag)
    op.execute(
        f"UPDATE assessments SET results = {_replaced('results', results)}, "
        f"lot = {_replaced('lot', lots)}, updated_at = now() "
        f"WHERE results::text <> {_replaced('results', results)}::text "
        f"OR lot::text <> {_replaced('lot', lots)}::text"
    )


def _reversed(names: dict[str, str]) -> dict[str, str]:
    return {new: old for old, new in names.items()}


def upgrade() -> None:
    _rename(KINDS, DAMAGE, RESULTS, LOTS)


def downgrade() -> None:
    _rename(_reversed(KINDS), _reversed(DAMAGE), _reversed(RESULTS), _reversed(LOTS))
