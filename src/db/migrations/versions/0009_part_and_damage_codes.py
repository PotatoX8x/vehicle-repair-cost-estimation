"""Part kinds and damage types as codes (rear_light, broken_lamp) instead of display labels

Renames them in the catalogue, in stored cost lines and in the stage results
of stored assessments, so old assessments read like new ones.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-08
"""

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0009"
down_revision: str | Sequence[str] | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KINDS = {
    "Bumper": "bumper",
    "Hood": "hood",
    "Roof": "roof",
    "Trunk": "trunk",
    "Grille": "grille",
    "Windscreen": "windscreen",
    "Rear glass": "rear_glass",
    "Window": "window",
    "Headlight": "headlight",
    "Rear light": "rear_light",
    "Mirror": "mirror",
    "Door": "door",
    "Fender": "fender",
    "Quarter panel": "quarter_panel",
    "Rocker panel": "rocker_panel",
    "Wheel": "wheel",
    "License plate": "license_plate",
}
DAMAGE = {
    "Dent": "dent",
    "Scratch": "scratch",
    "Crack": "crack",
    "Glass shatter": "glass_shatter",
    "Broken lamp": "broken_lamp",
    "Flat tyre": "flat_tyre",
}

Json = sa.JSON().with_variant(JSONB(), "postgresql")
cost_lines = sa.table(
    "cost_lines", sa.column("id", sa.Integer()), sa.column("part_kind"), sa.column("damage", Json)
)
assessments = sa.table(
    "assessments",
    sa.column("id", sa.Uuid()),
    sa.column("results", Json),
    sa.column("updated_at", sa.DateTime(timezone=True)),
)


def _renamed(value: Any, kinds: dict[str, str], damage: dict[str, str]) -> Any:
    """Stage results with every kind and damage type renamed: ``kind`` keys hold
    kinds; ``type`` keys and damage detections' ``label`` hold damage types."""
    if isinstance(value, list):
        return [_renamed(item, kinds, damage) for item in value]
    if not isinstance(value, dict):
        return value
    renamed = {}
    for key, item in value.items():
        if key == "kind" and isinstance(item, str):
            item = kinds.get(item, item)
        elif key in ("type", "label") and isinstance(item, str):
            item = damage.get(item, item)
        elif key == "parts" and isinstance(item, list) and all(isinstance(i, str) for i in item):
            item = [kinds.get(i, i) for i in item]
        else:
            item = _renamed(item, kinds, damage)
        renamed[key] = item
    return renamed


def _rename(kinds: dict[str, str], damage: dict[str, str]) -> None:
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
    for old, new in damage.items():
        connection.execute(
            sa.text("UPDATE damage_rules SET damage = :new WHERE damage = :old"),
            {"old": old, "new": new},
        )

    for row in connection.execute(sa.select(cost_lines.c.id, cost_lines.c.damage)).all():
        renamed = [damage.get(item, item) for item in row.damage or []]
        if renamed != row.damage:
            connection.execute(
                cost_lines.update().where(cost_lines.c.id == row.id).values(damage=renamed)
            )
    for row in connection.execute(sa.select(assessments.c.id, assessments.c.results)).all():
        renamed = _renamed(row.results, kinds, damage)
        if renamed != row.results:
            # A new updated_at, so browsers do not keep the old results (ETag)
            connection.execute(
                assessments.update()
                .where(assessments.c.id == row.id)
                .values(results=renamed, updated_at=sa.func.now())
            )


def upgrade() -> None:
    _rename(KINDS, DAMAGE)


def downgrade() -> None:
    _rename(
        {new: old for old, new in KINDS.items()}, {new: old for old, new in DAMAGE.items()}
    )
