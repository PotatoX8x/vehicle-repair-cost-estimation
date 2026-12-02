"""Dated labour times, scoped paint materials, and tighter checks

Existing labour times are dated from the earliest labour rate, the day the
catalogue was first priced.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-27
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

ACTIONS = "'replace', 'repair_heavy', 'repair_light', 'refinish', 'allowance', 'none'"
SHARE = (
    "0 <= min_share AND min_share < 1 "
    "AND (max_share IS NULL OR (min_share < max_share AND max_share < 1))"
)
OLD_SHARE = "0 <= min_share AND (max_share IS NULL OR min_share < max_share)"


def upgrade() -> None:
    op.add_column("labour_times", sa.Column("valid_from", sa.Date(), nullable=True))
    op.execute(
        "UPDATE labour_times SET valid_from = "
        "COALESCE((SELECT MIN(valid_from) FROM labour_rates), CURRENT_DATE)"
    )
    op.alter_column("labour_times", "valid_from", nullable=False)
    op.drop_constraint(
        op.f("labour_times_part_kind_operation_scope_id_key"), "labour_times", type_="unique"
    )
    op.create_unique_constraint(
        op.f("labour_times_part_kind_operation_scope_id_valid_from_key"),
        "labour_times",
        ["part_kind", "operation", "scope_id", "valid_from"],
        postgresql_nulls_not_distinct=True,
    )

    op.add_column("paint_materials", sa.Column("scope_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        op.f("paint_materials_scope_id_fkey"),
        "paint_materials",
        "vehicle_scopes",
        ["scope_id"],
        ["id"],
    )
    op.drop_constraint(op.f("paint_materials_valid_from_key"), "paint_materials", type_="unique")
    op.create_unique_constraint(
        op.f("paint_materials_scope_id_valid_from_key"),
        "paint_materials",
        ["scope_id", "valid_from"],
        postgresql_nulls_not_distinct=True,
    )

    op.alter_column(
        "vehicle_scopes", "make", existing_type=sa.String(length=40), type_=sa.String(length=80)
    )
    op.alter_column(
        "vehicle_scopes", "model", existing_type=sa.String(length=60), type_=sa.String(length=120)
    )

    # Rules that ran to share 1 run to the whole part with an empty max_share.
    # A rule for the whole part alone starts at 0.9999, the largest share
    # below 1 at four decimals, so it still covers a fully damaged part; rules
    # starting above 1 never applied
    op.execute("UPDATE damage_rules SET max_share = NULL WHERE max_share >= 1")
    op.execute("DELETE FROM damage_rules WHERE min_share > 1")
    op.execute("UPDATE damage_rules SET min_share = 0.9999 WHERE min_share = 1")
    op.drop_constraint(op.f("damage_rules_share_check"), "damage_rules", type_="check")
    op.create_check_constraint(op.f("damage_rules_share_check"), "damage_rules", SHARE)

    op.create_check_constraint(
        op.f("cost_lines_action_check"), "cost_lines", f"action IN ({ACTIONS})"
    )
    op.create_check_constraint(
        op.f("cost_estimates_segment_basis_check"),
        "cost_estimates",
        "segment_basis IN ('model', 'make', 'default')",
    )
    op.create_index(op.f("ix_cost_lines_rule_id"), "cost_lines", ["rule_id"])
    op.create_index(op.f("ix_cost_lines_allowance_id"), "cost_lines", ["allowance_id"])


def downgrade() -> None:
    """Undated labour times keep the latest row of each; scoped paint materials are deleted."""
    op.drop_index(op.f("ix_cost_lines_allowance_id"), table_name="cost_lines")
    op.drop_index(op.f("ix_cost_lines_rule_id"), table_name="cost_lines")
    op.drop_constraint(op.f("cost_estimates_segment_basis_check"), "cost_estimates", type_="check")
    op.drop_constraint(op.f("cost_lines_action_check"), "cost_lines", type_="check")

    op.drop_constraint(op.f("damage_rules_share_check"), "damage_rules", type_="check")
    op.create_check_constraint(op.f("damage_rules_share_check"), "damage_rules", OLD_SHARE)

    op.alter_column(
        "vehicle_scopes",
        "model",
        existing_type=sa.String(length=120),
        type_=sa.String(length=60),
        postgresql_using="left(model, 60)",
    )
    op.alter_column(
        "vehicle_scopes",
        "make",
        existing_type=sa.String(length=80),
        type_=sa.String(length=40),
        postgresql_using="left(make, 40)",
    )

    op.execute("DELETE FROM paint_materials WHERE scope_id IS NOT NULL")
    op.drop_constraint(
        op.f("paint_materials_scope_id_valid_from_key"), "paint_materials", type_="unique"
    )
    op.create_unique_constraint(
        op.f("paint_materials_valid_from_key"), "paint_materials", ["valid_from"]
    )
    op.drop_constraint(op.f("paint_materials_scope_id_fkey"), "paint_materials", type_="foreignkey")
    op.drop_column("paint_materials", "scope_id")

    op.execute(
        "DELETE FROM labour_times t USING labour_times newer "
        "WHERE newer.part_kind = t.part_kind AND newer.operation = t.operation "
        "AND newer.scope_id IS NOT DISTINCT FROM t.scope_id AND newer.valid_from > t.valid_from"
    )
    op.drop_constraint(
        op.f("labour_times_part_kind_operation_scope_id_valid_from_key"),
        "labour_times",
        type_="unique",
    )
    op.create_unique_constraint(
        op.f("labour_times_part_kind_operation_scope_id_key"),
        "labour_times",
        ["part_kind", "operation", "scope_id"],
        postgresql_nulls_not_distinct=True,
    )
    op.drop_column("labour_times", "valid_from")
