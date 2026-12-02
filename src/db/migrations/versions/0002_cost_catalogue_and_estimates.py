"""Cost catalogue and estimates

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-25
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "exchange_rates",
        sa.Column("rate_date", sa.Date(), nullable=False),
        sa.Column("uah_per_usd", sa.Numeric(precision=12, scale=4), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.PrimaryKeyConstraint("rate_date", name=op.f("exchange_rates_pkey")),
    )
    op.create_table(
        "part_kinds",
        sa.Column("code", sa.String(length=32), nullable=False),
        sa.Column("paintable", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("code", name=op.f("part_kinds_pkey")),
    )
    op.create_table(
        "price_sources",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("code", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("url", sa.String(length=500), nullable=True),
        sa.Column("accessed_on", sa.Date(), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("price_sources_pkey")),
        sa.UniqueConstraint("code", name=op.f("price_sources_code_key")),
    )
    op.create_table(
        "segments",
        sa.Column("code", sa.String(length=16), nullable=False),
        sa.Column("name", sa.String(length=32), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("code", name=op.f("segments_pkey")),
    )
    op.create_table(
        "cost_estimates",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("assessment_id", sa.Uuid(), nullable=False),
        sa.Column("segment", sa.String(length=16), nullable=False),
        sa.Column("segment_basis", sa.String(length=16), nullable=False),
        sa.Column("low_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("expected_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("high_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("retail_value_usd", sa.Numeric(precision=12, scale=2), nullable=True),
        sa.Column("repair_ratio", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column("uah_per_usd", sa.Numeric(precision=12, scale=4), nullable=True),
        sa.Column("rate_date", sa.Date(), nullable=True),
        sa.Column("priced_on", sa.Date(), nullable=False),
        sa.Column("warnings", JSONType, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["assessment_id"],
            ["assessments.id"],
            name=op.f("cost_estimates_assessment_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("cost_estimates_pkey")),
        sa.UniqueConstraint("assessment_id", name=op.f("cost_estimates_assessment_id_key")),
    )
    op.create_table(
        "damage_rules",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("damage", sa.String(length=32), nullable=False),
        sa.Column("part_kind", sa.String(length=32), nullable=True),
        sa.Column("min_share", sa.Numeric(precision=5, scale=4), nullable=False),
        sa.Column("max_share", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("action", sa.String(length=16), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "action IN ('refinish', 'repair_light', 'repair_heavy', 'replace')",
            name=op.f("damage_rules_action_check"),
        ),
        sa.CheckConstraint(
            "0 <= min_share AND (max_share IS NULL OR min_share < max_share)",
            name=op.f("damage_rules_share_check"),
        ),
        sa.ForeignKeyConstraint(
            ["part_kind"], ["part_kinds.code"], name=op.f("damage_rules_part_kind_fkey")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("damage_rules_pkey")),
        sa.UniqueConstraint(
            "damage",
            "part_kind",
            "min_share",
            name=op.f("damage_rules_damage_part_kind_min_share_key"),
            postgresql_nulls_not_distinct=True,
        ),
    )
    op.create_table(
        "hidden_allowances",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("code", sa.String(length=32), nullable=False),
        sa.Column("condition", sa.String(length=32), nullable=False),
        sa.Column("value", sa.String(length=32), nullable=False),
        sa.Column("segment", sa.String(length=16), nullable=True),
        sa.Column("min_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("max_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=False),
        sa.CheckConstraint(
            "condition IN ('damage', 'airbags_deployed', 'run_and_drive', 'keys_present', "
            "'title_type')",
            name=op.f("hidden_allowances_condition_check"),
        ),
        sa.CheckConstraint(
            "0 <= min_usd AND min_usd <= max_usd", name=op.f("hidden_allowances_range_check")
        ),
        sa.ForeignKeyConstraint(
            ["segment"], ["segments.code"], name=op.f("hidden_allowances_segment_fkey")
        ),
        sa.ForeignKeyConstraint(
            ["source_id"], ["price_sources.id"], name=op.f("hidden_allowances_source_id_fkey")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("hidden_allowances_pkey")),
        sa.UniqueConstraint(
            "code",
            "segment",
            "valid_from",
            name=op.f("hidden_allowances_code_segment_valid_from_key"),
            postgresql_nulls_not_distinct=True,
        ),
    )
    op.create_table(
        "labour_rates",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("work", sa.String(length=16), nullable=False),
        sa.Column("usd_per_hour", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.CheckConstraint("work IN ('body', 'paint')", name=op.f("labour_rates_work_check")),
        sa.CheckConstraint("usd_per_hour >= 0", name=op.f("labour_rates_positive_check")),
        sa.ForeignKeyConstraint(
            ["source_id"], ["price_sources.id"], name=op.f("labour_rates_source_id_fkey")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("labour_rates_pkey")),
        sa.UniqueConstraint("work", "valid_from", name=op.f("labour_rates_work_valid_from_key")),
    )
    op.create_table(
        "labour_times",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("part_kind", sa.String(length=32), nullable=False),
        sa.Column("operation", sa.String(length=16), nullable=False),
        sa.Column("min_hours", sa.Numeric(precision=6, scale=2), nullable=False),
        sa.Column("max_hours", sa.Numeric(precision=6, scale=2), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "operation IN ('replace', 'repair_light', 'repair_heavy', 'refinish')",
            name=op.f("labour_times_operation_check"),
        ),
        sa.CheckConstraint(
            "0 <= min_hours AND min_hours <= max_hours", name=op.f("labour_times_range_check")
        ),
        sa.ForeignKeyConstraint(
            ["part_kind"], ["part_kinds.code"], name=op.f("labour_times_part_kind_fkey")
        ),
        sa.ForeignKeyConstraint(
            ["source_id"], ["price_sources.id"], name=op.f("labour_times_source_id_fkey")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("labour_times_pkey")),
        sa.UniqueConstraint(
            "part_kind", "operation", name=op.f("labour_times_part_kind_operation_key")
        ),
    )
    op.create_table(
        "make_segments",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("make", sa.String(length=40), nullable=False),
        sa.Column("model", sa.String(length=60), nullable=True),
        sa.Column("segment", sa.String(length=16), nullable=False),
        sa.ForeignKeyConstraint(
            ["segment"], ["segments.code"], name=op.f("make_segments_segment_fkey")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("make_segments_pkey")),
        sa.UniqueConstraint(
            "make",
            "model",
            name=op.f("make_segments_make_model_key"),
            postgresql_nulls_not_distinct=True,
        ),
    )
    op.create_table(
        "paint_materials",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("usd_per_hour", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.CheckConstraint("usd_per_hour >= 0", name=op.f("paint_materials_positive_check")),
        sa.ForeignKeyConstraint(
            ["source_id"], ["price_sources.id"], name=op.f("paint_materials_source_id_fkey")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("paint_materials_pkey")),
        sa.UniqueConstraint("valid_from", name=op.f("paint_materials_valid_from_key")),
    )
    op.create_table(
        "part_prices",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("part_kind", sa.String(length=32), nullable=False),
        sa.Column("segment", sa.String(length=16), nullable=False),
        sa.Column("quality", sa.String(length=16), nullable=False),
        sa.Column("min_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("max_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "quality IN ('aftermarket', 'used', 'oem')", name=op.f("part_prices_quality_check")
        ),
        sa.CheckConstraint(
            "0 <= min_usd AND min_usd <= max_usd", name=op.f("part_prices_range_check")
        ),
        sa.ForeignKeyConstraint(
            ["part_kind"], ["part_kinds.code"], name=op.f("part_prices_part_kind_fkey")
        ),
        sa.ForeignKeyConstraint(
            ["segment"], ["segments.code"], name=op.f("part_prices_segment_fkey")
        ),
        sa.ForeignKeyConstraint(
            ["source_id"], ["price_sources.id"], name=op.f("part_prices_source_id_fkey")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("part_prices_pkey")),
        sa.UniqueConstraint(
            "part_kind",
            "segment",
            "quality",
            "valid_from",
            name=op.f("part_prices_part_kind_segment_quality_valid_from_key"),
        ),
    )
    op.create_table(
        "cost_lines",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("estimate_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("part", sa.String(length=64), nullable=True),
        sa.Column("part_kind", sa.String(length=32), nullable=True),
        sa.Column("damage", JSONType, nullable=False),
        sa.Column("action", sa.String(length=16), nullable=False),
        sa.Column("parts_low_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("parts_high_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("labour_hours_low", sa.Numeric(precision=6, scale=2), nullable=False),
        sa.Column("labour_hours_high", sa.Numeric(precision=6, scale=2), nullable=False),
        sa.Column("labour_low_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("labour_high_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("paint_low_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("paint_high_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("low_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("high_usd", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("assumed", sa.Boolean(), nullable=False),
        sa.Column("uncertain", sa.Boolean(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("notes", JSONType, nullable=False),
        sa.Column("sources", JSONType, nullable=False),
        sa.Column("rule_id", sa.Integer(), nullable=True),
        sa.Column("allowance_id", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["allowance_id"],
            ["hidden_allowances.id"],
            name=op.f("cost_lines_allowance_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["estimate_id"],
            ["cost_estimates.id"],
            name=op.f("cost_lines_estimate_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["rule_id"],
            ["damage_rules.id"],
            name=op.f("cost_lines_rule_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("cost_lines_pkey")),
    )
    op.create_index(op.f("ix_cost_lines_estimate_id"), "cost_lines", ["estimate_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_cost_lines_estimate_id"), table_name="cost_lines")
    op.drop_table("cost_lines")
    op.drop_table("part_prices")
    op.drop_table("paint_materials")
    op.drop_table("make_segments")
    op.drop_table("labour_times")
    op.drop_table("labour_rates")
    op.drop_table("hidden_allowances")
    op.drop_table("damage_rules")
    op.drop_table("cost_estimates")
    op.drop_table("segments")
    op.drop_table("price_sources")
    op.drop_table("part_kinds")
    op.drop_table("exchange_rates")
