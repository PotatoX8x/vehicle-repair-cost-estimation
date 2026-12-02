"""Vehicle scopes for prices, labour and allowances

Every segment becomes a scope of that segment, and the rows that named a
segment refer to its scope.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def _scope_column(table: str) -> None:
    op.add_column(table, sa.Column("scope_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        op.f(f"{table}_scope_id_fkey"), table, "vehicle_scopes", ["scope_id"], ["id"]
    )


def _replace_unique(table: str, old: list[str], new: list[str], nulls_equal: bool) -> None:
    op.drop_constraint(op.f(f"{table}_{'_'.join(old)}_key"), table, type_="unique")
    op.create_unique_constraint(
        op.f(f"{table}_{'_'.join(new)}_key"),
        table,
        new,
        postgresql_nulls_not_distinct=nulls_equal,
    )


def upgrade() -> None:
    op.create_table(
        "vehicle_scopes",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("code", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("segment", sa.String(length=16), nullable=True),
        sa.Column("make", sa.String(length=40), nullable=True),
        sa.Column("model", sa.String(length=60), nullable=True),
        sa.Column("year_from", sa.Integer(), nullable=True),
        sa.Column("year_to", sa.Integer(), nullable=True),
        sa.Column("trim", sa.String(length=60), nullable=True),
        sa.Column("import_markup", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.CheckConstraint(
            "import_markup IS NULL OR import_markup >= 0",
            name=op.f("vehicle_scopes_markup_check"),
        ),
        sa.CheckConstraint(
            "year_from IS NULL OR year_to IS NULL OR year_from <= year_to",
            name=op.f("vehicle_scopes_years_check"),
        ),
        sa.ForeignKeyConstraint(
            ["segment"], ["segments.code"], name=op.f("vehicle_scopes_segment_fkey")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("vehicle_scopes_pkey")),
        sa.UniqueConstraint("code", name=op.f("vehicle_scopes_code_key")),
    )
    op.execute(
        "INSERT INTO vehicle_scopes (code, name, segment) "
        "SELECT code, name || ' vehicles', code FROM segments"
    )

    _scope_column("part_prices")
    op.add_column("part_prices", sa.Column("variant", sa.String(length=40), nullable=True))
    op.add_column("part_prices", sa.Column("lead_time_days", sa.Integer(), nullable=True))
    op.create_check_constraint(
        op.f("part_prices_lead_time_check"),
        "part_prices",
        "lead_time_days IS NULL OR lead_time_days >= 0",
    )
    op.execute(
        "UPDATE part_prices SET scope_id = s.id FROM vehicle_scopes s "
        "WHERE s.code = part_prices.segment"
    )
    _replace_unique(
        "part_prices",
        ["part_kind", "segment", "quality", "valid_from"],
        ["part_kind", "scope_id", "variant", "quality", "valid_from"],
        nulls_equal=True,
    )
    op.drop_constraint(op.f("part_prices_segment_fkey"), "part_prices", type_="foreignkey")
    op.drop_column("part_prices", "segment")

    _scope_column("hidden_allowances")
    op.execute(
        "UPDATE hidden_allowances SET scope_id = s.id FROM vehicle_scopes s "
        "WHERE s.code = hidden_allowances.segment"
    )
    _replace_unique(
        "hidden_allowances",
        ["code", "segment", "valid_from"],
        ["code", "scope_id", "valid_from"],
        nulls_equal=True,
    )
    op.drop_constraint(
        op.f("hidden_allowances_segment_fkey"), "hidden_allowances", type_="foreignkey"
    )
    op.drop_column("hidden_allowances", "segment")

    _scope_column("labour_times")
    _replace_unique(
        "labour_times",
        ["part_kind", "operation"],
        ["part_kind", "operation", "scope_id"],
        nulls_equal=True,
    )
    _scope_column("labour_rates")
    _replace_unique(
        "labour_rates", ["work", "valid_from"], ["work", "scope_id", "valid_from"], nulls_equal=True
    )

    op.add_column("cost_lines", sa.Column("scope", sa.String(length=64), nullable=True))
    op.add_column(
        "cost_lines",
        sa.Column("variants", JSONType, nullable=False, server_default=sa.text("'[]'")),
    )
    op.alter_column("cost_lines", "variants", server_default=None)
    op.add_column("cost_lines", sa.Column("lead_time_days", sa.Integer(), nullable=True))


# A segment's own scope: the one whose code is the segment, as the upgrade made it
OWN_SCOPE = (
    "s.code = s.segment AND s.make IS NULL AND s.model IS NULL AND s.year_from IS NULL "
    "AND s.year_to IS NULL AND s.trim IS NULL"
)


def downgrade() -> None:
    """Back to segments.

    Rows of a segment's own scope become rows of that segment; rows of any other
    scope, with a variant, or for any vehicle, are deleted.
    """
    op.drop_column("cost_lines", "lead_time_days")
    op.drop_column("cost_lines", "variants")
    op.drop_column("cost_lines", "scope")

    op.execute("DELETE FROM labour_rates WHERE scope_id IS NOT NULL")
    _replace_unique(
        "labour_rates",
        ["work", "scope_id", "valid_from"],
        ["work", "valid_from"],
        nulls_equal=False,
    )
    op.drop_constraint(op.f("labour_rates_scope_id_fkey"), "labour_rates", type_="foreignkey")
    op.drop_column("labour_rates", "scope_id")

    op.execute("DELETE FROM labour_times WHERE scope_id IS NOT NULL")
    _replace_unique(
        "labour_times",
        ["part_kind", "operation", "scope_id"],
        ["part_kind", "operation"],
        nulls_equal=False,
    )
    op.drop_constraint(op.f("labour_times_scope_id_fkey"), "labour_times", type_="foreignkey")
    op.drop_column("labour_times", "scope_id")

    op.add_column("hidden_allowances", sa.Column("segment", sa.String(length=16), nullable=True))
    op.execute(
        "UPDATE hidden_allowances SET segment = s.segment FROM vehicle_scopes s "
        f"WHERE s.id = hidden_allowances.scope_id AND {OWN_SCOPE}"
    )
    op.execute("DELETE FROM hidden_allowances WHERE scope_id IS NOT NULL AND segment IS NULL")
    op.create_foreign_key(
        op.f("hidden_allowances_segment_fkey"),
        "hidden_allowances",
        "segments",
        ["segment"],
        ["code"],
    )
    _replace_unique(
        "hidden_allowances",
        ["code", "scope_id", "valid_from"],
        ["code", "segment", "valid_from"],
        nulls_equal=True,
    )
    op.drop_constraint(
        op.f("hidden_allowances_scope_id_fkey"), "hidden_allowances", type_="foreignkey"
    )
    op.drop_column("hidden_allowances", "scope_id")

    op.add_column("part_prices", sa.Column("segment", sa.String(length=16), nullable=True))
    op.execute(
        "UPDATE part_prices SET segment = s.segment FROM vehicle_scopes s "
        f"WHERE s.id = part_prices.scope_id AND {OWN_SCOPE}"
    )
    op.execute("DELETE FROM part_prices WHERE segment IS NULL OR variant IS NOT NULL")
    op.alter_column("part_prices", "segment", nullable=False)
    op.create_foreign_key(
        op.f("part_prices_segment_fkey"), "part_prices", "segments", ["segment"], ["code"]
    )
    _replace_unique(
        "part_prices",
        ["part_kind", "scope_id", "variant", "quality", "valid_from"],
        ["part_kind", "segment", "quality", "valid_from"],
        nulls_equal=False,
    )
    op.drop_constraint(op.f("part_prices_scope_id_fkey"), "part_prices", type_="foreignkey")
    op.drop_constraint(op.f("part_prices_lead_time_check"), "part_prices", type_="check")
    op.drop_column("part_prices", "lead_time_days")
    op.drop_column("part_prices", "variant")
    op.drop_column("part_prices", "scope_id")

    op.drop_table("vehicle_scopes")
