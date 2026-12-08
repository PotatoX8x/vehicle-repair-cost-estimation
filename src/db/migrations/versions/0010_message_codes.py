"""Cost reasons, notes and warnings, and the recommendation's note, as message codes

Text stored before is kept as ``text`` messages, shown as it was written.

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _as_message(value: str) -> str:
    """SQL for a ``text`` message holding the string ``value``."""
    return (
        f"jsonb_build_object('code', 'text', 'params', jsonb_build_object('text', {value}))"
    )


def _as_text(value: str) -> str:
    """SQL for a message's text: its ``text`` parameter, or its code."""
    return f"coalesce({value} -> 'params' ->> 'text', {value} ->> 'code')"


def _messages(column: str) -> str:
    return (
        f"(SELECT coalesce(jsonb_agg({_as_message('item')} ORDER BY n), '[]'::jsonb) "
        f"FROM jsonb_array_elements_text({column}) WITH ORDINALITY AS t(item, n))"
    )


def _texts(column: str) -> str:
    return (
        f"(SELECT coalesce(jsonb_agg({_as_text('item')} ORDER BY n), '[]'::jsonb) "
        f"FROM jsonb_array_elements({column}) WITH ORDINALITY AS t(item, n))"
    )


def upgrade() -> None:
    op.alter_column(
        "cost_lines",
        "reason",
        type_=postgresql.JSONB(),
        postgresql_using=_as_message("reason"),
    )
    op.execute(
        f"UPDATE cost_lines SET notes = {_messages('notes')} WHERE jsonb_typeof(notes) = 'array'"
    )
    op.execute(
        f"UPDATE cost_estimates SET warnings = {_messages('warnings')} "
        "WHERE jsonb_typeof(warnings) = 'array'"
    )
    op.execute(
        "UPDATE assessments SET updated_at = now(), results = jsonb_set(results, "
        f"'{{advice,note}}', {_as_message("results -> 'advice' ->> 'note'")}) "
        "WHERE jsonb_typeof(results -> 'advice' -> 'note') = 'string'"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE assessments SET updated_at = now(), results = jsonb_set(results, "
        f"'{{advice,note}}', to_jsonb({_as_text("results -> 'advice' -> 'note'")})) "
        "WHERE jsonb_typeof(results -> 'advice' -> 'note') = 'object'"
    )
    op.execute(
        f"UPDATE cost_estimates SET warnings = {_texts('warnings')} "
        "WHERE jsonb_typeof(warnings) = 'array'"
    )
    op.execute(
        f"UPDATE cost_lines SET notes = {_texts('notes')} WHERE jsonb_typeof(notes) = 'array'"
    )
    op.alter_column(
        "cost_lines",
        "reason",
        type_=sa.Text(),
        postgresql_using=_as_text("reason"),
    )
