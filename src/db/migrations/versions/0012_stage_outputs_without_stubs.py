"""Stage outputs hold only what the stages found

Photos lose ``view`` and ``usable``, which every photo had alike, and the
vehicle loses ``stub`` and ``note``. A damage stage that ran without a model
is recorded as skipped, without output.

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-08
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0012"
down_revision: str | Sequence[str] | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NO_DAMAGE_MODEL = "No damage model is configured (vision.damage in settings.yaml)."
NO_VIN_DECODING = "VIN decoding is not implemented yet; using the entered fields."


def _photos(change: str) -> str:
    """SQL for ``results.photos`` with ``change`` applied to every photo ``p``."""
    return (
        f"(SELECT coalesce(jsonb_agg({change} ORDER BY n), '[]'::jsonb) "
        "FROM jsonb_array_elements(results -> 'photos') WITH ORDINALITY AS t(p, n))"
    )


def upgrade() -> None:
    op.execute(
        "UPDATE assessments SET updated_at = now(), "
        f"results = jsonb_set(results, '{{photos}}', {_photos("p - 'view' - 'usable'")}) "
        "WHERE jsonb_typeof(results -> 'photos') = 'array'"
    )
    op.execute(
        "UPDATE assessments SET updated_at = now(), "
        "results = jsonb_set(results, '{vehicle}', (results -> 'vehicle') - 'stub' - 'note') "
        "WHERE jsonb_typeof(results -> 'vehicle') = 'object'"
    )
    op.execute(
        "UPDATE assessments SET updated_at = now(), results = results - 'damage', "
        "stages = jsonb_set(stages, '{damage}', '\"skipped\"') "
        "WHERE results -> 'damage' -> 'stub' = 'true'::jsonb"
    )
    op.execute(
        "UPDATE assessments SET updated_at = now(), "
        "results = jsonb_set(results, '{damage}', (results -> 'damage') - 'stub' - 'note') "
        "WHERE jsonb_typeof(results -> 'damage') = 'object'"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE assessments SET updated_at = now(), results = jsonb_set(results, '{damage}', "
        "jsonb_build_object('stub', true, 'note', "
        f"'{NO_DAMAGE_MODEL}', 'damaged_parts', '[]'::jsonb)), "
        "stages = jsonb_set(stages, '{damage}', '\"done\"') "
        "WHERE stages ->> 'damage' = 'skipped' AND NOT results ? 'damage' "
        "AND status = 'done'"
    )
    op.execute(
        "UPDATE assessments SET updated_at = now(), results = jsonb_set(results, '{vehicle}', "
        "(results -> 'vehicle') || jsonb_build_object('stub', true, 'note', "
        f"'{NO_VIN_DECODING}')) "
        "WHERE jsonb_typeof(results -> 'vehicle') = 'object'"
    )
    op.execute(
        "UPDATE assessments SET updated_at = now(), results = jsonb_set(results, '{photos}', "
        f"{_photos("""p || '{"view": "exterior", "usable": true}'::jsonb""")}) "
        "WHERE jsonb_typeof(results -> 'photos') = 'array'"
    )
