"""The Alembic migrations against a real PostgreSQL.

Needs ``TEST_DATABASE_URL``, a database the test may empty; skipped without
it. CI provides one.
"""

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def alembic():
    from alembic import command
    from alembic.config import Config

    config = Config(toml_file=str(ROOT / "pyproject.toml"))
    config.attributes["database_url"] = URL
    command.downgrade(config, "base")
    yield command, config
    command.downgrade(config, "base")


def test_the_migrations_build_exactly_the_models(alembic):
    command, config = alembic

    command.upgrade(config, "head")

    command.check(config)


def test_the_migrations_go_down_and_up_again(alembic):
    command, config = alembic
    command.upgrade(config, "head")

    command.downgrade(config, "base")

    assert inspect(create_engine(URL)).get_table_names() == ["alembic_version"]
    command.upgrade(config, "head")


def test_the_seed_loads_into_postgresql(alembic):
    from src.cost.seed import import_directory
    from src.db.session import make_session_factory

    command, config = alembic
    command.upgrade(config, "head")
    engine = create_engine(URL)
    with make_session_factory(engine)() as session:
        import_directory(session, ROOT / "costs" / "seed")
        session.commit()
        again = import_directory(session, ROOT / "costs" / "seed")
    engine.dispose()

    assert all(c.added == c.updated == 0 for c in again.values())


def test_segment_rows_move_to_scopes_of_their_segment(alembic):
    from sqlalchemy import text

    command, config = alembic
    command.upgrade(config, "0002")
    engine = create_engine(URL)
    with engine.begin() as db:
        db.execute(text("INSERT INTO segments VALUES ('mid', 'Mid-range', 2)"))
        db.execute(text("INSERT INTO part_kinds VALUES ('Door', true)"))
        db.execute(text("INSERT INTO price_sources (id, code, title) VALUES (1, 's', 'S')"))
        db.execute(
            text(
                "INSERT INTO part_prices (part_kind, segment, quality, min_usd, max_usd, "
                "source_id, valid_from) VALUES ('Door', 'mid', 'oem', 400, 500, 1, '2026-01-01')"
            )
        )
        db.execute(
            text(
                "INSERT INTO hidden_allowances (code, condition, value, segment, min_usd, max_usd, "
                "description, source_id, valid_from) "
                "VALUES ('airbags', 'airbags_deployed', 'true', 'mid', 1, 2, 'A', 1, '2026-01-01')"
            )
        )

    command.upgrade(config, "head")

    with engine.connect() as db:
        scope = db.execute(text("SELECT id, code, name, segment FROM vehicle_scopes")).one()
        prices = db.execute(text("SELECT scope_id FROM part_prices")).scalars().all()
        allowances = db.execute(text("SELECT scope_id FROM hidden_allowances")).scalars().all()
    engine.dispose()
    assert scope[1:] == ("mid", "Mid-range vehicles", "mid")
    assert prices == allowances == [scope[0]]


def test_a_seeded_catalogue_downgrades_to_segments_without_collisions(alembic):
    from sqlalchemy import text

    from src.cost.seed import import_directory
    from src.db.session import make_session_factory

    command, config = alembic
    command.upgrade(config, "head")
    engine = create_engine(URL)
    with make_session_factory(engine)() as session:
        import_directory(session, ROOT / "costs" / "seed")
        session.commit()

    command.downgrade(config, "0002")

    with engine.connect() as db:
        prices = db.execute(text("SELECT DISTINCT segment FROM part_prices")).scalars().all()
        allowances = db.execute(
            text("SELECT code, segment FROM hidden_allowances WHERE code = 'airbags'")
        ).all()
    engine.dispose()
    assert sorted(prices) == ["economy", "luxury", "mid", "premium"]
    assert sorted(segment for _, segment in allowances) == ["economy", "luxury", "mid", "premium"]


def test_a_rule_running_to_share_one_is_converted_by_0004(alembic):
    from sqlalchemy import text

    command, config = alembic
    command.upgrade(config, "0003")
    engine = create_engine(URL)
    with engine.begin() as db:
        db.execute(text("INSERT INTO part_kinds VALUES ('Roof', true)"))
        db.execute(
            text(
                "INSERT INTO damage_rules (damage, part_kind, min_share, max_share, action) "
                "VALUES ('Dent', 'Roof', 0, 1, 'repair_light')"
            )
        )

    command.upgrade(config, "head")

    with engine.connect() as db:
        max_share = db.execute(text("SELECT max_share FROM damage_rules")).scalar_one()
    engine.dispose()
    assert max_share is None


def test_a_rule_for_the_whole_part_alone_is_kept_by_0004(alembic):
    from sqlalchemy import text

    command, config = alembic
    command.upgrade(config, "0003")
    engine = create_engine(URL)
    with engine.begin() as db:
        db.execute(text("INSERT INTO part_kinds VALUES ('Roof', true)"))
        db.execute(text(
            "INSERT INTO damage_rules (damage, part_kind, min_share, max_share, action) "
            "VALUES ('Dent', 'Roof', 0.5, 1, 'repair_heavy'), ('Dent', 'Roof', 1, NULL, 'replace')"
        ))

    command.upgrade(config, "head")

    with engine.connect() as db:
        rows = db.execute(text(
            "SELECT min_share, max_share, action FROM damage_rules ORDER BY min_share"
        )).all()
    engine.dispose()
    assert [(float(a), b, c) for a, b, c in rows] == [
        (0.5, None, "repair_heavy"), (0.9999, None, "replace")
    ]
