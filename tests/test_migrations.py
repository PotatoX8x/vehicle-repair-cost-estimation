"""The Alembic migrations against a real PostgreSQL.

Needs ``TEST_DATABASE_URL``, a database the test may empty; skipped without
it. CI provides one.
"""

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")
ROOT = Path(__file__).resolve().parents[1]
OWNER = text(
    "INSERT INTO users (id, email, password_hash, is_active, created_at) "
    "VALUES (:id, 'owner@example.com', '-', true, now())"
)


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


def test_0009_turns_labels_into_codes_everywhere_and_back(alembic):
    import uuid
    from datetime import date

    from sqlalchemy import text

    from src.db.models import Assessment, CostEstimate, CostLine
    from src.db.session import make_session_factory

    command, config = alembic
    command.upgrade(config, "0008")
    engine = create_engine(URL)
    owner_id = uuid.uuid4()
    with engine.begin() as db:
        db.execute(text("INSERT INTO part_kinds VALUES ('Rear light', false)"))
        db.execute(OWNER, {"id": owner_id})
        db.execute(text("INSERT INTO price_sources (id, code, title) VALUES (1, 's', 'S')"))
        db.execute(text(
            "INSERT INTO part_prices (part_kind, quality, min_usd, max_usd, source_id, "
            "valid_from) VALUES ('Rear light', 'oem', 100, 200, 1, '2026-01-01')"
        ))
        db.execute(text(
            "INSERT INTO damage_rules (damage, part_kind, min_share, action) "
            "VALUES ('Broken lamp', 'Rear light', 0, 'replace')"
        ))
    assessment_id = uuid.uuid4()
    results = {
        "parts": [{"detections": [{"label": "Rear light", "kind": "Rear light"}]}],
        "damage": {
            "photos": [{"detections": [{"label": "Broken lamp", "kind": "Rear light"}]}],
            "damaged_parts": [{"kind": "Rear light", "damage": [{"type": "Broken lamp"}]}],
        },
    }
    with make_session_factory(engine)() as session:
        session.add(Assessment(
            id=assessment_id, owner_id=owner_id, status="done", stages={}, lot={},
            results=results,
        ))
        session.flush()
        session.add(CostEstimate(
            assessment_id=assessment_id, segment="mid", segment_basis="default", low_usd=0,
            expected_usd=0, high_usd=0, priced_on=date(2026, 12, 8),
            lines=[CostLine(
                position=0, part="rear left light", part_kind="Rear light",
                damage=["Broken lamp"], action="replace", parts_low_usd=0, parts_high_usd=0,
                labour_hours_low=0, labour_hours_high=0, labour_low_usd=0, labour_high_usd=0,
                paint_low_usd=0, paint_high_usd=0, low_usd=0, high_usd=0, reason="r",
            )],
        ))
        session.commit()

    def stored():
        with engine.connect() as db:
            return (
                db.execute(text("SELECT code FROM part_kinds")).scalars().all(),
                db.execute(text("SELECT part_kind FROM part_prices")).scalar_one(),
                db.execute(text("SELECT damage, part_kind FROM damage_rules")).one(),
                db.execute(text("SELECT part_kind, damage FROM cost_lines")).one(),
                db.execute(text("SELECT results FROM assessments")).scalar_one(),
            )

    command.upgrade(config, "head")
    kinds, price, rule, line, upgraded = stored()
    command.downgrade(config, "0008")
    restored = stored()
    engine.dispose()

    assert (kinds, price) == (["rear_light"], "rear_light")
    assert tuple(rule) == ("broken_lamp", "rear_light")
    assert tuple(line) == ("rear_light", ["broken_lamp"])
    assert upgraded["parts"][0]["detections"][0] == {"label": "Rear light", "kind": "rear_light"}
    assert upgraded["damage"]["photos"][0]["detections"][0] == {
        "label": "broken_lamp", "kind": "rear_light"
    }
    assert upgraded["damage"]["damaged_parts"][0] == {
        "kind": "rear_light", "damage": [{"type": "broken_lamp"}]
    }
    assert restored[4] == results
    assert tuple(restored[3]) == ("Rear light", ["Broken lamp"])


def test_0010_keeps_stored_text_as_text_messages_and_back(alembic):
    import json
    import uuid

    from sqlalchemy import text

    command, config = alembic
    command.upgrade(config, "0009")
    engine = create_engine(URL)
    assessment_id, estimate, owner_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    advice = {"source": "template", "note": "No language model is set up."}
    with engine.begin() as db:
        db.execute(OWNER, {"id": owner_id})
        db.execute(
            text(
                "INSERT INTO assessments (id, owner_id, status, stages, lot, results, "
                "attempts, created_at, updated_at) VALUES (:id, :owner, 'done', '{}', '{}', "
                ":results, 0, now(), now())"
            ),
            {"id": assessment_id, "owner": owner_id, "results": json.dumps({"advice": advice})},
        )
        db.execute(
            text(
                "INSERT INTO cost_estimates (id, assessment_id, segment, segment_basis, "
                "low_usd, expected_usd, high_usd, priced_on, warnings, created_at) VALUES "
                "(:estimate, :id, 'mid', 'default', 0, 0, 0, '2026-12-08', "
                "'[\"Lada is not in the catalog\"]', now())"
            ),
            {"estimate": estimate, "id": assessment_id},
        )
        db.execute(
            text(
                "INSERT INTO cost_lines (estimate_id, position, damage, action, parts_low_usd, "
                "parts_high_usd, labour_hours_low, labour_hours_high, labour_low_usd, "
                "labour_high_usd, paint_low_usd, paint_high_usd, low_usd, high_usd, assumed, "
                "uncertain, reason, notes, sources, variants) VALUES (:estimate, 0, '[]', "
                "'replace', "
                "0, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, false, 'Replace: dent', "
                "'[\"No OEM\", \"Price spans a or b\"]', '[]', '[]')"
            ),
            {"estimate": estimate},
        )

    def stored():
        with engine.connect() as db:
            return (
                tuple(db.execute(text("SELECT reason, notes FROM cost_lines")).one()),
                db.execute(text("SELECT warnings FROM cost_estimates")).scalar_one(),
                db.execute(text("SELECT results -> 'advice' -> 'note' FROM assessments"))
                .scalar_one(),
            )

    before = stored()
    command.upgrade(config, "head")
    upgraded = stored()
    command.downgrade(config, "0009")
    restored = stored()
    engine.dispose()

    def message(value):
        return {"code": "text", "params": {"text": value}}

    assert upgraded == (
        (message("Replace: dent"), [message("No OEM"), message("Price spans a or b")]),
        [message("Lada is not in the catalog")],
        message("No language model is set up."),
    )
    assert restored == before


def test_0011_deletes_assessments_without_an_owner(alembic):
    import uuid

    command, config = alembic
    command.upgrade(config, "0010")
    engine = create_engine(URL)
    owner_id = uuid.uuid4()
    with engine.begin() as db:
        db.execute(OWNER, {"id": owner_id})
        for owner in (owner_id, None):
            db.execute(
                text(
                    "INSERT INTO assessments (id, owner_id, status, stages, lot, results, "
                    "attempts, created_at, updated_at) VALUES (:id, :owner, 'done', '{}', "
                    "'{}', '{}', 0, now(), now())"
                ),
                {"id": uuid.uuid4(), "owner": owner},
            )

    command.upgrade(config, "head")
    with engine.connect() as db:
        owners = db.execute(text("SELECT owner_id FROM assessments")).scalars().all()
    engine.dispose()

    assert owners == [owner_id]


def test_0012_drops_the_stub_fields_and_skips_a_damage_stage_without_a_model(alembic):
    import json
    import uuid

    command, config = alembic
    command.upgrade(config, "0011")
    engine = create_engine(URL)
    owner_id = uuid.uuid4()
    vehicle = {"stub": True, "note": "VIN decoding is not implemented yet; using the entered "
               "fields.", "vin": None, "make": "Ford"}
    damage = {"stub": True, "note": "No damage model is configured (vision.damage in "
              "settings.yaml).", "damaged_parts": []}
    results = {
        "photos": [{"photo_id": "a", "view": "exterior", "usable": True}],
        "vehicle": vehicle,
        "damage": damage,
    }
    stages = {"photos": "done", "vehicle": "done", "damage": "done"}
    with engine.begin() as db:
        db.execute(OWNER, {"id": owner_id})
        db.execute(
            text(
                "INSERT INTO assessments (id, owner_id, status, stages, lot, results, "
                "attempts, created_at, updated_at) VALUES (:id, :owner, 'done', :stages, "
                "'{}', :results, 0, now(), now())"
            ),
            {
                "id": uuid.uuid4(),
                "owner": owner_id,
                "stages": json.dumps(stages),
                "results": json.dumps(results),
            },
        )

    def stored():
        with engine.connect() as db:
            return tuple(db.execute(text("SELECT results, stages FROM assessments")).one())

    command.upgrade(config, "head")
    upgraded = stored()
    command.downgrade(config, "0011")
    restored = stored()
    engine.dispose()

    assert upgraded == (
        {"photos": [{"photo_id": "a"}], "vehicle": {"vin": None, "make": "Ford"}},
        {**stages, "damage": "skipped"},
    )
    assert restored == (results, stages)


def test_0013_refuses_a_status_outside_the_list(alembic):
    import uuid

    from sqlalchemy.exc import IntegrityError

    command, config = alembic
    command.upgrade(config, "head")
    engine = create_engine(URL)
    owner_id = uuid.uuid4()
    with engine.begin() as db:
        db.execute(OWNER, {"id": owner_id})
    with pytest.raises(IntegrityError, match="assessments_status_check"), engine.begin() as db:
        db.execute(
            text(
                "INSERT INTO assessments (id, owner_id, status, stages, lot, results, "
                "attempts, created_at, updated_at) VALUES (:id, :owner, 'paused', '{}', "
                "'{}', '{}', 0, now(), now())"
            ),
            {"id": uuid.uuid4(), "owner": owner_id},
        )
    engine.dispose()


def test_0014_turns_run_and_drive_into_a_run_condition_and_back(alembic):
    import json
    import uuid

    command, config = alembic
    command.upgrade(config, "0013")
    engine = create_engine(URL)
    owner_id = uuid.uuid4()
    lots = {True: "run_and_drive", False: "unknown", None: "unknown"}
    with engine.begin() as db:
        db.execute(OWNER, {"id": owner_id})
        for drives in lots:
            db.execute(
                text(
                    "INSERT INTO assessments (id, owner_id, status, stages, lot, results, "
                    "attempts, created_at, updated_at) VALUES (:id, :owner, 'done', '{}', "
                    ":lot, '{}', 0, now(), now())"
                ),
                {
                    "id": uuid.uuid4(),
                    "owner": owner_id,
                    "lot": json.dumps({"run_and_drive": drives}),
                },
            )
        db.execute(text("INSERT INTO price_sources (id, code, title) VALUES (1, 's', 'S')"))
        db.execute(
            text(
                "INSERT INTO hidden_allowances (code, condition, value, min_usd, max_usd, "
                "description, source_id, valid_from) VALUES ('not_running', "
                "'run_and_drive', 'false', 300, 2500, 'x', 1, '2026-01-01')"
            )
        )

    def stored():
        with engine.connect() as db:
            return (
                sorted(
                    json.dumps(lot)
                    for lot in db.execute(text("SELECT lot FROM assessments")).scalars()
                ),
                tuple(db.execute(text("SELECT condition, value FROM hidden_allowances")).one()),
            )

    before = stored()
    command.upgrade(config, "head")
    upgraded = stored()
    command.downgrade(config, "0013")
    restored = stored()
    engine.dispose()

    assert upgraded == (
        sorted(json.dumps({"run_condition": value}) for value in lots.values()),
        ("run_condition", "does_not_start"),
    )
    assert restored[1] == before[1]
    assert restored[0] == sorted(
        json.dumps({"run_and_drive": drives}) for drives in (True, None, None)
    )


def test_0015_renames_the_british_codes_and_back(alembic):
    import json
    import uuid

    command, config = alembic
    command.upgrade(config, "0014")
    engine = create_engine(URL)
    owner_id = uuid.uuid4()
    lot = {"fuel_type": "petrol", "description": "petrol engine"}
    detection = {"label": "Windscreen", "kind": "windscreen", "name": "windscreen"}
    results = {
        "parts": [{"detections": [detection]}],
        "damage": {"damaged_parts": [{"kind": "windscreen", "damage": [{"type": "flat_tyre"}]}]},
        "advice": {"summary": "The windscreen is cracked."},
    }
    with engine.begin() as db:
        db.execute(OWNER, {"id": owner_id})
        db.execute(text("INSERT INTO part_kinds (code, paintable) VALUES ('windscreen', false)"))
        db.execute(
            text(
                "INSERT INTO assessments (id, owner_id, status, stages, lot, results, "
                "attempts, created_at, updated_at) VALUES (:id, :owner, 'done', '{}', "
                ":lot, :results, 0, now(), now())"
            ),
            {
                "id": uuid.uuid4(),
                "owner": owner_id,
                "lot": json.dumps(lot),
                "results": json.dumps(results),
            },
        )

    def stored():
        with engine.connect() as db:
            return (
                tuple(db.execute(text("SELECT lot, results FROM assessments")).one()),
                db.execute(text("SELECT code FROM part_kinds")).scalars().all(),
            )

    command.upgrade(config, "head")
    upgraded = stored()
    command.downgrade(config, "0014")
    restored = stored()
    engine.dispose()

    (new_lot, new_results), kinds = upgraded
    assert new_lot == {"fuel_type": "gas", "description": "petrol engine"}
    assert new_results["parts"][0]["detections"] == [
        {"label": "Windshield", "kind": "windshield", "name": "windshield"}
    ]
    assert new_results["damage"]["damaged_parts"][0]["damage"] == [{"type": "flat_tire"}]
    assert new_results["advice"] == results["advice"]
    assert kinds == ["windshield"]
    assert restored == ((lot, results), ["windscreen"])
