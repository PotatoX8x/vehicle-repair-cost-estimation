"""The cost stage: estimate from the seeded catalog, stored as rows and returned."""

import uuid
from decimal import Decimal

from sqlalchemy import select

from src.cost.seed import import_directory
from src.db.models import Assessment, CostEstimate, CostLine
from src.domain.lot import LotInput
from src.domain.status import initial_stages
from src.pipeline.context import PipelineContext
from src.pipeline.stages import CostStage
from tests.conftest import new_owner
from tests.cost.conftest import DAY, SEED

DAMAGE = {
    "damaged_parts": [
        {
            "part": "rear left door",
            "kind": "door",
            "side": "left",
            "end": "rear",
            "damage": [{"type": "dent", "confidence": 0.82}],
            "photos": 1,
            "part_share": 0.12,
        }
    ]
}


def context(sessions, lot):
    assessment_id = uuid.uuid4()
    with sessions() as session:
        session.add(
            Assessment(
                id=assessment_id,
                owner_id=new_owner(session),
                status="running",
                stages=initial_stages(),
                lot={},
                results={},
            )
        )
        import_directory(session, SEED)
        session.commit()
    return PipelineContext(assessment_id, lot, [], results={"damage": DAMAGE})


def stage(sessions):
    return CostStage(sessions, fetch_rate=lambda day: Decimal("41.5"), today=lambda: DAY)


def test_the_estimate_is_stored_and_returned_with_the_dollar_rate(sessions):
    ctx = context(sessions, LotInput(make="Mercedes-Benz", airbags_deployed=True))

    out = stage(sessions).run(ctx)

    assert out["segment"] == "premium"
    assert [line["action"] for line in out["lines"]] == ["repair_light", "allowance"]
    assert out["uah_per_usd"] == 41.5 and out["rate_date"] == "2026-11-25"
    with sessions() as session:
        record = session.scalars(select(CostEstimate)).one()
        assert record.assessment_id == ctx.assessment_id
        assert float(record.expected_usd) == out["expected_usd"]
        assert [line.part for line in record.lines] == ["rear left door", None]
        assert record.lines[0].rule_id is not None
        assert record.lines[1].allowance_id is not None and record.lines[1].assumed


def test_running_again_replaces_the_estimate(sessions):
    ctx = context(sessions, LotInput())

    stage(sessions).run(ctx)
    stage(sessions).run(ctx)

    with sessions() as session:
        assert len(session.scalars(select(CostEstimate)).all()) == 1
        assert len(session.scalars(select(CostLine)).all()) == 1


def test_without_damaged_parts_only_allowances_are_priced(sessions):
    ctx = context(sessions, LotInput(run_condition="does_not_start"))
    ctx.results = {"damage": {"photos": [], "damaged_parts": []}}

    out = stage(sessions).run(ctx)

    assert [line["action"] for line in out["lines"]] == ["allowance"]
