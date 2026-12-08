"""Estimates read back from their rows."""

import uuid

from src.cost.engine import estimate
from src.cost.records import load_estimate, save_estimate
from src.cost.seed import import_directory
from src.cost.snapshot import load_catalogue
from src.db.models import Assessment
from src.domain.lot import LotInput
from src.domain.status import initial_stages
from tests.conftest import new_owner
from tests.cost.conftest import DAY, SEED

# Replaced, so priced from a part price of the segment's scope
HEADLIGHT = {
    "part": "front left headlight",
    "kind": "headlight",
    "side": "left",
    "end": "front",
    "damage": [{"type": "broken_lamp", "confidence": 0.9}],
    "photos": 1,
    "part_share": 0.3,
}


def stored(sessions, lot):
    assessment_id = uuid.uuid4()
    with sessions() as session:
        import_directory(session, SEED)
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
        result = estimate([HEADLIGHT], lot, load_catalogue(session, DAY))
        save_estimate(session, assessment_id, result)
        session.commit()
    return assessment_id, result


def test_a_stored_estimate_reads_back_as_plain_json_in_dollars(sessions):
    assessment_id, result = stored(sessions, LotInput(make="Mercedes-Benz", est_retail_value=9000))

    with sessions() as session:
        view = load_estimate(session, assessment_id)

    assert view["currency"] == "USD"
    assert (view["low_usd"], view["high_usd"]) == (float(result.low), float(result.high))
    assert view["repair_ratio"] == float(result.repair_ratio)
    assert view["lines"][0]["part"] == "front left headlight"
    assert all(isinstance(amount, float) for amount in view["lines"][0]["labour_usd"])
    assert (view["uah_per_usd"], view["rate_date"]) == (None, None)


def test_scopes_and_sources_are_named_from_the_catalogue(sessions):
    assessment_id, _ = stored(sessions, LotInput(make="Mercedes-Benz"))

    with sessions() as session:
        view = load_estimate(session, assessment_id)

    assert view["lines"][0]["scope"] == {"code": "premium", "name": "Premium vehicles"}
    assert view["sources"][0]["title"] != view["sources"][0]["code"]


def test_an_assessment_without_an_estimate_has_none(sessions):
    with sessions() as session:
        assert load_estimate(session, uuid.uuid4()) is None

