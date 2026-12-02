"""The NBU dollar rate: stored once a day, with the latest one as a fallback."""

import io
import json
from datetime import date
from decimal import Decimal

from src.cost import rates
from src.cost.rates import fetch_nbu_rate, usd_rate
from src.db.catalogue import ExchangeRate

DAY = date(2026, 11, 25)


def failing(day):
    raise OSError("network down")


def test_a_fetched_rate_is_stored(sessions):
    with sessions() as session:
        rate = usd_rate(session, DAY, lambda day: Decimal("41.5"))
        session.commit()

        assert rate.uah_per_usd == Decimal("41.5")
        assert session.get(ExchangeRate, DAY).source == "NBU"


def test_a_stored_rate_is_used_without_fetching(sessions):
    with sessions() as session:
        session.add(ExchangeRate(rate_date=DAY, uah_per_usd=Decimal("41"), source="NBU"))
        session.commit()

        assert usd_rate(session, DAY, failing).uah_per_usd == 41


def test_when_the_nbu_is_down_the_latest_earlier_rate_is_used(sessions):
    with sessions() as session:
        for day, value in [(date(2026, 11, 20), "40"), (date(2026, 11, 23), "41")]:
            session.add(ExchangeRate(rate_date=day, uah_per_usd=Decimal(value), source="NBU"))
        session.commit()

        rate = usd_rate(session, DAY, failing)

    assert rate.rate_date == date(2026, 11, 23)


def test_without_any_rate_there_is_none(sessions):
    with sessions() as session:
        assert usd_rate(session, DAY, failing) is None


def test_the_nbu_answer_is_read(monkeypatch):
    answer = [{"r030": 840, "txt": "Долар США", "rate": 41.2345, "cc": "USD"}]
    seen = []

    def fake_urlopen(url, timeout):
        seen.append(url)
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(rates.urllib.request, "urlopen", fake_urlopen)

    assert fetch_nbu_rate(DAY) == Decimal("41.2345")
    assert "valcode=USD&date=20261125" in seen[0]
