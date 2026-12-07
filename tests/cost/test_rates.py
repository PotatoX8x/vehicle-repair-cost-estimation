"""The NBU dollar rate: stored once a day, with the latest one as a fallback."""

import io
import json
from datetime import UTC, date, datetime
from decimal import Decimal

from src.cost import rates
from src.cost.rates import fetch_nbu_rate, usd_rate
from src.db.catalogue import ExchangeRate

DAY = date(2026, 11, 25)


def failing(day):
    raise OSError("network down")


def store(sessions, *rows):
    with sessions() as session:
        for day, value in rows:
            session.add(ExchangeRate(rate_date=day, uah_per_usd=Decimal(value), source="NBU"))
        session.commit()


def test_a_fetched_rate_is_stored(sessions):
    rate = usd_rate(sessions, DAY, lambda day: Decimal("41.5"))

    assert rate.uah_per_usd == Decimal("41.5")
    with sessions() as session:
        assert session.get(ExchangeRate, DAY).source == "NBU"


def test_a_stored_rate_is_used_without_fetching(sessions):
    store(sessions, (DAY, "41"))

    assert usd_rate(sessions, DAY, failing).uah_per_usd == 41


def test_when_the_nbu_is_down_the_latest_earlier_rate_is_used(sessions):
    store(sessions, (date(2026, 11, 20), "40"), (date(2026, 11, 23), "41"))

    assert usd_rate(sessions, DAY, failing).rate_date == date(2026, 11, 23)


def test_without_any_rate_there_is_none(sessions):
    assert usd_rate(sessions, DAY, failing) is None


def test_a_rate_another_worker_stored_meanwhile_is_used(sessions):
    def fetch_while_another_worker_stores(day):
        store(sessions, (day, "41.4"))
        return Decimal("41.5")

    rate = usd_rate(sessions, DAY, fetch_while_another_worker_stores)

    assert rate.uah_per_usd == Decimal("41.4")


def test_today_is_the_day_in_kyiv(monkeypatch):
    late_evening_utc = datetime(2026, 11, 25, 23, 30, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return late_evening_utc.astimezone(tz)

    monkeypatch.setattr(rates, "datetime", Clock)

    assert rates.kyiv_today() == date(2026, 11, 26)


def test_the_nbu_answer_is_read(monkeypatch):
    answer = [{"r030": 840, "txt": "Долар США", "rate": 41.2345, "cc": "USD"}]
    seen = []

    def fake_urlopen(url, timeout):
        seen.append(url)
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(rates.urllib.request, "urlopen", fake_urlopen)

    assert fetch_nbu_rate(DAY) == Decimal("41.2345")
    assert "valcode=USD&date=20261125" in seen[0]
