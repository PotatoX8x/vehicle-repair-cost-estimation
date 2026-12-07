"""The official NBU rate of the US dollar, for showing estimates in hryvnias.

A day's rate is fetched once and stored. When the NBU cannot be reached, the
latest stored rate is used; without one, amounts are shown in dollars only.
"""

import json
import logging
import urllib.request
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from src.db.catalogue import ExchangeRate

logger = logging.getLogger(__name__)

NBU_ZONE = ZoneInfo("Europe/Kyiv")
NBU_URL = (
    "https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange"
    "?valcode=USD&date={day:%Y%m%d}&json"
)


def fetch_nbu_rate(day: date, timeout: float = 5.0) -> Decimal:
    """UAH per US dollar on ``day``, from the NBU's public API.

    Raises
    ------
    OSError
        The API could not be reached.
    ValueError
        The answer holds no rate.
    """
    with urllib.request.urlopen(NBU_URL.format(day=day), timeout=timeout) as response:
        payload = json.load(response)
    if not payload or "rate" not in payload[0]:
        raise ValueError(f"The NBU gave no dollar rate for {day}")
    return Decimal(str(payload[0]["rate"]))


def kyiv_today() -> date:
    """Today in Kyiv, the day NBU rates are dated by."""
    return datetime.now(NBU_ZONE).date()


def usd_rate(
    sessions: sessionmaker[Session], day: date, fetch: Callable[[date], Decimal] = fetch_nbu_rate
) -> ExchangeRate | None:
    """The dollar rate for ``day``: stored, fetched and stored, or the latest one before it.

    The NBU is asked with no transaction open, so a slow answer holds no connection.
    """
    with sessions() as session:
        stored = session.get(ExchangeRate, day)
    if stored is not None:
        return stored
    try:
        rate = ExchangeRate(rate_date=day, uah_per_usd=fetch(day), source="NBU")
    except (OSError, ValueError) as exc:
        logger.warning("No NBU rate for %s (%s); using the latest stored one", day, exc)
        with sessions() as session:
            return session.scalars(
                select(ExchangeRate)
                .where(ExchangeRate.rate_date < day)
                .order_by(ExchangeRate.rate_date.desc())
                .limit(1)
            ).first()
    with sessions() as session:
        session.add(rate)
        try:
            session.commit()
        except IntegrityError:
            # Another worker stored the day's rate first
            session.rollback()
            return session.get(ExchangeRate, day)
    return rate
