"""The rules a recommendation may cite: the ``advice_rules`` rows that apply to a lot."""

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.db.catalogue import AdviceRule
from src.domain.lot import LotInput, lot_values


def applies(rule: AdviceRule, lot: LotInput) -> bool:
    if rule.condition is None:
        return True
    return bool(set(rule.value.split("|")) & lot_values(lot, rule.condition))


def as_fact(rule: AdviceRule) -> dict[str, Any]:
    """The rule as the language model sees it, and as the recommendation stores it."""
    return {
        "id": rule.code,
        "topic": rule.topic,
        "text": rule.text,
        "source": rule.source_title,
        "source_url": rule.source_url,
        "verified_on": rule.verified_on.isoformat(),
        # Met by every lot of the country: shown to the user, not given to the model
        "general": rule.condition is None,
    }


class RuleBase:
    """Finds the rules for a lot's destination country and details.

    Parameters
    ----------
    sessions : sessionmaker
        Database sessions.
    """

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def __call__(self, lot: LotInput) -> list[dict[str, Any]]:
        if lot.destination_country is None:
            return []
        with self._sessions() as session:
            rules = session.scalars(
                select(AdviceRule)
                .where(AdviceRule.country == lot.destination_country)
                .order_by(AdviceRule.topic, AdviceRule.code)
            )
            return [as_fact(rule) for rule in rules if applies(rule, lot)]
