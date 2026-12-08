"""The rule base: importing rules and finding the ones a lot meets."""

import pytest

from src.advice.advisor import Advisor
from src.advice.rules import RuleBase
from src.cost.seed import CatalogueError, import_csv, import_directory
from src.domain.lot import LotInput
from tests.cost.conftest import SEED

HEADER = "code,country,topic,condition,value,text,source_title,source_url,verified_on\n"


def rule(code, condition="", value="", country="UA", topic="title"):
    source = "A source,https://x.org,2026-12-05"
    return f"{code},{country},{topic},{condition},{value},Text of {code},{source}\n"


def rule_base(sessions, *rows):
    with sessions() as session:
        import_csv(session, "advice_rules", HEADER + "".join(rows))
        session.commit()
    return RuleBase(sessions)


def codes(found):
    return [rule["id"] for rule in found]


def test_a_rule_value_must_be_one_its_condition_can_take(sessions):
    text = HEADER + rule("a", "title_type", "salvage|wrecked") + rule("b", "odometer_status")
    with sessions() as session, pytest.raises(CatalogueError) as error:
        import_csv(session, "advice_rules", text)

    assert "value 'wrecked' never matches title_type" in error.value.problems[0]
    assert "a condition needs a value" in error.value.problems[1]


def test_a_rule_applies_to_lots_of_its_country_that_meet_its_condition(sessions):
    rules = rule_base(
        sessions,
        rule("UA-ALL", topic="customs"),
        rule("UA-JUNK", "title_type", "junk|parts_only"),
        rule("UA-FLOOD", "damage", "water_flood", topic="warning"),
        rule("PL-ALL", country="PL", topic="customs"),
    )

    junk = LotInput(
        title_type="parts_only", secondary_damage="water_flood", destination_country="UA"
    )
    clean = LotInput(title_type="clean", destination_country="UA")

    assert codes(rules(junk)) == ["UA-ALL", "UA-JUNK", "UA-FLOOD"]
    assert codes(rules(clean)) == ["UA-ALL"]
    assert codes(rules(LotInput(destination_country="US"))) == []
    assert codes(rules(LotInput())) == []


def test_the_shipped_rules_cover_every_title_type_for_ukraine(sessions):
    with sessions() as session:
        import_directory(session, SEED)
        session.commit()
    rules = RuleBase(sessions)

    for title in ("clean", "salvage", "rebuilt", "certificate_of_destruction", "non_repairable",
                  "parts_only", "junk", "bill_of_sale", "other", "unknown"):
        topics = [r["topic"] for r in rules(LotInput(title_type=title, destination_country="UA"))]
        assert topics.count("title") == 1, title


def test_the_template_quotes_title_and_registration_rules_and_keeps_every_rule(sessions):
    rules = rule_base(
        sessions,
        rule("UA-JUNK", "title_type", "junk"),
        rule("UA-EXPERT", topic="registration"),
        rule("UA-DUTY", topic="customs"),
    )

    result = Advisor(None, rules).advise(LotInput(title_type="junk", destination_country="UA"), {})

    assert [n["rule_id"] for n in result["registration_notes"]] == ["UA-EXPERT", "UA-JUNK"]
    assert codes(result["rules"]) == ["UA-DUTY", "UA-EXPERT", "UA-JUNK"]
