"""A catalogue built by hand for the engine, and an in-memory database for the rest."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from src.cost.catalogue import (
    Allowance,
    Catalogue,
    Material,
    Price,
    Range,
    Rate,
    Rule,
    Scope,
    Time,
)
from src.db.session import create_tables, make_engine, make_session_factory

SEED = Path(__file__).resolve().parents[2] / "costs" / "seed"
DAY = date(2026, 11, 25)

MID = Scope("mid", "Mid-range", segment="mid")
PREMIUM = Scope("premium", "Premium", segment="premium")


def usd(low, high=None, source="shop"):
    return Range(Decimal(str(low)), Decimal(str(low if high is None else high)), source)


def rule(damage, action, kind=None, min_share=0, max_share=None, id_=None):
    return Rule(
        id_,
        damage,
        kind,
        Decimal(str(min_share)),
        None if max_share is None else Decimal(str(max_share)),
        action,
    )


def price(kind, low, high, quality="oem", scope=MID, variant=None, lead=None):
    return Price(kind, scope, variant, quality, usd(low, high), lead)


def time(kind, operation, low, high, scope=None):
    return Time(kind, operation, scope, usd(low, high, "guide"))


def make_catalogue(**overrides) -> Catalogue:
    """Doors (painted) and headlights (not) for a mid-range car, at round numbers."""
    values = dict(
        priced_on=DAY,
        paintable={"door": True, "headlight": False, "bumper": True},
        segments={"mid", "premium"},
        make_segments={
            ("mercedes-benz", None): "premium",
            ("toyota", "land cruiser"): "premium",
            ("toyota", None): "mid",
        },
        scopes=[MID, PREMIUM],
        prices=[
            price("door", 100, 200, "aftermarket"),
            price("door", 400, 500),
            price("headlight", 300, 300),
        ],
        times=[
            time("door", "replace", 2, 3),
            time("door", "repair_light", 1, 2),
            time("door", "repair_heavy", 3, 5),
            time("door", "refinish", 2, 3),
            time("headlight", "replace", 1, 1),
        ],
        rates=[
            Rate("body", None, usd(20, source="garage")),
            Rate("paint", None, usd(30, source="garage")),
        ],
        materials=[Material(None, usd(10, source="garage"))],
        rules=[
            rule("scratch", "refinish"),
            rule("dent", "repair_light", max_share=0.15),
            rule("dent", "repair_heavy", min_share=0.15, max_share=0.35),
            rule("dent", "replace", min_share=0.35),
            rule("dent", "replace", kind="bumper", min_share=0.2),
            rule("crack", "replace"),
            rule("broken_lamp", "replace"),
        ],
        allowances=[
            Allowance(1, "airbags", "airbags_deployed", "true", None, usd(1000, 2000), "Airbags"),
            Allowance(
                2,
                "airbags",
                "airbags_deployed",
                "true",
                PREMIUM,
                usd(3000, 4000),
                "Airbags, premium",
            ),
            Allowance(3, "frame", "damage", "frame", None, usd(1500, 5000), "Frame"),
        ],
    )
    values.update(overrides)
    return Catalogue(**values)


@pytest.fixture
def catalogue() -> Catalogue:
    return make_catalogue()


@pytest.fixture
def sessions():
    engine = make_engine("sqlite:///:memory:")
    create_tables(engine)
    return make_session_factory(engine)
