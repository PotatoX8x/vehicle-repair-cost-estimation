"""Vehicle scopes: which catalogue rows price a given car, and what follows from them."""

from decimal import Decimal

import pytest

from src.cost.engine import estimate, price_action, price_part
from src.cost.snapshot import Material, Rate, Scope, Vehicle, most_specific
from src.domain.lot import LotInput
from src.domain.messages import Code, message
from tests.cost.conftest import MID, PREMIUM, make_catalogue, price, rule, time, usd

A_CLASS = Scope(
    "a-class",
    "A-Class 2018-2025",
    make="Mercedes-Benz",
    model="A-Class",
    year_from=2018,
    year_to=2025,
)
AMG_LINE = Scope("amg-line", "AMG Line", make="mercedes-benz", trim="amg line")
CHARGER = Scope(
    "charger", "Dodge Charger", make="dodge", model="charger", import_markup=Decimal("0.3")
)


def car(make=None, model=None, year=None, trim=None, segment="premium"):
    return Vehicle.of(segment, make, model, year, trim)


A200 = car("Mercedes-Benz", "A-Class", 2021, "A 200 AMG Line")


def damaged(kind, damage, share=0.5):
    return {
        "part": f"front {kind.lower()}",
        "kind": kind,
        "damage": [{"type": damage, "confidence": 0.9}],
        "part_share": share,
    }


@pytest.mark.parametrize(
    "vehicle, matches",
    [
        (A200, True),
        (car("mercedes benz", "a class", 2018), True),
        (car("Mercedes-Benz", "A-Class", 2026), False),
        (car("Mercedes-Benz", "A-Class"), False),
        (car("Mercedes-Benz", "C-Class", 2021), False),
    ],
)
def test_a_scope_matches_make_model_and_years(vehicle, matches):
    assert A_CLASS.matches(vehicle) is matches


def test_a_trim_matches_text_in_the_model_or_the_trim():
    assert AMG_LINE.matches(car("Mercedes-Benz", "A-Class", trim="A 200 AMG Line saloon"))
    assert AMG_LINE.matches(car("Mercedes-Benz", "A 200 AMG Line"))
    assert not AMG_LINE.matches(car("Mercedes-Benz", "A-Class", trim="A 180 Sport"))


def test_a_segment_scope_matches_only_its_segment():
    assert PREMIUM.matches(car(segment="premium"))
    assert not PREMIUM.matches(car(segment="mid"))


def test_trim_beats_years_beats_model_beats_make_beats_segment():
    scopes = [
        PREMIUM,
        Scope("make", "make", make="mercedes-benz"),
        Scope("model", "model", make="mercedes-benz", model="a-class"),
        A_CLASS,
        AMG_LINE,
    ]

    assert sorted(scopes, key=lambda s: s.rank) == scopes


def test_the_most_specific_matching_rows_win():
    rows = [
        price("bumper", 1, 2, scope=PREMIUM),
        price("bumper", 3, 4, scope=A_CLASS),
        price("bumper", 5, 6, scope=None),
    ]

    assert [r.cost.low for r in most_specific(rows, A200)] == [3]
    assert [r.cost.low for r in most_specific(rows, car("BMW", segment="premium"))] == [1]
    assert [r.cost.low for r in most_specific(rows, car(segment="economy"))] == [5]


def test_a_price_spans_every_variant_of_the_part():
    catalogue = make_catalogue(
        prices=[
            price("headlight", 300, 300, scope=PREMIUM),
            price("headlight", 350, 500, scope=A_CLASS, variant="halogen"),
            price("headlight", 1400, 1900, scope=A_CLASS, variant="multibeam LED"),
        ]
    )

    line = price_part(damaged("headlight", "broken_lamp"), catalogue, A200, 0.5)

    assert line.parts == (350, 1900)
    assert line.variants == ["halogen", "multibeam LED"]
    assert message(Code.PRICE_VARIANTS, variants=["halogen", "multibeam LED"]) in line.notes
    assert line.scope == A_CLASS


def test_a_scoped_trim_part_is_priced_for_that_trim():
    catalogue = make_catalogue(
        prices=[
            price("door", 400, 500, scope=PREMIUM),
            price("door", 900, 1400, scope=AMG_LINE, variant="AMG"),
        ]
    )

    assert price_action("replace", "door", A200, catalogue).parts == (900, 1400)
    assert price_action("replace", "door", car("Mercedes-Benz", "A-Class"), catalogue).parts == (
        400,
        500,
    )


def test_a_missing_oem_quality_is_noted():
    catalogue = make_catalogue(prices=[price("door", 100, 200, "used", scope=PREMIUM)])

    line = price_action("replace", "door", A200, catalogue)

    assert message(Code.NO_OEM) in line.notes
    assert line.complete


def test_an_import_markup_raises_its_own_scopes_prices_and_lead_times_add_up():
    catalogue = make_catalogue(
        scopes=[MID, CHARGER],
        prices=[
            price("door", 100, 200, "used", scope=CHARGER, lead=30),
            price("door", 400, 500, scope=CHARGER, lead=45),
        ],
    )
    charger = car("Dodge", "Charger", 2019, segment="mid")

    line = price_action("replace", "door", charger, catalogue)

    assert line.parts == (Decimal(130), Decimal(650))
    assert line.lead_time_days == 45
    assert message(Code.SHIPPED_FROM_ABROAD, percent=30, scope="Dodge Charger") in line.notes
    assert line.scope == CHARGER
    assert (
        estimate(
            [damaged("door", "crack")], LotInput(make="Dodge", model="Charger"), catalogue
        ).lead_time_days
        == 45
    )


def test_scoped_labour_times_and_rates_win():
    tesla = Scope("model-3", "Model 3", make="tesla", model="model 3")
    catalogue = make_catalogue(
        scopes=[MID, tesla],
        times=[time("headlight", "replace", 1, 1), time("headlight", "replace", 2, 3, tesla)],
        rates=[Rate("body", None, usd(20)), Rate("body", tesla, usd(30))],
    )

    line = price_action("replace", "headlight", car("Tesla", "Model 3", segment="mid"), catalogue)

    assert line.labour_hours == (2, 3)
    assert line.labour == (60, 90)


def test_a_repair_becomes_a_replacement_when_that_is_cheaper():
    catalogue = make_catalogue(prices=[price("door", 10, 20, "aftermarket")])

    line = price_part(damaged("door", "dent", share=0.2), catalogue, Vehicle("mid"), 0.5)

    assert line.action == "replace"
    repair = price_action("repair_heavy", "door", Vehicle("mid"), catalogue)
    assert line.reason == message(
        Code.REPLACE_CHEAPER,
        damage="dent", percent=20, repair="repair_heavy", repair_usd=round(repair.expected),
    )


def test_a_repair_stays_when_replacing_costs_more(catalogue):
    line = price_part(damaged("door", "dent", share=0.2), catalogue, Vehicle("mid"), 0.5)

    assert line.action == "repair_heavy"


def test_a_repair_stays_when_the_replacement_cannot_be_priced():
    catalogue = make_catalogue(prices=[])

    line = price_part(damaged("door", "dent", share=0.2), catalogue, Vehicle("mid"), 0.5)

    assert line.action == "repair_heavy"
    assert line.notes == []


def test_an_allowance_for_the_vehicles_scope_beats_the_general_one(catalogue):
    lot = LotInput(make="Mercedes-Benz", airbags_deployed=True)

    (line,) = estimate([], lot, catalogue).lines

    assert (line.low, line.high) == (3000, 4000)
    assert line.scope == PREMIUM


def test_lines_report_their_scope_variants_and_lead_time():
    catalogue = make_catalogue(
        prices=[price("door", 400, 500, scope=A_CLASS, variant="AMG", lead=10)]
    )
    lot = LotInput(make="Mercedes-Benz", model="A-Class", year=2021)

    (line,) = estimate([damaged("door", "crack")], lot, catalogue).lines

    assert (line.scope.code, line.scope.name) == ("a-class", "A-Class 2018-2025")
    assert (line.variants, line.lead_time_days) == (["AMG"], 10)


@pytest.mark.parametrize(
    "model, matches",
    [("A 220", True), ("A-Class", True), ("A 35 AMG", True), ("A6", False), ("CLA 250", False)],
)
def test_a_model_matches_the_start_of_the_lots_model_word_by_word(model, matches):
    scope = Scope("a", "A", make="mercedes-benz|mercedes", model="a class|a")

    assert scope.matches(car("Mercedes", model)) is matches


def test_a_trim_matches_whole_words_only():
    gt = Scope("gt", "GT", trim="gt")

    assert gt.matches(car("VW", "Golf", trim="GT"))
    assert not gt.matches(car("VW", "Golf", trim="GTI"))


def test_equally_specific_scopes_resolve_by_code_not_by_row_order():
    first = Scope("a-first", "First", make="tesla")
    second = Scope("b-second", "Second", make="tesla")
    rows = [price("door", 2, 2, scope=second), price("door", 1, 1, scope=first)]

    assert [r.cost.low for r in most_specific(rows, car("Tesla"))] == [1]
    assert [r.cost.low for r in most_specific(rows[::-1], car("Tesla"))] == [1]


def test_a_repair_that_cannot_be_priced_becomes_a_replacement():
    catalogue = make_catalogue(rules=[rule("dent", "repair_light")])

    line = price_part(damaged("headlight", "dent", share=0.05), catalogue, Vehicle("mid"), 0.5)

    assert line.action == "replace"
    assert line.reason == message(
        Code.REPLACE_AS_REPAIR_UNPRICED,
        damage="dent", percent=5, repair="repair_light", kind="headlight",
    )
    assert line.high > 0


def test_paint_materials_can_be_scoped():
    catalogue = make_catalogue(
        scopes=[MID, AMG_LINE],
        materials=[Material(None, usd(10)), Material(AMG_LINE, usd(25))],
    )

    line = price_action("refinish", "door", A200, catalogue)

    assert line.paint == (50, 75)


def test_line_amounts_are_rounded_to_cents_before_adding_up():
    catalogue = make_catalogue(
        rates=[Rate("body", None, usd("20.333")), Rate("paint", None, usd(30))]
    )

    line = price_action("repair_light", "door", Vehicle("mid"), catalogue)

    assert line.labour == (Decimal("80.333"), Decimal("130.666"))
    assert (line.low, line.high) == (Decimal("100.33"), Decimal("160.67"))


def test_a_trim_may_list_alternatives():
    amg = Scope("amg", "AMG", make="mercedes-benz", trim="amg line|amg")

    assert amg.matches(car("Mercedes-Benz", "C 300", trim="AMG Line"))
    assert amg.matches(car("Mercedes-Benz", "C 43 AMG"))
    assert not amg.matches(car("Mercedes-Benz", "C 300", trim="Avantgarde"))


def test_an_import_markup_leaves_prices_from_other_scopes_as_they_are():
    catalogue = make_catalogue(
        scopes=[MID, CHARGER],
        prices=[price("door", 100, 200), price("bumper", 300, 400, scope=CHARGER)],
    )
    charger = car("Dodge", "Charger", 2019, segment="mid")

    door = price_action("replace", "door", charger, catalogue)

    assert door.parts == (100, 200)
    assert not any(note["code"] == Code.SHIPPED_FROM_ABROAD for note in door.notes)
    assert price_action("replace", "bumper", charger, catalogue).parts == (390, 520)


def test_a_price_picked_between_two_equally_specific_scopes_says_so():
    night = Scope("night", "Night Edition", make="mercedes-benz", trim="night edition")
    catalogue = make_catalogue(
        scopes=[MID, AMG_LINE, night],
        prices=[price("door", 100, 200, scope=AMG_LINE), price("door", 300, 400, scope=night),
                price("bumper", 500, 600, scope=AMG_LINE)],
    )
    both = car("Mercedes-Benz", "A-Class", 2021, "A 200 AMG Line Night Edition")
    note = message(Code.SCOPES_TIE, used="AMG Line", others=["Night Edition"])

    door = price_action("replace", "door", both, catalogue)

    assert door.parts == (100, 200)
    assert note in door.notes
    assert note not in price_action("replace", "bumper", both, catalogue).notes
    assert note not in price_action("replace", "door", A200, catalogue).notes
