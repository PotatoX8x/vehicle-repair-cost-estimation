"""Pricing damaged parts and lot details against a hand-built catalogue."""

from decimal import Decimal

import pytest

from src.cost.engine import estimate, find_segment, match_rule, price_part
from src.cost.snapshot import Vehicle
from src.domain.lot import LotInput
from src.domain.messages import Code, message
from tests.cost.conftest import make_catalogue, rule

MID_CAR = Vehicle("mid")


def damaged(kind, *damage, part=None, share=0.1, end=None):
    return {
        "part": part or f"front left {kind.lower()}",
        "kind": kind,
        "end": end,
        "damage": [{"type": t, "confidence": c} for t, c in damage],
        "part_share": share,
    }


def test_a_small_dent_is_repaired_and_refinished(catalogue):
    line = price_part(damaged("door", ("dent", 0.9)), catalogue, MID_CAR, 0.5)

    assert line.action == "repair_light"
    assert line.labour_hours == (Decimal(3), Decimal(5)), "1-2 h body and 2-3 h paint"
    assert line.labour == (Decimal(80), Decimal(130))
    assert line.paint == (Decimal(20), Decimal(30))
    assert (line.low, line.high) == (Decimal(100), Decimal(160))
    assert line.sources == ["garage", "guide"]


def test_replacing_spans_the_cheapest_to_the_dearest_quality(catalogue):
    line = price_part(damaged("door", ("crack", 0.9)), catalogue, MID_CAR, 0.5)

    assert line.action == "replace"
    assert line.parts == (Decimal(100), Decimal(500))
    assert (line.low, line.high) == (Decimal(220), Decimal(680))


def test_the_most_severe_action_on_a_part_wins(catalogue):
    line = price_part(damaged("door", ("dent", 0.9), ("crack", 0.8)), catalogue, MID_CAR, 0.5)

    assert line.action == "replace"
    assert line.damage == ["dent", "crack"]


def test_unpainted_parts_are_not_refinished(catalogue):
    line = price_part(damaged("headlight", ("broken_lamp", 0.9)), catalogue, MID_CAR, 0.5)

    assert line.paint == (0, 0)
    assert (line.low, line.high) == (Decimal(320), Decimal(320))


@pytest.mark.parametrize(
    "share, action",
    [(0.1, "repair_light"), (0.15, "repair_heavy"), (0.34, "repair_heavy"), (0.35, "replace")],
)
def test_the_share_of_the_part_a_dent_covers_picks_the_action(catalogue, share, action):
    assert match_rule("dent", "door", share, catalogue.rules).action == action


def test_a_rule_for_the_parts_kind_beats_one_for_any_kind(catalogue):
    assert match_rule("dent", "bumper", 0.25, catalogue.rules).action == "replace"
    assert match_rule("dent", "door", 0.25, catalogue.rules).action == "repair_heavy"


def test_among_equal_rules_the_most_severe_wins():
    rules = [rule("dent", "repair_light"), rule("dent", "replace")]

    assert match_rule("dent", "door", 0.1, rules).action == "replace"


def test_low_confidence_damage_counts_towards_the_high_total_only(catalogue):
    lot = LotInput()
    result = estimate(
        [damaged("door", ("dent", 0.9)), damaged("headlight", ("broken_lamp", 0.3))],
        lot,
        catalogue,
    )

    assert [line.uncertain for line in result.lines] == [False, True]
    assert result.low == Decimal(100)
    assert result.expected == Decimal(130)
    assert result.high == Decimal(160 + 320)


def test_a_firm_damage_decides_over_an_unsure_one_on_the_same_part(catalogue):
    line = price_part(damaged("door", ("dent", 0.9), ("crack", 0.2)), catalogue, MID_CAR, 0.5)

    assert line.action == "repair_light"
    assert not line.uncertain


def test_damage_off_any_part_is_listed_but_not_priced(catalogue):
    entry = {"part": None, "kind": None, "damage": [{"type": "dent", "confidence": 0.9}]}

    line = price_part(entry, catalogue, MID_CAR, 0.5)

    assert line.action == "none"
    assert line.high == 0
    assert line.reason == message(Code.NOT_ON_PART)


def test_missing_prices_are_noted_not_guessed(catalogue):
    line = price_part(damaged("door", ("crack", 0.9)), catalogue, Vehicle("premium"), 0.5)

    assert line.parts == (0, 0)
    assert line.notes == [message(Code.NO_PART_PRICE, kind="door")]
    assert not line.complete


def test_a_damage_without_a_rule_is_noted(catalogue):
    line = price_part(damaged("door", ("flat_tyre", 0.9)), catalogue, MID_CAR, 0.5)

    assert line.action == "none"
    assert line.notes == [message(Code.NO_RULE, damage="flat_tyre", kind="door")]


@pytest.mark.parametrize(
    "make, model, found",
    [
        ("Toyota", "Land Cruiser", ("premium", "model")),
        ("Toyota", "Corolla", ("mid", "make")),
        ("Mercedes Benz", "A 200", ("premium", "make")),
        ("Lada", "Niva", ("mid", "default")),
        (None, None, ("mid", "default")),
    ],
)
def test_the_segment_comes_from_the_model_then_the_make_then_the_default(
    catalogue, make, model, found
):
    assert find_segment(LotInput(make=make, model=model), catalogue, "mid") == found


def test_an_unknown_make_is_priced_as_the_default_with_a_warning(catalogue):
    result = estimate([], LotInput(make="Lada"), catalogue)

    assert result.segment == "mid"
    assert message(Code.MAKE_NOT_IN_CATALOGUE, make="Lada", segment="mid") in result.warnings


def test_deployed_airbags_add_the_allowance_for_the_segment(catalogue):
    mid = estimate([], LotInput(make="Toyota", airbags_deployed=True), catalogue)
    premium = estimate([], LotInput(make="Mercedes-Benz", airbags_deployed=True), catalogue)

    assert [(line.action, line.low, line.high) for line in mid.lines] == [("allowance", 1000, 2000)]
    assert [(line.low, line.high) for line in premium.lines] == [(3000, 4000)]
    assert premium.lines[0].assumed


def test_an_allowance_follows_the_primary_or_secondary_damage(catalogue):
    lot = LotInput(primary_damage="front_end", secondary_damage="frame")

    assert [line.reason for line in estimate([], lot, catalogue).lines] == [
        message(Code.ALLOWANCE, description="Frame")
    ]
    assert estimate([], LotInput(airbags_deployed=False), catalogue).lines == []


def test_a_listed_damage_zone_without_damage_in_the_photos_is_warned_about(catalogue):
    lot = LotInput(primary_damage="rear_end", secondary_damage="side")

    warnings = estimate([damaged("door", ("dent", 0.9))], lot, catalogue).warnings

    assert warnings == [message(Code.ZONE_NOT_SEEN, zone="rear_end")]


def test_damage_at_the_listed_end_counts_by_the_parts_end(catalogue):
    lot = LotInput(primary_damage="rear_end")
    entry = damaged("door", ("dent", 0.9), part="rear left door", end="rear")

    assert estimate([entry], lot, catalogue).warnings == []


def test_the_repair_ratio_compares_the_expected_cost_with_the_retail_value(catalogue):
    result = estimate([damaged("door", ("dent", 0.9))], LotInput(est_retail_value=1300), catalogue)

    assert result.repair_ratio == Decimal("0.1")
    assert estimate([], LotInput(), catalogue).repair_ratio is None


def test_an_empty_catalogue_is_reported():
    result = estimate([], LotInput(), make_catalogue(prices={}, times={}, rules=[], allowances=[]))

    assert message(Code.CATALOGUE_EMPTY) in result.warnings


def test_totals_add_up_the_lines(catalogue):
    result = estimate([damaged("door", ("dent", 0.9))], LotInput(), catalogue)

    assert (result.low, result.expected, result.high) == (100, 130, 160)
    assert result.lines[0].labour == (80, 130)
    assert result.lines[0].sources == ["garage", "guide"]


def test_a_model_row_covers_longer_model_names():
    catalogue = make_catalogue(
        make_segments={
            ("chevrolet", None): "economy",
            ("chevrolet", "silverado"): "mid",
            ("chevrolet", "silverado hd"): "premium",
        }
    )

    assert find_segment(LotInput(make="Chevrolet", model="Silverado 1500"), catalogue, "mid") == (
        "mid",
        "model",
    )
    assert find_segment(
        LotInput(make="Chevrolet", model="Silverado HD 2500"), catalogue, "mid"
    ) == ("premium", "model")
    assert find_segment(LotInput(make="Chevrolet", model="Spark"), catalogue, "mid") == (
        "economy",
        "make",
    )


def test_each_damage_type_is_judged_by_its_own_share(catalogue):
    entry = damaged("door", ("scratch", 0.9), ("dent", 0.9))
    entry["damage"][0]["share"], entry["damage"][1]["share"] = 0.6, 0.05

    line = price_part(entry, catalogue, MID_CAR, 0.5)

    assert line.action == "repair_light"
    assert line.reason == message(
        Code.ACTION_FOR_DAMAGE, action="repair_light", damage="dent", percent=5
    )


def test_a_part_that_may_duplicate_another_counts_towards_the_high_total_only(catalogue):
    entry = {**damaged("door", ("dent", 0.9)), "ambiguous": True}

    line = price_part(entry, catalogue, MID_CAR, 0.5)

    assert line.uncertain
    assert line.notes[0] == message(Code.MAYBE_SAME_PART)


def test_a_refinish_on_an_unpainted_part_leaves_it_as_it_is(catalogue):
    line = price_part(damaged("headlight", ("scratch", 0.9)), catalogue, MID_CAR, 0.5)

    assert (line.action, line.reason, line.high) == ("none", message(Code.NOT_PAINTED_LEFT), 0)


def test_unsure_damage_needing_more_work_adds_the_difference_to_the_high_end(catalogue):
    entry = damaged("door", ("scratch", 0.9), ("dent", 0.3))
    entry["damage"][0]["share"], entry["damage"][1]["share"] = 0.2, 0.5
    refinish = price_part({**entry, "damage": entry["damage"][:1]}, catalogue, MID_CAR, 0.5)
    replace = price_part({**entry, "damage": entry["damage"][1:]}, catalogue, MID_CAR, 0.0)

    result = estimate([entry], LotInput(), catalogue)

    firm, extra = result.lines
    assert (firm.action, firm.uncertain) == ("refinish", False)
    assert (extra.action, extra.uncertain, extra.damage) == ("replace", True, ["dent"])
    assert result.low == refinish.low
    assert result.high == replace.high
    assert extra.reason == message(
        Code.IF_WEAK_DAMAGE_REAL, reason=replace.reason, adds_to="refinish"
    )


def test_unsure_damage_needing_less_work_adds_nothing(catalogue):
    entry = damaged("door", ("dent", 0.9), ("scratch", 0.3), share=0.5)

    assert len(estimate([entry], LotInput(), catalogue).lines) == 1


def test_the_retail_value_is_kept_in_cents_and_a_value_under_a_dollar_gives_no_ratio(catalogue):
    door = [damaged("door", ("dent", 0.9))]

    assert estimate(door, LotInput(est_retail_value=1300.456), catalogue).retail_value_usd == (
        Decimal("1300.46")
    )
    assert estimate(door, LotInput(est_retail_value=0.5), catalogue).repair_ratio is None


def test_the_difference_never_starts_above_where_it_ends(catalogue, monkeypatch):
    from src.cost import engine

    firm = engine.Line(part="front left door", part_kind="door", action="refinish",
                       lump=(Decimal(100), Decimal(900)))
    worst = engine.Line(part="front left door", part_kind="door", action="replace",
                        lump=(Decimal(500), Decimal(1000)))
    monkeypatch.setattr(engine, "price_part", lambda e, c, v, least: worst if least == 0 else firm)
    entry = damaged("door", ("scratch", 0.9), ("dent", 0.3))

    _, extra = engine.price_entry(entry, catalogue, MID_CAR, 0.5)

    assert (extra.low, extra.high) == (Decimal(100), Decimal(100))


def test_of_parts_other_photos_may_show_again_the_costliest_count_firmly(catalogue):
    alike = {"alike": "front door", "alike_firm": 1}
    dented = {**damaged("door", ("dent", 0.9), part="front door", share=0.05), **alike}
    crushed = {**damaged("door", ("dent", 0.9), part="front door", share=0.5), **alike}

    lines = estimate([dented, crushed], LotInput(), catalogue).lines

    assert [(line.action, line.uncertain) for line in lines] == [
        ("repair_light", True), ("replace", False)
    ]


def lamp(photos, kind_of_damage, share=0.05, firm=2):
    return {**damaged("headlight", (kind_of_damage, 0.9), part="headlight", share=share),
            "alike": "headlight", "alike_firm": firm, "photo_ids": photos}


def test_one_part_two_photos_show_alike_is_priced_once(catalogue):
    entries = [lamp(["a"], "broken_lamp", 0.7), lamp(["a"], "scratch"),
               lamp(["b"], "broken_lamp", 0.7), lamp(["b"], "scratch")]

    lines = estimate(entries, LotInput(), catalogue).lines

    firm = sorted(line.damage[0] for line in lines if not line.uncertain)
    assert firm == ["broken_lamp", "scratch"]


def test_the_worst_damage_a_close_up_shows_is_priced_firmly(catalogue):
    entries = [lamp(["front"], "scratch"), lamp(["front"], "scratch"),
               lamp(["close"], "broken_lamp", 0.7)]

    lines = estimate(entries, LotInput(), catalogue).lines

    assert sorted(line.damage[0] for line in lines if not line.uncertain) == [
        "broken_lamp", "scratch"
    ]
