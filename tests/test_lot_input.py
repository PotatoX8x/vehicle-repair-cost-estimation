import pytest
from pydantic import ValidationError

from src.domain.lot import FuelType, LotInput, TitleType, choices, vin_check_digit_ok


def test_empty_input_is_valid_with_defaults():
    lot = LotInput()

    assert lot.title_type is TitleType.UNKNOWN
    assert lot.destination_country is None
    assert lot.title() == ""


def test_vin_is_normalised():
    assert LotInput(vin=" 1hgcm82633a004352 ").vin == "1HGCM82633A004352"


@pytest.mark.parametrize("vin", ["123", "1HGCM82633A00435O", "1HGCM82633A0043521"])
def test_bad_vin_is_rejected(vin):
    with pytest.raises(ValidationError):
        LotInput(vin=vin)


def test_blank_strings_become_none():
    lot = LotInput(vin="", make="  ", description="")

    assert lot.vin is None and lot.make is None and lot.description is None


def test_the_fuel_type_is_unknown_until_given():
    assert LotInput().fuel_type is FuelType.UNKNOWN


def test_an_electric_car_takes_a_battery_capacity():
    lot = LotInput(fuel_type="electric", battery_kwh=75)

    assert lot.battery_kwh == 75 and lot.engine_volume is None


def test_an_electric_car_with_an_engine_volume_is_refused():
    with pytest.raises(ValidationError, match="no engine volume"):
        LotInput(fuel_type="electric", engine_volume=2.0)


def test_a_plug_in_hybrid_takes_both_an_engine_volume_and_a_battery():
    lot = LotInput(fuel_type="plug_in_hybrid", engine_volume=2.5, battery_kwh=18.1)

    assert (lot.engine_volume, lot.battery_kwh) == (2.5, 18.1)


@pytest.mark.parametrize("fuel", ["petrol", "diesel", "hybrid", "unknown"])
def test_a_battery_capacity_without_a_plug_is_refused(fuel):
    with pytest.raises(ValidationError, match="Battery capacity"):
        LotInput(fuel_type=fuel, battery_kwh=1.5)


def test_check_digit():
    assert vin_check_digit_ok("1HGCM82633A004352")
    assert not vin_check_digit_ok("1HGCM82643A004352")


def test_reference_url_must_be_http():
    with pytest.raises(ValidationError):
        LotInput(reference_url="file:///etc/passwd")


def test_title_joins_known_parts():
    assert LotInput(year=2020, make="Tesla", model="Model 3").title() == "2020 Tesla Model 3"


def test_choices_have_readable_labels():
    labels = {item["value"]: item["label"] for item in choices(TitleType)}

    assert labels["non_repairable"] == "Non repairable"
    assert labels["bill_of_sale"] == "Bill of sale only"


def test_the_year_bound_follows_the_day_it_is_checked(monkeypatch):
    import src.domain.lot as lot

    def on(year):
        class Day(lot.date):
            @classmethod
            def today(cls):
                return lot.date(year, 6, 1)

        monkeypatch.setattr(lot, "date", Day)

    on(2026)
    with pytest.raises(ValidationError, match="2028 or earlier"):
        LotInput(year=2029)
    on(2040)

    assert LotInput(year=2042).year == 2042
