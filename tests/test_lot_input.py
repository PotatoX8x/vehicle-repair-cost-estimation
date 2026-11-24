import pytest
from pydantic import ValidationError

from src.domain.lot import LotInput, TitleType, choices, vin_check_digit_ok


def test_empty_input_is_valid_with_defaults():
    lot = LotInput()

    assert lot.title_type is TitleType.UNKNOWN
    assert lot.destination_country == "UA"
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
