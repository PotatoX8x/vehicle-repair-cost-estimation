import pytest
from pydantic import ValidationError

from src.cost.coverage import catalogue_problems
from src.settings import VisionSettings


def vision(parts, damage=None):
    block = {"parts": {"weights": "parts.pt", "classes": list(parts)}}
    if damage is not None:
        block["damage"] = {"weights": "damage.pt", "classes": list(damage)}
    return VisionSettings.model_validate(block)


def part(model, kind):
    return {"model": model, "name": model, "kind": kind, "color": [1, 2, 3]}


def damage(model, type_, parts=()):
    return {"model": model, "name": model, "type": type_, "color": [1, 2, 3], "parts": list(parts)}


def test_matching_settings_and_catalogue_have_no_problems():
    settings = vision(
        [part("front_door", "door")], [damage("lamp_broken", "broken_lamp", ["headlight"])]
    )

    assert catalogue_problems(settings, {"door", "headlight"}, {"broken_lamp"}) == []


def test_a_class_without_its_code_is_refused():
    with pytest.raises(ValidationError, match="parts.classes.0.kind"):
        vision([{"model": "front_door", "name": "Front door", "color": [1, 2, 3]}])


@pytest.mark.parametrize(
    "parts, damaged",
    [
        ([part("tail_light", "Rear light")], []),
        ([part("hood", "hood")], [damage("dent", "dent", ["spoiler"])]),
    ],
)
def test_a_kind_the_code_cannot_place_is_refused(parts, damaged):
    with pytest.raises(ValidationError, match="is not in src.domain.parts.PART_KINDS"):
        vision(parts, damaged)


def test_a_class_listed_twice_is_refused():
    with pytest.raises(ValidationError, match="classes listed twice: hood"):
        vision([part("hood", "hood"), part("hood", "hood")])


def test_codes_the_catalogue_lacks_are_reported():
    settings = vision(
        [part("front_door", "door"), part("hood", "hood")],
        [damage("dent", "dent"), damage("tire_flat", "flat_tyre")],
    )

    assert catalogue_problems(settings, {"door"}, {"dent", "scratch"}) == [
        "part kind 'hood' has no row in part_kinds",
        "damage type 'flat_tyre' has no damage rule",
    ]


def test_without_a_damage_model_only_the_parts_are_checked():
    assert catalogue_problems(vision([part("hood", "hood")]), {"hood"}, set()) == []
