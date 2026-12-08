"""What the service tells people, as codes with parameters.

The backend stores and serves :class:`Message` values; the UI owns the
wording (``web/assets/js/messages.js``), so the service can be shown in
another language without changing what is stored. Parameters are codes
(part kinds, damage types, actions), numbers, or names from the catalogue.
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict


class Code(StrEnum):
    # Verbatim text: catalogue descriptions, and estimates stored before codes
    TEXT = "text"

    # Why a cost line is priced as it is
    NOT_ON_PART = "not_on_part"
    NO_RULE_APPLIES = "no_rule_applies"
    NOT_PAINTED_LEFT = "not_painted_left"
    ACTION_FOR_DAMAGE = "action_for_damage"
    REPLACE_AS_REPAIR_UNPRICED = "replace_as_repair_unpriced"
    REPLACE_CHEAPER = "replace_cheaper"
    IF_WEAK_DAMAGE_REAL = "if_weak_damage_real"
    ALLOWANCE = "allowance"

    # Notes on a cost line
    SCOPES_TIE = "scopes_tie"
    NO_PART_PRICE = "no_part_price"
    SHIPPED_FROM_ABROAD = "shipped_from_abroad"
    PRICE_VARIANTS = "price_variants"
    NO_OEM = "no_oem"
    NO_LABOUR = "no_labour"
    NO_REFINISH = "no_refinish"
    NO_PAINT_MATERIAL = "no_paint_material"
    NOT_PAINTED = "not_painted"
    MAYBE_SAME_PART = "maybe_same_part"
    NO_RULE = "no_rule"

    # Warnings on an estimate
    CATALOGUE_EMPTY = "catalogue_empty"
    MAKE_NOT_IN_CATALOGUE = "make_not_in_catalogue"
    ZONE_NOT_SEEN = "zone_not_seen"

    # The recommendation template
    TEMPLATE_SUMMARY = "template_summary"
    NO_MODEL = "no_model"
    NO_ANSWER = "no_answer"
    ANSWER_REJECTED = "answer_rejected"


type Param = str | int | float | bool | None | list[str] | Message


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: Code
    params: dict[str, Param] = {}


def message(code: Code, **params: Any) -> dict[str, Any]:
    """A message as JSON values, the form it is stored in."""
    return {"code": code.value, "params": params}


def text(value: str) -> dict[str, Any]:
    return message(Code.TEXT, text=value)
