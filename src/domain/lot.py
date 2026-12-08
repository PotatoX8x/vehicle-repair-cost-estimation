"""What the user tells us about a lot: the ``LotInput`` contract.

Every input channel produces this one shape -- the web form today, a browser
extension later -- so the pipeline never cares where the data came from.
Choice fields are enums because the rule base and the cost engine key off
them; free text would never match.
"""

import re
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TitleType(StrEnum):
    CLEAN = "clean"
    SALVAGE = "salvage"
    REBUILT = "rebuilt"
    CERTIFICATE_OF_DESTRUCTION = "certificate_of_destruction"
    NON_REPAIRABLE = "non_repairable"
    PARTS_ONLY = "parts_only"
    JUNK = "junk"
    BILL_OF_SALE = "bill_of_sale"
    OTHER = "other"
    UNKNOWN = "unknown"


class DamageZone(StrEnum):
    FRONT_END = "front_end"
    REAR_END = "rear_end"
    SIDE = "side"
    ALL_OVER = "all_over"
    ROOF = "roof"
    UNDERCARRIAGE = "undercarriage"
    ROLLOVER = "rollover"
    FRAME = "frame"
    WATER_FLOOD = "water_flood"
    FIRE = "fire"
    HAIL = "hail"
    VANDALISM = "vandalism"
    MINOR_DENTS_SCRATCHES = "minor_dents_scratches"
    NORMAL_WEAR = "normal_wear"
    MECHANICAL = "mechanical"
    ELECTRICAL = "electrical"
    BIOHAZARD = "biohazard"
    STRIPPED = "stripped"
    OTHER = "other"
    UNKNOWN = "unknown"


class RunCondition(StrEnum):
    """What the auction found when the car arrived at its yard."""

    # Started, went into gear and moved (Copart Run and Drive, IAAI Run & Drive)
    RUN_AND_DRIVE = "run_and_drive"
    # Started, but was not driven (Copart Engine Start Program, IAAI Starts)
    ENGINE_STARTS = "engine_starts"
    DOES_NOT_START = "does_not_start"
    UNKNOWN = "unknown"


class OdometerStatus(StrEnum):
    ACTUAL = "actual"
    NOT_ACTUAL = "not_actual"
    EXEMPT = "exempt"
    UNKNOWN = "unknown"


class OdometerUnit(StrEnum):
    MILES = "mi"
    KILOMETRES = "km"


class FuelType(StrEnum):
    GAS = "gas"
    DIESEL = "diesel"
    HYBRID = "hybrid"
    PLUG_IN_HYBRID = "plug_in_hybrid"
    ELECTRIC = "electric"
    OTHER = "other"
    UNKNOWN = "unknown"


# Which powertrain figures a fuel type takes; the lot form reads them from GET /reference
NO_ENGINE_FUELS = {FuelType.ELECTRIC}
BATTERY_FUELS = {FuelType.PLUG_IN_HYBRID, FuelType.ELECTRIC}


class Auction(StrEnum):
    COPART = "copart"
    IAAI = "iaai"
    OTHER = "other"


# Labels for the few values whose enum name does not read well on its own
_LABEL_OVERRIDES = {
    "water_flood": "Water / flood",
    "minor_dents_scratches": "Minor dents / scratches",
    "certificate_of_destruction": "Certificate of destruction",
    "bill_of_sale": "Bill of sale only",
    "not_actual": "Not actual",
    "plug_in_hybrid": "Plug-in hybrid",
    "mi": "miles",
    "km": "km",
    "copart": "Copart",
    "iaai": "IAAI",
}


def label(value: StrEnum) -> str:
    """Human-readable label for an enum value, for forms and reports."""
    return _LABEL_OVERRIDES.get(value.value, value.value.replace("_", " ").capitalize())


def choices(enum: type[StrEnum]) -> list[dict[str, str]]:
    """``[{"value", "label"}]`` for every member, in declaration order."""
    return [{"value": member.value, "label": label(member)} for member in enum]


# 17 characters; I, O and Q are never used because they read as 1 and 0
_VIN = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")
_VIN_VALUES = {
    **{str(digit): digit for digit in range(10)},
    **dict(zip("ABCDEFGH", range(1, 9))),
    **dict(zip("JKLMN", range(1, 6))),
    "P": 7,
    "R": 9,
    **dict(zip("STUVWXYZ", range(2, 10))),
}
_VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)


def vin_check_digit_ok(vin: str) -> bool:
    """Whether the 9th character matches the North American check digit.

    Only vehicles built for North America are required to carry one, which is
    nearly every US auction lot; a mismatch elsewhere is a warning, not an error.
    """
    total = sum(_VIN_VALUES[char] * weight for char, weight in zip(vin, _VIN_WEIGHTS))
    remainder = total % 11
    expected = "X" if remainder == 10 else str(remainder)
    return vin[8] == expected


class LotInput(BaseModel):
    """Vehicle and lot details entered by the user. Everything is optional.

    The more is filled in, the better the estimate; the photos alone are
    enough to run the pipeline.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    vin: str | None = Field(default=None, description="17-character VIN.")
    # At most two model years ahead of the day it is checked
    year: int | None = Field(default=None, ge=1950)
    make: str | None = Field(default=None, max_length=40)
    model: str | None = Field(default=None, max_length=60)
    trim: str | None = Field(default=None, max_length=60)
    fuel_type: FuelType = FuelType.UNKNOWN
    engine_volume: float | None = Field(
        default=None, ge=0.5, le=10, description="Liters; not for an electric car."
    )
    battery_kwh: float | None = Field(
        default=None,
        ge=1,
        le=300,
        description="Traction battery; electric and plug-in hybrid only.",
    )

    odometer: int | None = Field(default=None, ge=0, le=2_000_000)
    odometer_unit: OdometerUnit = OdometerUnit.MILES
    odometer_status: OdometerStatus = OdometerStatus.UNKNOWN
    title_type: TitleType = TitleType.UNKNOWN
    primary_damage: DamageZone = DamageZone.UNKNOWN
    secondary_damage: DamageZone | None = None
    run_condition: RunCondition = RunCondition.UNKNOWN
    keys_present: bool | None = None
    airbags_deployed: bool | None = None
    est_retail_value: float | None = Field(default=None, ge=0, le=10_000_000)
    current_bid: float | None = Field(default=None, ge=0, le=10_000_000)
    auction: Auction | None = None
    lot_number: str | None = Field(default=None, max_length=32)
    reference_url: str | None = Field(
        default=None,
        max_length=500,
        pattern=r"^https?://",
        description="Stored as text for the user's reference; never fetched.",
    )
    description: str | None = Field(default=None, max_length=5000)

    # ISO 3166 code of the country the car is to be registered in; without
    # one, no registration rules apply
    destination_country: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")

    @field_validator("vin", mode="before")
    @classmethod
    def _normalise_vin(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip().upper().replace(" ", "").replace("-", "")
            if not value:
                return None
            if not _VIN.fullmatch(value):
                raise ValueError("VIN must be 17 characters: digits and letters except I, O, Q.")
        return value

    @field_validator("year")
    @classmethod
    def _not_far_ahead(cls, value: int | None) -> int | None:
        latest = date.today().year + 2
        if value is not None and value > latest:
            raise ValueError(f"Year must be {latest} or earlier.")
        return value

    @field_validator("make", "model", "trim", "lot_number", "description", "reference_url",
                     mode="before")
    @classmethod
    def _empty_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _powertrain_fits_fuel(self) -> "LotInput":
        if self.engine_volume is not None and self.fuel_type in NO_ENGINE_FUELS:
            raise ValueError("An electric car has no engine volume.")
        if self.battery_kwh is not None and self.fuel_type not in BATTERY_FUELS:
            raise ValueError("Battery capacity is for an electric car or a plug-in hybrid.")
        return self

    def title(self) -> str:
        """Short vehicle name such as ``2019 Toyota Camry SE``, or ``""``."""
        parts = [str(self.year) if self.year else None, self.make, self.model, self.trim]
        return " ".join(part for part in parts if part)


def lot_values(lot: LotInput, condition: str) -> set[str]:
    """The values of a lot field as catalog conditions name them; ``damage`` is the
    primary and the secondary damage."""
    if condition == "damage":
        return {z.value for z in (lot.primary_damage, lot.secondary_damage) if z is not None}
    value = getattr(lot, condition, None)
    if value is None:
        return set()
    if isinstance(value, bool):
        return {"true" if value else "false"}
    return {str(getattr(value, "value", value))}
