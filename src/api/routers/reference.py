from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request

from src.api.dependencies import get_services
from src.api.limiter import limit, limiter
from src.api.uploads import UploadLimits
from src.auth import passwords
from src.container import AppServices
from src.domain.lot import (
    BATTERY_FUELS,
    NO_ENGINE_FUELS,
    Auction,
    DamageZone,
    FuelType,
    OdometerStatus,
    OdometerUnit,
    TitleType,
    choices,
)
from src.domain.status import STAGES

router = APIRouter(prefix="/v1", tags=["reference"])

# Destination countries the rule base will cover first
COUNTRIES = [
    {"value": "UA", "label": "Ukraine"},
    {"value": "US", "label": "United States"},
    {"value": "PL", "label": "Poland"},
]


def _hex(color: list[int]) -> str:
    red, green, blue = color
    return f"#{red:02x}{green:02x}{blue:02x}"


@router.get("/reference", summary="Choice lists and labels for the lot form and the result view")
@limiter.limit(limit("default"))
def reference(
    request: Request, services: Annotated[AppServices, Depends(get_services)]
) -> dict[str, Any]:
    """One source of truth for enums and limits, so the UI never hard-codes them."""
    vision = services.config.get("vision", {})
    part_classes = (vision.get("parts") or {}).get("classes", [])
    damage_classes = (vision.get("damage") or {}).get("classes", [])
    return {
        "title_types": choices(TitleType),
        "damage_zones": choices(DamageZone),
        "odometer_statuses": choices(OdometerStatus),
        "odometer_units": choices(OdometerUnit),
        "auctions": choices(Auction),
        "fuel_types": choices(FuelType),
        "powertrain": {
            "no_engine": sorted(NO_ENGINE_FUELS),
            "battery": sorted(BATTERY_FUELS),
        },
        "countries": COUNTRIES,
        "stages": [{"name": name, "label": label} for name, label in STAGES],
        "part_colors": {entry["name"]: _hex(entry["color"]) for entry in part_classes},
        "damage_colors": {entry["name"]: _hex(entry["color"]) for entry in damage_classes},
        "limits": asdict(UploadLimits.from_config(services.config)),
        "password_length": {"min": passwords.MIN_LENGTH, "max": passwords.MAX_LENGTH},
    }
