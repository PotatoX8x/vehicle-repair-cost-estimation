from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.dependencies import get_services, get_session
from src.api.limiter import limit, limiter
from src.auth import passwords
from src.container import AppServices
from src.db.catalogue import AdviceRule
from src.domain.lot import (
    BATTERY_FUELS,
    NO_ENGINE_FUELS,
    Auction,
    DamageZone,
    FuelType,
    OdometerStatus,
    OdometerUnit,
    RunCondition,
    TitleType,
    choices,
)
from src.domain.status import STAGES

router = APIRouter(prefix="/v1", tags=["reference"])

def _hex(color: tuple[int, int, int]) -> str:
    red, green, blue = color
    return f"#{red:02x}{green:02x}{blue:02x}"


@router.get("/reference", summary="Choice lists and labels for the lot form and the result view")
@limiter.limit(limit("default"))
def reference(
    request: Request,
    services: Annotated[AppServices, Depends(get_services)],
    session: Annotated[Session, Depends(get_session)],
) -> dict[str, Any]:
    """One source of truth for enums and limits, so the UI never hard-codes them.

    ``countries`` are the ISO 3166 codes the registration rules cover; the UI
    names them.
    """
    settings = services.settings
    vision = settings.vision
    damage_classes = vision.damage.classes if vision.damage else []
    return {
        "title_types": choices(TitleType),
        "damage_zones": choices(DamageZone),
        "odometer_statuses": choices(OdometerStatus),
        "run_conditions": choices(RunCondition),
        "odometer_units": choices(OdometerUnit),
        "auctions": choices(Auction),
        "fuel_types": choices(FuelType),
        "powertrain": {
            "no_engine": sorted(NO_ENGINE_FUELS),
            "battery": sorted(BATTERY_FUELS),
        },
        "countries": list(
            session.scalars(select(AdviceRule.country).distinct().order_by(AdviceRule.country))
        ),
        "stages": [{"name": name, "label": label} for name, label in STAGES],
        "part_colors": {entry.name: _hex(entry.color) for entry in vision.parts.classes},
        "damage_types": [
            {"value": entry.type, "label": entry.name, "color": _hex(entry.color)}
            for entry in damage_classes
        ],
        "limits": settings.api.upload_limits(),
        "password_length": {"min": passwords.MIN_LENGTH, "max": passwords.MAX_LENGTH},
    }
