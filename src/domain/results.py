"""What each pipeline stage outputs, as ``assessments.results`` stores it and
the API serves it.

The runner checks every stage's output against its model before passing it
on, so a renamed or missing key fails the stage instead of reaching the next
one as ``None``. The API validates stored results against the same models,
so changing a model means a data migration for the results already stored.
Coordinates are pixels of the stored photo.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from src.domain.messages import Message

Side = Literal["left", "right"]
End = Literal["front", "rear"]
Verdict = Literal["reasonable", "caution", "avoid"]
Level = Literal["low", "medium", "high"]
Point = tuple[float, float]
# x1, y1, x2, y2
Box = tuple[float, float, float, float]
# Low and high
Span = tuple[float, float]


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PhotoCheck(Result):
    photo_id: str


class VehicleIdentity(Result):
    vin: str | None
    vin_check_digit_ok: bool | None
    year: int | None
    make: str | None
    model: str | None
    trim: str | None
    title: str | None


class SubjectVehicle(Result):
    """The vehicle the part and damage models looked at."""

    label: str
    confidence: float
    box: Box
    polygon: list[Point]
    # The region analyzed, the vehicle with a margin
    crop: Box
    # Other vehicles in the photo, ignored
    others: int


class Orientation(Result):
    azimuth: float
    elevation: float
    confidence: float
    sides: list[Side]
    ends: list[End]
    # From the car's center toward its nose, for drawing
    arrow: list[Point]


class PartDetection(Result):
    # Class label shown in the UI
    label: str
    # Code of src/domain/parts.py
    kind: str
    confidence: float
    polygon: list[Point]
    box: Box
    # "front left door"
    name: str
    side: Side | None
    end: End | None
    # The class name and the orientation disagree on the part's side or end
    conflict: bool
    # The part runs out of the photo
    cut: bool


class PhotoParts(Result):
    photo_id: str
    # None when the whole photo was analyzed
    vehicle: SubjectVehicle | None
    detections: list[PartDetection]
    orientation: Orientation | None


class DamageDetection(Result):
    # Damage type code
    label: str
    confidence: float
    polygon: list[Point]
    box: Box
    area: int
    # The part it lies on, from the same photo's part detections; None on no part
    part_index: int | None
    part: str | None
    kind: str | None
    side: Side | None
    end: End | None
    part_cut: bool
    # Share of the damage lying on the part
    on_part: float
    # Share of the part the damage covers
    part_share: float
    # Key of the part instance: its name, or an index while it has no full name
    instance: str | int | None = None
    # Several parts of the photo share that name
    several: bool = False
    # Share of the part all damage of this type on it covers
    type_share: float | None = None


class PhotoDamage(Result):
    photo_id: str
    detections: list[DamageDetection]


class DamageFound(Result):
    type: str
    confidence: float
    share: float


class DamagedPart(Result):
    """One part's damage over every photo it is seen in."""

    part: str | None
    kind: str | None
    side: Side | None
    end: End | None
    damage: list[DamageFound]
    photos: int
    photo_ids: list[str]
    part_share: float
    # Names of less specific entries folded into this one
    merged: list[str]
    # Damage that may belong to this part or to another of the same kind
    ambiguous: bool
    # A part of the same kind it may be the same as, and whether that is settled
    alike: str | None
    alike_firm: bool | None


class DamageResult(Result):
    photos: list[PhotoDamage]
    damaged_parts: list[DamagedPart]


class Scope(Result):
    code: str
    name: str


class CostLine(Result):
    part: str | None
    part_kind: str | None
    action: str
    damage: list[str]
    parts_usd: Span
    labour_hours: Span
    labour_usd: Span
    paint_usd: Span
    low_usd: float
    high_usd: float
    assumed: bool
    uncertain: bool
    reason: Message
    notes: list[Message]
    sources: list[str]
    scope: Scope | None
    variants: list[str]
    lead_time_days: int | None


class PriceSourceRef(Result):
    code: str
    title: str


class CostResult(Result):
    """The stored estimate, amounts in US dollars."""

    currency: Literal["USD"]
    segment: str
    segment_basis: str
    # ISO dates
    priced_on: str
    low_usd: float
    expected_usd: float
    high_usd: float
    retail_value_usd: float | None
    repair_ratio: float | None
    lead_time_days: int | None
    lines: list[CostLine]
    warnings: list[Message]
    sources: list[PriceSourceRef]
    # NBU hryvnias per dollar, for display only
    uah_per_usd: float | None
    rate_date: str | None


class Risk(Result):
    risk: str
    severity: Level


class RegistrationNote(Result):
    note: str
    rule_id: str


class RuleFact(Result):
    id: str
    topic: str
    text: str
    source: str | None
    source_url: str | None
    verified_on: str
    # Applies to every lot of its country, as general information
    general: bool = False


class ModelCall(Result):
    provider: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    # Why the answer was not used
    rejected: str | None


class Advice(Result):
    source: Literal["llm", "template"]
    # None from the template
    verdict: Verdict | None
    # The model's words; None from the template, which sums up the figures in ``outline``
    summary: str | None
    outline: Message | None = None
    reasons: list[str]
    risks: list[Risk]
    registration_notes: list[RegistrationNote]
    likely_hidden_damage: list[str]
    checklist_before_bidding: list[str]
    confidence: Level | None
    # Why the template was used
    note: Message | None
    rules: list[RuleFact]
    calls: list[ModelCall]


class Results(Result):
    """Output of each stage by stage name, ``None`` until the stage has finished."""

    photos: list[PhotoCheck] | None = None
    vehicle: VehicleIdentity | None = None
    parts: list[PhotoParts] | None = None
    damage: DamageResult | None = None
    cost: CostResult | None = None
    advice: Advice | None = None


class OutputMismatch(ValueError):
    """A stage's output does not match its model."""


def stage_output(name: str, output: Any) -> Any:
    """``output`` checked against the model of stage ``name``, in JSON values."""
    try:
        checked = Results.model_validate({name: output})
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise OutputMismatch(
            f"the output does not match its model at {where}: {first['msg']}"
        ) from exc
    return checked.model_dump(mode="json")[name]
