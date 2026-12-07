"""The repair cost estimate: damaged parts and lot details in, priced lines out.

Each damaged part becomes one line. Its damage types pick the repair action
through the damage rules, and the most severe action on the part wins
(replace, heavy repair, light repair, refinish). The action is priced as:

- replace: the part, from the cheapest to the dearest available quality and
  variant, plus the hours to replace it;
- repair: the hours of light or heavy body repair;
- refinish: on painted panels, after any of the above, the hours of paint work
  and the paint materials for them.

Prices, labour times and rates come from the most specific vehicle scope that
matches the car. A repair is replaced by a replacement when that costs less.

Lot details add allowances for damage the photos cannot show (deployed
airbags, a frame). Uncertain lines count towards the high total only: damage
detected only with low confidence, a part that may be the same as another
line, and what low-confidence damage would add to a part's firm repair. All
amounts are US dollars.
"""

from dataclasses import dataclass, field, replace
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from src.cost.catalogue import (
    Allowance,
    Catalogue,
    Price,
    Rule,
    Scope,
    Scoped,
    Vehicle,
    most_specific,
    normalise,
    passed_over,
    starts_with,
)
from src.domain.lot import DamageZone, LotInput

SEVERITY = {"refinish": 1, "repair_light": 2, "repair_heavy": 3, "replace": 4}
ACTION_TEXT = {
    "replace": "replace",
    "repair_heavy": "heavy repair",
    "repair_light": "light repair",
    "refinish": "refinish",
}

# Part kinds that show damage in a lot's damage zone
ZONE_KINDS = {
    DamageZone.FRONT_END: {"Hood", "Grille", "Headlight", "Windscreen", "Fender"},
    DamageZone.REAR_END: {"Trunk", "Rear light", "Rear glass", "Quarter panel"},
    DamageZone.SIDE: {
        "Door",
        "Fender",
        "Quarter panel",
        "Rocker panel",
        "Mirror",
        "Window",
        "Wheel",
    },
    DamageZone.ROOF: {"Roof"},
}
ZONE_ENDS = {DamageZone.FRONT_END: "front", DamageZone.REAR_END: "rear"}

ZERO = Decimal(0)
CENT = Decimal("0.01")
# Retail values below this give no repair ratio
MIN_RETAIL = Decimal(1)
Pair = tuple[Decimal, Decimal]


def _cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _money(value: Decimal) -> float:
    return float(_cents(value))


def _add(a: Pair, b: Pair) -> Pair:
    return a[0] + b[0], a[1] + b[1]


@dataclass
class Line:
    """One priced repair. Amounts are low and high ends of a range."""

    part: str | None
    part_kind: str | None
    action: str
    damage: list[str] = field(default_factory=list)
    parts: Pair = (ZERO, ZERO)
    labour_hours: Pair = (ZERO, ZERO)
    labour: Pair = (ZERO, ZERO)
    paint: Pair = (ZERO, ZERO)
    # An amount not split into parts, labour and paint: an allowance, or what
    # low-confidence damage would add to a part's firm repair
    lump: Pair = (ZERO, ZERO)
    assumed: bool = False
    uncertain: bool = False
    reason: str = ""
    notes: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    # The most specific scope among the catalogue rows that priced the line
    scope: Scope | None = None
    variants: list[str] = field(default_factory=list)
    lead_time_days: int | None = None
    # Every amount the action needs was in the catalogue
    complete: bool = True
    rule_id: int | None = None
    allowance_id: int | None = None

    # Each amount is rounded to cents first, so the stored lines add up to the total
    @property
    def low(self) -> Decimal:
        return sum((_cents(pair[0]) for pair in self._amounts()), ZERO)

    @property
    def high(self) -> Decimal:
        return sum((_cents(pair[1]) for pair in self._amounts()), ZERO)

    def _amounts(self) -> tuple[Pair, ...]:
        return self.parts, self.labour, self.paint, self.lump

    @property
    def expected(self) -> Decimal:
        return (self.low + self.high) / 2

    def use_scope(self, scope: Scope | None) -> None:
        if scope is not None and (self.scope is None or scope.rank > self.scope.rank):
            self.scope = scope

    def to_dict(self) -> dict[str, Any]:
        return {
            "part": self.part,
            "part_kind": self.part_kind,
            "action": self.action,
            "damage": self.damage,
            "parts_usd": [_money(v) for v in self.parts],
            "labour_hours": [float(v) for v in self.labour_hours],
            "labour_usd": [_money(v) for v in self.labour],
            "paint_usd": [_money(v) for v in self.paint],
            "low_usd": _money(self.low),
            "high_usd": _money(self.high),
            "assumed": self.assumed,
            "uncertain": self.uncertain,
            "reason": self.reason,
            "notes": self.notes,
            "sources": self.sources,
            "scope": None
            if self.scope is None
            else {"code": self.scope.code, "name": self.scope.name},
            "variants": self.variants,
            "lead_time_days": self.lead_time_days,
        }


@dataclass
class Estimate:
    segment: str
    segment_basis: str
    priced_on: date
    lines: list[Line]
    warnings: list[str]
    retail_value_usd: Decimal | None = None
    source_titles: dict[str, str] = field(default_factory=dict)

    @property
    def low(self) -> Decimal:
        return sum((line.low for line in self.lines if not line.uncertain), ZERO)

    @property
    def expected(self) -> Decimal:
        return sum((line.expected for line in self.lines if not line.uncertain), ZERO)

    @property
    def high(self) -> Decimal:
        return sum((line.high for line in self.lines), ZERO)

    @property
    def repair_ratio(self) -> Decimal | None:
        if self.retail_value_usd is None or self.retail_value_usd < MIN_RETAIL:
            return None
        return (self.expected / self.retail_value_usd).quantize(Decimal("0.0001"))

    @property
    def lead_time_days(self) -> int | None:
        days = [line.lead_time_days for line in self.lines if line.lead_time_days is not None]
        return max(days) if days else None

    def to_dict(self) -> dict[str, Any]:
        used = sorted({code for line in self.lines for code in line.sources})
        return {
            "currency": "USD",
            "segment": self.segment,
            "segment_basis": self.segment_basis,
            "priced_on": self.priced_on.isoformat(),
            "low_usd": _money(self.low),
            "expected_usd": _money(self.expected),
            "high_usd": _money(self.high),
            "retail_value_usd": (
                None if self.retail_value_usd is None else _money(self.retail_value_usd)
            ),
            "repair_ratio": None if self.repair_ratio is None else float(self.repair_ratio),
            "lead_time_days": self.lead_time_days,
            "lines": [line.to_dict() for line in self.lines],
            "warnings": self.warnings,
            "sources": [{"code": c, "title": self.source_titles.get(c, c)} for c in used],
        }


def find_segment(lot: LotInput, catalogue: Catalogue, default: str) -> tuple[str, str]:
    """The vehicle's segment and how it was found: ``model``, ``make`` or ``default``.

    A model row applies when its name starts the lot's model, word by word
    ("silverado" covers "Silverado 1500"); the longest such name wins.
    """
    make, model = normalise(lot.make), normalise(lot.model)
    if not make:
        return default, "default"
    rows = [
        (normalise(n), s) for (m, n), s in catalogue.make_segments.items() if normalise(m) == make
    ]
    models = [
        (name.split(), segment)
        for name, segment in rows
        if name and starts_with(model, name.split())
    ]
    if models:
        return max(models, key=lambda item: len(item[0]))[1], "model"
    for name, segment in rows:
        if name is None:
            return segment, "make"
    return default, "default"


def match_rule(damage: str, kind: str, share: float, rules: list[Rule]) -> Rule | None:
    """The rule for a damage type on a kind of part covering ``share`` of it.

    A rule for the part's own kind beats one for any kind; among equals the
    most severe action wins.
    """
    matching = [
        rule
        for rule in rules
        if rule.damage == damage and rule.part_kind in (kind, None) and rule.covers(share)
    ]
    if not matching:
        return None
    own = [rule for rule in matching if rule.part_kind == kind]
    return max(own or matching, key=lambda rule: SEVERITY[rule.action])


def _labour(
    line: Line, kind: str, operation: str, work: str, vehicle: Vehicle, catalogue: Catalogue
) -> Pair | None:
    """Add the hours and cost of one operation to ``line``; its hours, or None if unpriced."""
    times = _pick(
        line,
        [t for t in catalogue.times if t.part_kind == kind and t.operation == operation],
        vehicle,
    )
    rates = _pick(line, [r for r in catalogue.rates if r.work == work], vehicle)
    if not times or not rates:
        return None
    time, rate = times[0], rates[0]
    hours = (time.hours.low, time.hours.high)
    line.labour_hours = _add(line.labour_hours, hours)
    line.labour = _add(
        line.labour, (hours[0] * rate.usd_per_hour.low, hours[1] * rate.usd_per_hour.high)
    )
    line.sources += [time.hours.source, rate.usd_per_hour.source]
    line.use_scope(time.scope)
    line.use_scope(rate.scope)
    return hours


def _pick[T: Scoped](line: Line, rows: list[T], vehicle: Vehicle) -> list[T]:
    """:func:`most_specific`, noting on ``line`` the equally specific scopes it passed over."""
    chosen = most_specific(rows, vehicle)
    skipped = passed_over(rows, vehicle)
    if chosen and skipped:
        others = ", ".join(scope.name for scope in skipped)
        used = chosen[0].scope.name if chosen[0].scope else "general prices"
        note = f"The car matches {used} and {others} equally; {used} is used"
        if note not in line.notes:
            line.notes.append(note)
    return chosen


def _shipped(price: Price) -> Decimal:
    """Factor for shipping and customs, when the price's scope quotes prices abroad."""
    if price.scope is None or price.scope.import_markup is None:
        return Decimal(1)
    return 1 + price.scope.import_markup


def _part_price(line: Line, kind: str, vehicle: Vehicle, catalogue: Catalogue) -> None:
    prices = _pick(line, [p for p in catalogue.prices if p.part_kind == kind], vehicle)
    if not prices:
        line.complete = False
        line.notes.append(
            f"No price for a {kind.lower()} for this vehicle; the part may be hard to source"
        )
        return
    line.parts = (
        min(p.cost.low * _shipped(p) for p in prices),
        max(p.cost.high * _shipped(p) for p in prices),
    )
    for scope in sorted({p.scope for p in prices if _shipped(p) != 1}, key=lambda s: s.code):
        markup = scope.import_markup * 100
        line.notes.append(f"Parts shipped from abroad: +{markup:.0f}% ({scope.name})")
    line.sources += [p.cost.source for p in prices]
    for price in prices:
        line.use_scope(price.scope)
    line.variants = sorted({p.variant for p in prices if p.variant})
    if len(line.variants) > 1:
        line.notes.append("Price spans " + " or ".join(line.variants))
    if "oem" not in {p.quality for p in prices}:
        line.notes.append("OEM not available; used and aftermarket only")
    days = [p.lead_time_days for p in prices if p.lead_time_days is not None]
    line.lead_time_days = max(days) if days else None


def price_action(action: str, kind: str, vehicle: Vehicle, catalogue: Catalogue) -> Line:
    """The parts, labour and paint of one action on one kind of part."""
    line = Line(part=None, part_kind=kind, action=action)
    if action == "replace":
        _part_price(line, kind, vehicle, catalogue)
    if action != "refinish" and _labour(line, kind, action, "body", vehicle, catalogue) is None:
        line.complete = False
        line.notes.append(f"No {ACTION_TEXT[action]} time or body rate for {kind.lower()}")

    if catalogue.paintable.get(kind, False):
        hours = _labour(line, kind, "refinish", "paint", vehicle, catalogue)
        if hours is None:
            line.complete = False
            line.notes.append(f"No refinish time or paint rate for {kind.lower()}")
        elif not (materials := _pick(line, catalogue.materials, vehicle)):
            line.complete = False
            line.notes.append("No paint material price")
        else:
            material = materials[0]
            price = material.usd_per_hour
            line.paint = (hours[0] * price.low, hours[1] * price.high)
            line.sources.append(price.source)
            line.use_scope(material.scope)
    elif action == "refinish":
        line.notes.append(f"{kind} is not painted")
    line.sources = sorted(set(line.sources))
    return line


def price_part(
    entry: dict[str, Any], catalogue: Catalogue, vehicle: Vehicle, min_confidence: float
) -> Line:
    """Price one entry of the damage summary (see :func:`src.vision.damage.summarise`).

    Only the damage detected with at least ``min_confidence`` is priced, or all
    of it when none is; :func:`price_entry` adds what the rest may cost.
    """
    part, kind = entry.get("part"), entry.get("kind")
    types = [d["type"] for d in entry["damage"]]
    if part is None or kind is None:
        return Line(
            part=None,
            part_kind=None,
            action="none",
            damage=types,
            reason="Damage not on a detected part, not priced",
        )

    firm = [d for d in entry["damage"] if d["confidence"] >= min_confidence]
    considered = firm or entry["damage"]
    damage = [d["type"] for d in considered]
    # A part a photo could not name may be one already priced: count it as unsure
    unsure = not firm or bool(entry.get("ambiguous"))
    notes = []
    if entry.get("ambiguous"):
        notes.append(
            "May be the same part as another line, or one more of its kind; the photos cannot tell"
        )

    chosen: Rule | None = None
    cause: dict[str, Any] = considered[0]
    for item in considered:
        share = item.get("share", entry.get("part_share", 0.0))
        rule = match_rule(item["type"], kind, share, catalogue.rules)
        if rule is None:
            notes.append(f"No rule for {item['type'].lower()} on {kind.lower()}")
        elif chosen is None or SEVERITY[rule.action] > SEVERITY[chosen.action]:
            chosen, cause = rule, item
    if chosen is None or (chosen.action == "refinish" and not catalogue.paintable.get(kind)):
        return Line(
            part=part,
            part_kind=kind,
            action="none",
            damage=damage,
            uncertain=unsure,
            reason="No repair rule applies" if chosen is None else "Not painted; left as it is",
            notes=notes,
            rule_id=None if chosen is None else chosen.id,
        )

    line = price_action(chosen.action, kind, vehicle, catalogue)
    share = cause.get("share", entry.get("part_share", 0.0))
    covering = f"{cause['type'].lower()} covering {round(share * 100)}% of the part"
    reason = f"{ACTION_TEXT[chosen.action].capitalize()}: {covering}"
    if chosen.action in ("repair_light", "repair_heavy"):
        alternative = price_action("replace", kind, vehicle, catalogue)
        repair = ACTION_TEXT[chosen.action]
        if alternative.complete and not line.complete:
            reason = f"Replace: {covering}; a {repair} of a {kind.lower()} cannot be priced"
            line = alternative
        elif line.complete and alternative.complete and alternative.expected < line.expected:
            reason = f"Replace: {covering}; cheaper than a {repair} (about ${line.expected:,.0f})"
            line = alternative
    return replace(
        line,
        part=part,
        damage=damage,
        uncertain=unsure,
        reason=reason,
        notes=notes + line.notes,
        rule_id=chosen.id,
    )


def price_entry(
    entry: dict[str, Any], catalogue: Catalogue, vehicle: Vehicle, min_confidence: float
) -> list[Line]:
    """The line of one summary entry, and what its low-confidence damage may add.

    When damage detected with low confidence would need more work than the
    confident damage on the same part (an unsure dent big enough to replace a
    scratched door), an uncertain second line holds the difference, so the
    high total prices the more severe action.
    """
    line = price_part(entry, catalogue, vehicle, min_confidence)
    weak = [d for d in entry["damage"] if d["confidence"] < min_confidence]
    if line.part is None or not weak or len(weak) == len(entry["damage"]):
        return [line]
    worst = price_part(entry, catalogue, vehicle, 0.0)
    if SEVERITY.get(worst.action, 0) <= SEVERITY.get(line.action, 0):
        return [line]
    high = max(worst.high - line.high, ZERO)
    # The more severe action can start dearer yet run cheaper at the top
    extra = (min(max(worst.low - line.low, ZERO), high), high)
    if high == ZERO:
        return [line]
    above = ACTION_TEXT.get(line.action, "line above")
    return [
        line,
        Line(
            part=line.part,
            part_kind=line.part_kind,
            action=worst.action,
            damage=[d["type"] for d in weak],
            lump=extra,
            uncertain=True,
            reason=f"{worst.reason}, if the low-confidence damage is real; "
            f"the amount is what it adds to the {above}",
            notes=[note for note in worst.notes if note not in line.notes],
            sources=worst.sources,
            scope=worst.scope,
            variants=worst.variants,
            rule_id=worst.rule_id,
        ),
    ]


def settle_alike(
    entries: list[dict[str, Any]], catalogue: Catalogue, vehicle: Vehicle, min_confidence: float
) -> list[dict[str, Any]]:
    """Count only as many parts of an ``alike`` group firmly as surely differ.

    The summary marks same-named parts that several photos may show again
    (see :func:`src.vision.damage.summarise`); ``alike_firm`` of them surely
    differ. They are kept firm rank by rank: the costliest part of any
    photo, then the costliest second part of any photo, and so on. No photo
    shows more than the car has, so each amount kept is at most what the
    car's part of that rank costs, and one part seen twice is not counted
    twice. The rest are marked ``ambiguous``.
    """
    groups: dict[str, list[int]] = {}
    for index, entry in enumerate(entries):
        if entry.get("alike") and not entry.get("ambiguous"):
            groups.setdefault(entry["alike"], []).append(index)
    settled = list(entries)
    for indices in groups.values():
        lines = {i: price_part(entries[i], catalogue, vehicle, min_confidence) for i in indices}
        # Firm lines first, then the dearest
        order = {i: (lines[i].uncertain, -lines[i].expected, i) for i in indices}
        by_photo: dict[str, list[int]] = {}
        for i in indices:
            for photo in entries[i].get("photo_ids") or [f"entry {i}"]:
                by_photo.setdefault(photo, []).append(i)
        ranked = [sorted(members, key=order.__getitem__) for members in by_photo.values()]
        firm: set[int] = set()
        for place in range(entries[indices[0]]["alike_firm"]):
            options = [m[place] for m in ranked if len(m) > place and m[place] not in firm]
            if options:
                firm.add(min(options, key=order.__getitem__))
        for i in indices:
            if i not in firm:
                settled[i] = {**entries[i], "ambiguous": True}
    return settled


def lot_values(lot: LotInput, condition: str) -> set[str]:
    """The values of a lot field as catalogue conditions name them; ``damage`` is the
    primary and the secondary damage."""
    if condition == "damage":
        return {z.value for z in (lot.primary_damage, lot.secondary_damage) if z is not None}
    value = getattr(lot, condition, None)
    if value is None:
        return set()
    if isinstance(value, bool):
        return {"true" if value else "false"}
    return {str(getattr(value, "value", value))}


def allowances_for(lot: LotInput, catalogue: Catalogue, vehicle: Vehicle) -> list[Line]:
    """Lines for the allowances whose condition the lot meets, one per code.

    Of the rows with one code, the one with the most specific matching scope
    is used.
    """
    by_code: dict[str, list[Allowance]] = {}
    for allowance in catalogue.allowances:
        if allowance.value.lower() in lot_values(lot, allowance.condition):
            by_code.setdefault(allowance.code, []).append(allowance)
    lines = []
    for code in sorted(by_code):
        line = Line(part=None, part_kind=None, action="allowance", assumed=True)
        rows = _pick(line, by_code[code], vehicle)
        if not rows:
            continue
        chosen = rows[0]
        lines.append(
            replace(
                line,
                lump=(chosen.cost.low, chosen.cost.high),
                reason=chosen.description,
                sources=[chosen.cost.source],
                scope=chosen.scope,
                allowance_id=chosen.id,
            )
        )
    return lines


def zone_warnings(lot: LotInput, damaged_parts: list[dict[str, Any]]) -> list[str]:
    """Damage zones the lot lists that no damaged part in the photos falls into."""
    warnings = []
    for zone in (lot.primary_damage, lot.secondary_damage):
        if zone not in ZONE_KINDS:
            continue
        kinds, end = ZONE_KINDS[zone], ZONE_ENDS.get(zone)
        seen = any(
            entry.get("kind") in kinds or (end is not None and entry.get("end") == end)
            for entry in damaged_parts
            if entry.get("part") is not None
        )
        if not seen:
            name = zone.value.replace("_", " ")
            warnings.append(
                f"The lot lists {name} damage, but no damage was found there in the photos; "
                "the estimate may be missing it"
            )
    return warnings


def estimate(
    damaged_parts: list[dict[str, Any]],
    lot: LotInput,
    catalogue: Catalogue,
    *,
    default_segment: str = "mid",
    min_confidence: float = 0.5,
) -> Estimate:
    """Estimate the repair cost of one vehicle.

    Parameters
    ----------
    damaged_parts : list[dict]
        The damage stage's per-part summary (``part``, ``kind``, ``end``,
        ``damage`` types with confidence, ``part_share``, ``ambiguous``,
        ``alike``; see :func:`settle_alike`).
    lot : LotInput
        The lot details: make, model, year and trim pick the catalogue rows;
        damage zones, airbags and the like pick allowances.
    catalogue : Catalogue
        Prices valid on the day of the estimate.
    default_segment : str
        Segment for makes the catalogue does not list.
    min_confidence : float
        Damage detected with less confidence counts towards the high total
        only (see :func:`price_entry`).

    Returns
    -------
    Estimate
    """
    segment, basis = find_segment(lot, catalogue, default_segment)
    vehicle = Vehicle.of(segment, lot.make, lot.model, lot.year, lot.trim)
    warnings = []
    if catalogue.empty:
        warnings.append("The cost catalogue is empty; load it with python -m src.cost seed")
    if basis == "default" and lot.make:
        warnings.append(f"{lot.make} is not in the catalogue; priced as {segment}")

    lines = [
        line
        for entry in settle_alike(damaged_parts, catalogue, vehicle, min_confidence)
        for line in price_entry(entry, catalogue, vehicle, min_confidence)
    ]
    lines += allowances_for(lot, catalogue, vehicle)
    warnings += zone_warnings(lot, damaged_parts)
    return Estimate(
        segment=segment,
        segment_basis=basis,
        priced_on=catalogue.priced_on,
        lines=lines,
        warnings=warnings,
        retail_value_usd=(
            None if lot.est_retail_value is None else _cents(Decimal(str(lot.est_retail_value)))
        ),
        source_titles={code: source.title for code, source in catalogue.sources.items()},
    )
