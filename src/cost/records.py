"""Estimates as ``cost_estimates`` and ``cost_lines`` rows: storing them, and
reading them back in the shape the UI and the recommendation take."""

import uuid
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.cost.engine import Estimate
from src.cost.money import cents
from src.db.catalogue import ExchangeRate, PriceSource, VehicleScope
from src.db.models import CostEstimate, CostLine


def save_estimate(
    session: Session,
    assessment_id: uuid.UUID,
    estimate: Estimate,
    rate: ExchangeRate | None = None,
) -> CostEstimate:
    """Store ``estimate`` for the assessment, replacing an earlier one.

    The caller commits.
    """
    earlier = session.scalars(
        select(CostEstimate).where(CostEstimate.assessment_id == assessment_id)
    ).first()
    if earlier is not None:
        session.delete(earlier)
        session.flush()
    record = CostEstimate(
        assessment_id=assessment_id,
        segment=estimate.segment,
        segment_basis=estimate.segment_basis,
        low_usd=estimate.low,
        expected_usd=cents(estimate.expected),
        high_usd=estimate.high,
        retail_value_usd=estimate.retail_value_usd,
        repair_ratio=estimate.repair_ratio,
        uah_per_usd=None if rate is None else rate.uah_per_usd,
        rate_date=None if rate is None else rate.rate_date,
        priced_on=estimate.priced_on,
        warnings=estimate.warnings,
        lines=[
            CostLine(
                position=position,
                part=line.part,
                part_kind=line.part_kind,
                damage=line.damage,
                action=line.action,
                parts_low_usd=cents(line.parts[0]),
                parts_high_usd=cents(line.parts[1]),
                labour_hours_low=line.labour_hours[0],
                labour_hours_high=line.labour_hours[1],
                labour_low_usd=cents(line.labour[0]),
                labour_high_usd=cents(line.labour[1]),
                paint_low_usd=cents(line.paint[0]),
                paint_high_usd=cents(line.paint[1]),
                low_usd=line.low,
                high_usd=line.high,
                assumed=line.assumed,
                uncertain=line.uncertain,
                reason=line.reason,
                notes=line.notes,
                sources=line.sources,
                scope=None if line.scope is None else line.scope.code,
                variants=line.variants,
                lead_time_days=line.lead_time_days,
                rule_id=line.rule_id,
                allowance_id=line.allowance_id,
            )
            for position, line in enumerate(estimate.lines)
        ],
    )
    session.add(record)
    return record


def _money(value: Decimal | None) -> float | None:
    return None if value is None else float(cents(value))


def _line_view(line: CostLine, scope_names: dict[str, str]) -> dict[str, Any]:
    return {
        "part": line.part,
        "part_kind": line.part_kind,
        "action": line.action,
        "damage": line.damage,
        "parts_usd": [_money(line.parts_low_usd), _money(line.parts_high_usd)],
        "labour_hours": [float(line.labour_hours_low), float(line.labour_hours_high)],
        "labour_usd": [_money(line.labour_low_usd), _money(line.labour_high_usd)],
        "paint_usd": [_money(line.paint_low_usd), _money(line.paint_high_usd)],
        "low_usd": _money(line.low_usd),
        "high_usd": _money(line.high_usd),
        "assumed": line.assumed,
        "uncertain": line.uncertain,
        "reason": line.reason,
        "notes": line.notes,
        "sources": line.sources,
        "scope": None
        if line.scope is None
        else {"code": line.scope, "name": scope_names.get(line.scope, line.scope)},
        "variants": line.variants,
        "lead_time_days": line.lead_time_days,
    }


def estimate_view(session: Session, record: CostEstimate) -> dict[str, Any]:
    """The stored estimate as plain JSON values, amounts in US dollars."""
    scopes = {line.scope for line in record.lines if line.scope}
    scope_names = dict(
        session.execute(
            select(VehicleScope.code, VehicleScope.name).where(VehicleScope.code.in_(scopes))
        ).all()
    ) if scopes else {}
    used = sorted({code for line in record.lines for code in line.sources})
    titles = dict(
        session.execute(
            select(PriceSource.code, PriceSource.title).where(PriceSource.code.in_(used))
        ).all()
    ) if used else {}
    days = [line.lead_time_days for line in record.lines if line.lead_time_days is not None]
    return {
        "currency": "USD",
        "segment": record.segment,
        "segment_basis": record.segment_basis,
        "priced_on": record.priced_on.isoformat(),
        "low_usd": _money(record.low_usd),
        "expected_usd": _money(record.expected_usd),
        "high_usd": _money(record.high_usd),
        "retail_value_usd": _money(record.retail_value_usd),
        "repair_ratio": None if record.repair_ratio is None else float(record.repair_ratio),
        "lead_time_days": max(days) if days else None,
        "lines": [_line_view(line, scope_names) for line in record.lines],
        "warnings": record.warnings,
        "sources": [{"code": code, "title": titles.get(code, code)} for code in used],
        "uah_per_usd": None if record.uah_per_usd is None else float(record.uah_per_usd),
        "rate_date": None if record.rate_date is None else record.rate_date.isoformat(),
    }


def load_estimate(session: Session, assessment_id: uuid.UUID) -> dict[str, Any] | None:
    """The assessment's stored estimate as :func:`estimate_view` gives it, if any."""
    record = session.scalars(
        select(CostEstimate).where(CostEstimate.assessment_id == assessment_id)
    ).first()
    return None if record is None else estimate_view(session, record)
