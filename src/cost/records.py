"""Storing an estimate as ``cost_estimates`` and ``cost_lines`` rows."""

import uuid
from decimal import ROUND_HALF_UP, Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.cost.engine import Estimate
from src.db.catalogue import ExchangeRate
from src.db.models import CostEstimate, CostLine


def _cents(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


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
        expected_usd=_cents(estimate.expected),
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
                parts_low_usd=_cents(line.parts[0]),
                parts_high_usd=_cents(line.parts[1]),
                labour_hours_low=line.labour_hours[0],
                labour_hours_high=line.labour_hours[1],
                labour_low_usd=_cents(line.labour[0]),
                labour_high_usd=_cents(line.labour[1]),
                paint_low_usd=_cents(line.paint[0]),
                paint_high_usd=_cents(line.paint[1]),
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
