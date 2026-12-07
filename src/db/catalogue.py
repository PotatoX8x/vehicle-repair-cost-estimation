"""The cost catalogue: prices, labour, repair rules and allowances, in US
dollars, and the rules the recommendation relies on.

Rows are loaded from CSV (:mod:`src.cost.seed`). Every amount cites a
``price_sources`` row. Rows that change over time carry ``valid_from``: an
update adds a row, and an estimate uses the latest row valid on its day.

Prices, labour and allowances apply to a ``vehicle_scopes`` row, or to any
vehicle when the scope is empty; for a given vehicle the most specific
matching scope wins (see :class:`VehicleScope`).
"""

from datetime import date
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.db.models import Base, Hours, Money

QUALITIES = ("aftermarket", "used", "oem")
OPERATIONS = ("replace", "repair_light", "repair_heavy", "refinish")
ACTIONS = ("refinish", "repair_light", "repair_heavy", "replace")
WORK = ("body", "paint")
# Lot fields an allowance can depend on; "damage" is the primary or secondary damage
CONDITIONS = ("damage", "airbags_deployed", "run_and_drive", "keys_present", "title_type")
RULE_CONDITIONS = (*CONDITIONS, "odometer_status")
# title: what a US title means; registration: what registering the car needs;
# customs: what clearing it costs; warning: a risk a lot flag points to
TOPICS = ("title", "registration", "customs", "warning")
Share = Numeric(5, 4)


def _one_of(column: str, values: tuple[str, ...], name: str) -> CheckConstraint:
    listed = ", ".join(f"'{value}'" for value in values)
    return CheckConstraint(f"{column} IN ({listed})", name=name)


class PriceSource(Base):
    """Where amounts come from: a shop, a garage, a price list."""

    __tablename__ = "price_sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(64), unique=True)
    title: Mapped[str] = mapped_column(String(200))
    url: Mapped[str | None] = mapped_column(String(500))
    accessed_on: Mapped[date | None] = mapped_column(Date)
    note: Mapped[str | None] = mapped_column(Text)


class PartKind(Base):
    """A kind of part the part model reports (Door, Headlight)."""

    __tablename__ = "part_kinds"

    code: Mapped[str] = mapped_column(String(32), primary_key=True)
    # Painted body panel, refinished after a repair or replacement
    paintable: Mapped[bool] = mapped_column(Boolean)


class Segment(Base):
    """Price class of a vehicle: economy, mid, premium, luxury."""

    __tablename__ = "segments"

    code: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(String(32))
    rank: Mapped[int] = mapped_column(Integer)


class VehicleScope(Base):
    """A group of vehicles that catalogue rows apply to.

    Every match field is optional, and empty means any. Case and hyphens are
    ignored, and ``make``, ``model`` and ``trim`` may list alternatives
    separated by ``|`` ("a class|a"):

    - ``make`` equals the lot's make;
    - ``model`` starts the lot's model, word by word ("a" matches "A 220"
      and "A-Class", not "A6");
    - ``trim`` appears as whole words in the lot's model and trim
      ("amg line");
    - years are inclusive.

    The more fields a scope sets, the more specific it is: trim, then years,
    then model, then make, then segment.
    """

    __tablename__ = "vehicle_scopes"
    __table_args__ = (
        CheckConstraint(
            "year_from IS NULL OR year_to IS NULL OR year_from <= year_to", name="years"
        ),
        CheckConstraint("import_markup IS NULL OR import_markup >= 0", name="markup"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(100))
    segment: Mapped[str | None] = mapped_column(ForeignKey("segments.code"))
    make: Mapped[str | None] = mapped_column(String(80))
    model: Mapped[str | None] = mapped_column(String(120))
    year_from: Mapped[int | None] = mapped_column(Integer)
    year_to: Mapped[int | None] = mapped_column(Integer)
    trim: Mapped[str | None] = mapped_column(String(60))
    # Share added to this scope's own part prices, quoted abroad before
    # shipping and customs (0.3 is 30%)
    import_markup: Mapped[Decimal | None] = mapped_column(Share)


class MakeSegment(Base):
    """The segment of a make, or of the models whose names start with ``model``."""

    __tablename__ = "make_segments"
    __table_args__ = (UniqueConstraint("make", "model", postgresql_nulls_not_distinct=True),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Lower case
    make: Mapped[str] = mapped_column(String(40))
    model: Mapped[str | None] = mapped_column(String(60))
    segment: Mapped[str] = mapped_column(ForeignKey("segments.code"))


class PartPrice(Base):
    """Price of one kind of part, of one quality, for a scope of vehicles.

    A ``variant`` names a version of the part some vehicles of the scope have
    ("matrix LED"); when a scope prices several variants, an estimate spans
    them all. A quality without a row is not available for the scope.
    """

    __tablename__ = "part_prices"
    __table_args__ = (
        UniqueConstraint(
            "part_kind",
            "scope_id",
            "variant",
            "quality",
            "valid_from",
            postgresql_nulls_not_distinct=True,
        ),
        _one_of("quality", QUALITIES, "quality"),
        CheckConstraint("0 <= min_usd AND min_usd <= max_usd", name="range"),
        CheckConstraint("lead_time_days IS NULL OR lead_time_days >= 0", name="lead_time"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    part_kind: Mapped[str] = mapped_column(ForeignKey("part_kinds.code"))
    scope_id: Mapped[int | None] = mapped_column(ForeignKey("vehicle_scopes.id"))
    variant: Mapped[str | None] = mapped_column(String(40))
    quality: Mapped[str] = mapped_column(String(16))
    min_usd: Mapped[Decimal] = mapped_column(Money)
    max_usd: Mapped[Decimal] = mapped_column(Money)
    # Days to get the part, when it has to be ordered
    lead_time_days: Mapped[int | None] = mapped_column(Integer)
    source_id: Mapped[int] = mapped_column(ForeignKey("price_sources.id"))
    valid_from: Mapped[date] = mapped_column(Date)
    # The price as quoted, e.g. "12 500 UAH at 41.20"
    note: Mapped[str | None] = mapped_column(Text)


class LabourTime(Base):
    """Hours one operation on one kind of part takes."""

    __tablename__ = "labour_times"
    __table_args__ = (
        UniqueConstraint(
            "part_kind", "operation", "scope_id", "valid_from", postgresql_nulls_not_distinct=True
        ),
        _one_of("operation", OPERATIONS, "operation"),
        CheckConstraint("0 <= min_hours AND min_hours <= max_hours", name="range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    part_kind: Mapped[str] = mapped_column(ForeignKey("part_kinds.code"))
    operation: Mapped[str] = mapped_column(String(16))
    scope_id: Mapped[int | None] = mapped_column(ForeignKey("vehicle_scopes.id"))
    min_hours: Mapped[Decimal] = mapped_column(Hours)
    max_hours: Mapped[Decimal] = mapped_column(Hours)
    source_id: Mapped[int] = mapped_column(ForeignKey("price_sources.id"))
    valid_from: Mapped[date] = mapped_column(Date)
    note: Mapped[str | None] = mapped_column(Text)


class LabourRate(Base):
    """Price of an hour of body or paint work."""

    __tablename__ = "labour_rates"
    __table_args__ = (
        UniqueConstraint("work", "scope_id", "valid_from", postgresql_nulls_not_distinct=True),
        _one_of("work", WORK, "work"),
        CheckConstraint("usd_per_hour >= 0", name="positive"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    work: Mapped[str] = mapped_column(String(16))
    scope_id: Mapped[int | None] = mapped_column(ForeignKey("vehicle_scopes.id"))
    usd_per_hour: Mapped[Decimal] = mapped_column(Money)
    source_id: Mapped[int] = mapped_column(ForeignKey("price_sources.id"))
    valid_from: Mapped[date] = mapped_column(Date)
    note: Mapped[str | None] = mapped_column(Text)


class PaintMaterial(Base):
    """Paint and consumables per hour of refinishing."""

    __tablename__ = "paint_materials"
    __table_args__ = (
        UniqueConstraint("scope_id", "valid_from", postgresql_nulls_not_distinct=True),
        CheckConstraint("usd_per_hour >= 0", name="positive"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scope_id: Mapped[int | None] = mapped_column(ForeignKey("vehicle_scopes.id"))
    usd_per_hour: Mapped[Decimal] = mapped_column(Money)
    source_id: Mapped[int] = mapped_column(ForeignKey("price_sources.id"))
    valid_from: Mapped[date] = mapped_column(Date)
    note: Mapped[str | None] = mapped_column(Text)


class DamageRule(Base):
    """What a damage type on a part calls for.

    A rule applies when the damage covers ``min_share`` up to, not including,
    ``max_share`` of the part; an empty ``max_share`` runs to the whole part.
    A rule for the part's kind is preferred over one for any kind
    (``part_kind`` empty).
    """

    __tablename__ = "damage_rules"
    __table_args__ = (
        UniqueConstraint("damage", "part_kind", "min_share", postgresql_nulls_not_distinct=True),
        _one_of("action", ACTIONS, "action"),
        CheckConstraint(
            "0 <= min_share AND min_share < 1 "
            "AND (max_share IS NULL OR (min_share < max_share AND max_share < 1))",
            name="share",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Damage type as the damage model names it (Dent)
    damage: Mapped[str] = mapped_column(String(32))
    part_kind: Mapped[str | None] = mapped_column(ForeignKey("part_kinds.code"))
    min_share: Mapped[Decimal] = mapped_column(Share, default=0)
    max_share: Mapped[Decimal | None] = mapped_column(Share)
    action: Mapped[str] = mapped_column(String(16))
    note: Mapped[str | None] = mapped_column(Text)


class HiddenAllowance(Base):
    """Cost of damage photos cannot show, implied by the lot details.

    Applies when the lot's ``condition`` field equals ``value`` (deployed
    airbags: ``airbags_deployed`` = ``true``). Of the rows with one code, the
    one with the most specific matching scope is used.
    """

    __tablename__ = "hidden_allowances"
    __table_args__ = (
        UniqueConstraint("code", "scope_id", "valid_from", postgresql_nulls_not_distinct=True),
        _one_of("condition", CONDITIONS, "condition"),
        CheckConstraint("0 <= min_usd AND min_usd <= max_usd", name="range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(32))
    condition: Mapped[str] = mapped_column(String(32))
    value: Mapped[str] = mapped_column(String(32))
    scope_id: Mapped[int | None] = mapped_column(ForeignKey("vehicle_scopes.id"))
    min_usd: Mapped[Decimal] = mapped_column(Money)
    max_usd: Mapped[Decimal] = mapped_column(Money)
    description: Mapped[str] = mapped_column(Text)
    source_id: Mapped[int] = mapped_column(ForeignKey("price_sources.id"))
    valid_from: Mapped[date] = mapped_column(Date)


class AdviceRule(Base):
    """A fact the recommendation may rely on: what a title means, what
    registration needs, how customs are charged, what a lot flag warns of.

    Applies to lots registered in ``country`` whose ``condition`` field takes
    one of the ``value`` alternatives ("|" between them), or to all of them
    when there is no condition. The language model is given the text and
    cites the rule by its code.
    """

    __tablename__ = "advice_rules"
    __table_args__ = (
        _one_of("condition", RULE_CONDITIONS, "condition"),
        _one_of("topic", TOPICS, "topic"),
        CheckConstraint("(condition IS NULL) = (value IS NULL)", name="condition_value"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(64), unique=True)
    # ISO 3166 code of the country the car is registered in
    country: Mapped[str] = mapped_column(String(2), index=True)
    topic: Mapped[str] = mapped_column(String(16))
    condition: Mapped[str | None] = mapped_column(String(32))
    value: Mapped[str | None] = mapped_column(String(200))
    text: Mapped[str] = mapped_column(Text)
    source_title: Mapped[str] = mapped_column(String(200))
    source_url: Mapped[str] = mapped_column(String(500))
    # When the text was last checked against the source
    verified_on: Mapped[date] = mapped_column(Date)


class ExchangeRate(Base):
    """Official NBU rate of the US dollar, for showing amounts in hryvnias."""

    __tablename__ = "exchange_rates"

    rate_date: Mapped[date] = mapped_column(Date, primary_key=True)
    uah_per_usd: Mapped[Decimal] = mapped_column(Numeric(12, 4))
    source: Mapped[str] = mapped_column(String(32))
