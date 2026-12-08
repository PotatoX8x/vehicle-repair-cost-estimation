"""The cost catalogue as it stands on one day, loaded into memory once per estimate."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db import catalogue as tables


def normalise(text: str | None) -> str | None:
    """Lower case, hyphens as spaces, single spaces: "Mercedes-Benz" -> "mercedes benz"."""
    if not text:
        return None
    return " ".join(text.lower().replace("-", " ").split()) or None


def alternatives(text: str | None) -> list[list[str]]:
    """The words of each ``|``-separated alternative: "a class|a" -> [["a", "class"], ["a"]]."""
    return [words for part in (text or "").split("|") if (words := (normalise(part) or "").split())]


def starts_with(text: str | None, words: list[str]) -> bool:
    return (text or "").split()[: len(words)] == words


def contains_words(text: str | None, words: list[str]) -> bool:
    have = (text or "").split()
    return any(have[i : i + len(words)] == words for i in range(len(have) - len(words) + 1))


@dataclass(frozen=True)
class Vehicle:
    """What the catalogue matches on: the lot's vehicle and its segment."""

    segment: str
    make: str | None = None
    model: str | None = None
    year: int | None = None
    trim: str | None = None

    @classmethod
    def of(
        cls,
        segment: str,
        make: str | None,
        model: str | None,
        year: int | None,
        trim: str | None,
    ) -> "Vehicle":
        return cls(
            segment,
            normalise(make),
            normalise(model),
            year,
            # Trims are often typed into the model field ("A 200 AMG Line")
            normalise(" ".join(filter(None, (model, trim)))),
        )


@dataclass(frozen=True)
class Scope:
    """A group of vehicles; see :class:`src.db.catalogue.VehicleScope`."""

    code: str
    name: str
    segment: str | None = None
    make: str | None = None
    model: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    trim: str | None = None
    import_markup: Decimal | None = None

    def matches(self, vehicle: Vehicle) -> bool:
        if self.segment is not None and self.segment != vehicle.segment:
            return False
        if self.make is not None and (vehicle.make or "").split() not in alternatives(self.make):
            return False
        if self.model is not None and not any(
            starts_with(vehicle.model, words) for words in alternatives(self.model)
        ):
            return False
        if self.year_from is not None or self.year_to is not None:
            if vehicle.year is None:
                return False
            if self.year_from is not None and vehicle.year < self.year_from:
                return False
            if self.year_to is not None and vehicle.year > self.year_to:
                return False
        if self.trim is not None:
            return any(contains_words(vehicle.trim, words) for words in alternatives(self.trim))
        return True

    @property
    def rank(self) -> tuple[int, ...]:
        """Specificity: trim, then years, then model, then make, then segment."""
        years = self.year_from is not None or self.year_to is not None
        return tuple(
            int(bool(value)) for value in (self.trim, years, self.model, self.make, self.segment)
        )


ANY_VEHICLE = (0, 0, 0, 0, 0)


def rank(scope: Scope | None) -> tuple[int, ...]:
    return ANY_VEHICLE if scope is None else scope.rank


class Scoped(Protocol):
    scope: Scope | None


def _code(row: Scoped) -> str:
    return "" if row.scope is None else row.scope.code


def _best[T: Scoped](rows: Iterable[T], vehicle: Vehicle) -> list[T]:
    matching = [row for row in rows if row.scope is None or row.scope.matches(vehicle)]
    if not matching:
        return []
    best = max(rank(row.scope) for row in matching)
    return [row for row in matching if rank(row.scope) == best]


def most_specific[T: Scoped](rows: Iterable[T], vehicle: Vehicle) -> list[T]:
    """The rows whose scope matches ``vehicle`` and is the most specific of those.

    A row without a scope matches any vehicle, at the lowest specificity. When
    scopes of equal specificity match, the rows of the first scope by code are
    kept, so the result never depends on row order (see :func:`passed_over`).
    """
    tied = _best(rows, vehicle)
    first = min((_code(row) for row in tied), default="")
    return [row for row in tied if _code(row) == first]


def passed_over(rows: Iterable[Scoped], vehicle: Vehicle) -> list[Scope]:
    """Scopes as specific as the one :func:`most_specific` picks, whose rows it leaves out.

    The seed refuses two such scopes unless their trims neither hold nor
    overlap each other ("amg line" and "night edition"), so this finds a car
    whose trim names both.
    """
    tied = _best(rows, vehicle)
    first = min((_code(row) for row in tied), default="")
    scopes = {row.scope for row in tied if row.scope is not None and row.scope.code != first}
    return sorted(scopes, key=lambda scope: scope.code)


@dataclass(frozen=True)
class Source:
    code: str
    title: str
    url: str | None = None


@dataclass(frozen=True)
class Range:
    """An amount (dollars or hours) between ``low`` and ``high``, from one source."""

    low: Decimal
    high: Decimal
    source: str


@dataclass(frozen=True)
class Price:
    part_kind: str
    scope: Scope | None
    variant: str | None
    quality: str
    cost: Range
    lead_time_days: int | None = None


@dataclass(frozen=True)
class Time:
    part_kind: str
    operation: str
    scope: Scope | None
    hours: Range


@dataclass(frozen=True)
class Rate:
    work: str
    scope: Scope | None
    usd_per_hour: Range


@dataclass(frozen=True)
class Material:
    """Paint and consumables in dollars per refinishing hour."""

    scope: Scope | None
    usd_per_hour: Range


@dataclass(frozen=True)
class Rule:
    id: int | None
    damage: str
    part_kind: str | None
    min_share: Decimal
    max_share: Decimal | None
    action: str

    def covers(self, share: float) -> bool:
        share = Decimal(str(share))
        return self.min_share <= share and (self.max_share is None or share < self.max_share)


@dataclass(frozen=True)
class Allowance:
    id: int | None
    code: str
    condition: str
    value: str
    scope: Scope | None
    cost: Range
    description: str


@dataclass
class Catalogue:
    """Everything an estimate needs.

    Attributes
    ----------
    priced_on : date
        The day the rows were valid on.
    paintable : dict
        Part kind to whether it is a painted panel.
    segments : set
        Segment codes.
    make_segments : dict
        ``(make, model)`` (lower case, model ``None`` for the whole make) to
        segment code.
    scopes : list
        Every vehicle scope.
    prices, times, rates, materials : list
        Part prices, labour times, labour rates and paint materials, each
        with its scope.
    rules : list
        Damage rules.
    allowances : list
        Allowances for damage the photos cannot show.
    sources : dict
        Source code to source.
    """

    priced_on: date
    paintable: dict[str, bool] = field(default_factory=dict)
    segments: set[str] = field(default_factory=set)
    make_segments: dict[tuple[str, str | None], str] = field(default_factory=dict)
    scopes: list[Scope] = field(default_factory=list)
    prices: list[Price] = field(default_factory=list)
    times: list[Time] = field(default_factory=list)
    rates: list[Rate] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    allowances: list[Allowance] = field(default_factory=list)
    sources: dict[str, Source] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not (self.prices or self.times or self.rules or self.allowances)


def _latest(rows: Iterable[Any], key: Callable[[Any], Any]) -> list[Any]:
    """The row with the latest ``valid_from`` for each key."""
    latest: dict[Any, Any] = {}
    for row in sorted(rows, key=lambda r: r.valid_from):
        latest[key(row)] = row
    return list(latest.values())


def _decimal(value: Any) -> Decimal | None:
    return None if value is None else Decimal(value)


def load_catalogue(session: Session, on: date) -> Catalogue:
    """Read the catalogue rows valid on ``on``.

    Parameters
    ----------
    session : Session
        Database session.
    on : date
        Rows with a later ``valid_from`` are left out; of the rest, the latest
        row for each key is used.

    Returns
    -------
    Catalogue
    """
    sources = {s.id: s for s in session.scalars(select(tables.PriceSource))}
    code = {id_: source.code for id_, source in sources.items()}
    scopes = {
        s.id: Scope(
            s.code,
            s.name,
            s.segment,
            s.make,
            s.model,
            s.year_from,
            s.year_to,
            s.trim,
            _decimal(s.import_markup),
        )
        for s in session.scalars(select(tables.VehicleScope))
    }

    def valid(table) -> Sequence[Any]:
        return session.scalars(select(table).where(table.valid_from <= on)).all()

    def amounts(low, high, source_id) -> Range:
        return Range(Decimal(low), Decimal(high), code[source_id])

    def scope(row) -> Scope | None:
        return scopes.get(row.scope_id)

    prices = _latest(
        valid(tables.PartPrice), lambda p: (p.part_kind, p.scope_id, p.variant, p.quality)
    )
    times = _latest(valid(tables.LabourTime), lambda t: (t.part_kind, t.operation, t.scope_id))
    rates = _latest(valid(tables.LabourRate), lambda r: (r.work, r.scope_id))
    allowances = _latest(valid(tables.HiddenAllowance), lambda a: (a.code, a.scope_id))
    materials = _latest(valid(tables.PaintMaterial), lambda m: m.scope_id)

    return Catalogue(
        priced_on=on,
        sources={s.code: Source(s.code, s.title, s.url) for s in sources.values()},
        paintable={k.code: k.paintable for k in session.scalars(select(tables.PartKind))},
        segments={s.code for s in session.scalars(select(tables.Segment))},
        make_segments={
            (m.make, m.model): m.segment for m in session.scalars(select(tables.MakeSegment))
        },
        scopes=list(scopes.values()),
        prices=[
            Price(
                p.part_kind,
                scope(p),
                p.variant,
                p.quality,
                amounts(p.min_usd, p.max_usd, p.source_id),
                p.lead_time_days,
            )
            for p in prices
        ],
        times=[
            Time(t.part_kind, t.operation, scope(t), amounts(t.min_hours, t.max_hours, t.source_id))
            for t in times
        ],
        rates=[
            Rate(r.work, scope(r), amounts(r.usd_per_hour, r.usd_per_hour, r.source_id))
            for r in rates
        ],
        materials=[
            Material(scope(m), amounts(m.usd_per_hour, m.usd_per_hour, m.source_id))
            for m in materials
        ],
        rules=[
            Rule(
                r.id,
                r.damage,
                r.part_kind,
                Decimal(r.min_share),
                _decimal(r.max_share),
                r.action,
            )
            for r in session.scalars(select(tables.DamageRule))
        ],
        allowances=[
            Allowance(
                a.id,
                a.code,
                a.condition,
                a.value,
                scope(a),
                amounts(a.min_usd, a.max_usd, a.source_id),
                a.description,
            )
            for a in allowances
        ],
    )
