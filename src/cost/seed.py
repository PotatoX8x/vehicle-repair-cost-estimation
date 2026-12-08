"""Loading the cost catalog from CSV files, one per table.

Rows refer to each other by code, never by database id (``source`` is a
``price_sources.code``, ``scope`` a ``vehicle_scopes.code``), so the same
files load into any database. Each table has a natural key: a row whose key
exists updates that row, and any other row is added. Rows of the database that
a file does not list are reported as stale, and removed only when pruning,
which makes the database equal the files.

Every row is validated before anything is written: one bad row fails the
whole import, and the error names the file and the line.
"""

import csv
import io
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.cost.snapshot import alternatives
from src.db import catalogue as tables
from src.domain.lot import DamageZone, OdometerStatus, RunCondition, TitleType
from src.domain.repair import ACTIONS

Usd = Decimal
Share = Decimal

# The values each allowance or rule condition can take, as the lot gives them
CONDITION_VALUES: dict[str, set[str]] = {
    "damage": {zone.value for zone in DamageZone},
    "title_type": {title.value for title in TitleType},
    "airbags_deployed": {"true", "false"},
    "run_condition": {condition.value for condition in RunCondition},
    "keys_present": {"true", "false"},
    "odometer_status": {status.value for status in OdometerStatus},
}


def _lower(value: str | None) -> str | None:
    return None if value is None else value.lower()


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _Range(_Row):
    bounds: ClassVar[tuple[str, str]] = ("min_usd", "max_usd")

    @model_validator(mode="after")
    def _ordered(self):
        low, high = (getattr(self, name) for name in self.bounds)
        if low > high:
            raise ValueError(f"{self.bounds[0]} is above {self.bounds[1]}")
        return self


class SourceRow(_Row):
    code: str = Field(max_length=64)
    title: str = Field(max_length=200)
    url: str | None = Field(default=None, max_length=500)
    accessed_on: date | None = None
    note: str | None = None


class PartKindRow(_Row):
    code: str = Field(max_length=32)
    paintable: bool


class SegmentRow(_Row):
    code: str = Field(max_length=16)
    name: str = Field(max_length=32)
    rank: int


class ScopeRow(_Row):
    code: str = Field(max_length=64)
    name: str = Field(max_length=100)
    segment: str | None = None
    # Alternatives separated by "|"
    make: str | None = Field(default=None, max_length=80)
    model: str | None = Field(default=None, max_length=120)
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    year_to: int | None = Field(default=None, ge=1900, le=2100)
    trim: str | None = Field(default=None, max_length=60)
    import_markup: Decimal | None = Field(default=None, ge=0, le=5, decimal_places=4)

    @field_validator("make", "model", "trim")
    @classmethod
    def _lowercase(cls, value: str | None) -> str | None:
        return _lower(value)

    @field_validator("make", "model", "trim")
    @classmethod
    def _lists_names(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None and not alternatives(value):
            raise ValueError(f"{info.field_name} lists no names")
        return value

    @model_validator(mode="after")
    def _years(self):
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("year_from is after year_to")
        return self

    @model_validator(mode="after")
    def _names_vehicles(self):
        fields = ("segment", "make", "model", "year_from", "year_to", "trim")
        if not any(getattr(self, field) for field in fields):
            raise ValueError("a scope names no segment, make, model, years or trim")
        return self


class MakeSegmentRow(_Row):
    make: str = Field(max_length=40)
    model: str | None = Field(default=None, max_length=60)
    segment: str

    @field_validator("make", "model")
    @classmethod
    def _lowercase(cls, value: str | None) -> str | None:
        return _lower(value)


class PartPriceRow(_Range):
    part_kind: str
    scope: str | None = None
    variant: str | None = Field(default=None, max_length=40)
    quality: Literal[*tables.QUALITIES]
    min_usd: Usd = Field(ge=0, decimal_places=2)
    max_usd: Usd = Field(ge=0, decimal_places=2)
    lead_time_days: int | None = Field(default=None, ge=0)
    source: str
    valid_from: date
    note: str | None = None


class LabourTimeRow(_Range):
    bounds = ("min_hours", "max_hours")
    part_kind: str
    operation: Literal[*ACTIONS]
    scope: str | None = None
    min_hours: Decimal = Field(ge=0, decimal_places=2)
    max_hours: Decimal = Field(ge=0, decimal_places=2)
    source: str
    valid_from: date
    note: str | None = None


class LabourRateRow(_Row):
    work: Literal[*tables.WORK]
    scope: str | None = None
    usd_per_hour: Usd = Field(ge=0, decimal_places=2)
    source: str
    valid_from: date
    note: str | None = None


class PaintMaterialRow(_Row):
    scope: str | None = None
    usd_per_hour: Usd = Field(ge=0, decimal_places=2)
    source: str
    valid_from: date
    note: str | None = None


class DamageRuleRow(_Row):
    damage: str = Field(max_length=32)
    part_kind: str | None = None
    # A rule that runs to the whole part leaves max_share empty
    min_share: Share = Field(default=Decimal(0), ge=0, lt=1, decimal_places=4)
    max_share: Share | None = Field(default=None, gt=0, lt=1, decimal_places=4)
    action: Literal[*ACTIONS]
    note: str | None = None

    @model_validator(mode="after")
    def _ordered(self):
        if self.max_share is not None and self.min_share >= self.max_share:
            raise ValueError("min_share must be below max_share")
        return self


class AllowanceRow(_Range):
    code: str = Field(max_length=32)
    condition: Literal[*tables.CONDITIONS]
    value: str = Field(max_length=32)
    scope: str | None = None
    min_usd: Usd = Field(ge=0, decimal_places=2)
    max_usd: Usd = Field(ge=0, decimal_places=2)
    description: str
    source: str
    valid_from: date

    @model_validator(mode="after")
    def _known_value(self):
        allowed = CONDITION_VALUES[self.condition]
        if self.value not in allowed:
            raise ValueError(
                f"value '{self.value}' never matches {self.condition}; "
                f"use one of {', '.join(sorted(allowed))}"
            )
        return self


class AdviceRuleRow(_Row):
    code: str = Field(max_length=64)
    country: str = Field(pattern=r"^[A-Z]{2}$")
    topic: Literal[*tables.TOPICS]
    condition: Literal[*tables.RULE_CONDITIONS] | None = None
    # Alternatives separated by "|"
    value: str | None = Field(default=None, max_length=200)
    text: str
    source_title: str = Field(max_length=200)
    source_url: str = Field(max_length=500, pattern=r"^https?://")
    verified_on: date

    @model_validator(mode="after")
    def _known_values(self):
        if (self.condition is None) != (self.value is None):
            raise ValueError("a condition needs a value, and a value a condition")
        if self.condition is None:
            return self
        allowed = CONDITION_VALUES[self.condition]
        values = [v.strip() for v in self.value.split("|")]
        unknown = [v for v in values if v not in allowed]
        if unknown:
            raise ValueError(
                f"value '{'|'.join(unknown)}' never matches {self.condition}; "
                f"use {', '.join(sorted(allowed))}"
            )
        self.value = "|".join(values)
        return self


@dataclass(frozen=True)
class TableSpec:
    """How one CSV file maps onto one table."""

    model: type
    row: type[_Row]
    key: tuple[str, ...]
    # Columns that name a row of another table, to that table
    refers: dict[str, type] = field(default_factory=dict)


SOURCE = {"source": tables.PriceSource}
SCOPE = {"scope": tables.VehicleScope}
# Tables referred to by an integer id; others are referred to by their code
BY_ID = (tables.PriceSource, tables.VehicleScope)
# In an order that resolves references
TABLES: dict[str, TableSpec] = {
    "price_sources": TableSpec(tables.PriceSource, SourceRow, ("code",)),
    "part_kinds": TableSpec(tables.PartKind, PartKindRow, ("code",)),
    "segments": TableSpec(tables.Segment, SegmentRow, ("code",)),
    "vehicle_scopes": TableSpec(
        tables.VehicleScope, ScopeRow, ("code",), {"segment": tables.Segment}
    ),
    "make_segments": TableSpec(
        tables.MakeSegment, MakeSegmentRow, ("make", "model"), {"segment": tables.Segment}
    ),
    "part_prices": TableSpec(
        tables.PartPrice,
        PartPriceRow,
        ("part_kind", "scope", "variant", "quality", "valid_from"),
        {"part_kind": tables.PartKind, **SCOPE, **SOURCE},
    ),
    "labour_times": TableSpec(
        tables.LabourTime,
        LabourTimeRow,
        ("part_kind", "operation", "scope", "valid_from"),
        {"part_kind": tables.PartKind, **SCOPE, **SOURCE},
    ),
    "labour_rates": TableSpec(
        tables.LabourRate, LabourRateRow, ("work", "scope", "valid_from"), {**SCOPE, **SOURCE}
    ),
    "paint_materials": TableSpec(
        tables.PaintMaterial, PaintMaterialRow, ("scope", "valid_from"), {**SCOPE, **SOURCE}
    ),
    "damage_rules": TableSpec(
        tables.DamageRule,
        DamageRuleRow,
        ("damage", "part_kind", "min_share"),
        {"part_kind": tables.PartKind},
    ),
    "hidden_allowances": TableSpec(
        tables.HiddenAllowance,
        AllowanceRow,
        ("code", "scope", "valid_from"),
        {**SCOPE, **SOURCE},
    ),
    "advice_rules": TableSpec(tables.AdviceRule, AdviceRuleRow, ("code",)),
}


class CatalogueError(ValueError):
    """Rows that cannot be imported, one message per problem."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("\n".join(problems))


@dataclass
class Counts:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    # Database rows the file does not list
    stale: list[Any] = field(default_factory=list)
    removed: int = 0
    # The codes the file lists, for tables keyed by code
    codes: set[str] = field(default_factory=set)


def _references(session: Session, target: type) -> dict[str, Any]:
    """Code to what a referring column stores: the code itself, or the row id."""
    rows = session.scalars(select(target))
    if target in BY_ID:
        return {row.code: row.id for row in rows}
    return {row.code: row.code for row in rows}


def _column(name: str, spec: TableSpec) -> str:
    return f"{name}_id" if spec.refers.get(name) in BY_ID else name


def _header_problems(raw: dict, spec: TableSpec, origin: str, line: int) -> list[str]:
    problems = []
    if None in raw:
        problems.append(f"{origin}:{line}: more cells than columns; quote cells holding commas")
    unknown = sorted(k for k in raw if k is not None and k.strip() not in spec.row.model_fields)
    if unknown:
        problems.append(f"{origin}:1: unknown column(s) {', '.join(unknown)}")
    return problems


def _specificity(scope: dict[str, Any]) -> tuple[bool, ...]:
    """What :attr:`src.cost.snapshot.Scope.rank` compares, from the row's values."""
    years = scope["year_from"] is not None or scope["year_to"] is not None
    return (bool(scope["trim"]), years, *(bool(scope[f]) for f in ("model", "make", "segment")))


def _years_meet(a: dict[str, Any], b: dict[str, Any]) -> bool:
    starts = [y for y in (a["year_from"], b["year_from"]) if y is not None]
    ends = [y for y in (a["year_to"], b["year_to"]) if y is not None]
    return not starts or not ends or max(starts) <= min(ends)


def _contains(words: list[str], part: list[str]) -> bool:
    return any(words[i : i + len(part)] == part for i in range(len(words) - len(part) + 1))


def _runs_meet(x: list[str], y: list[str]) -> bool:
    """Whether two runs of words overlap: one holds the other, or one starts as the other ends."""
    if _contains(x, y) or _contains(y, x):
        return True
    return any(x[-k:] == y[:k] or y[-k:] == x[:k] for k in range(1, min(len(x), len(y))))


# Whether one vehicle's value can match an alternative of each scope, as
# Scope.matches compares them: makes in full, models by their first words,
# trims as a run of words anywhere
MEET = {
    "make": lambda x, y: x == y,
    "model": lambda x, y: x[: len(y)] == y or y[: len(x)] == x,
    "trim": _runs_meet,
}


def _same_vehicles(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether some vehicle matches both scopes and neither is more specific.

    Most-specific matching then has no reason to prefer either. Two trims
    meet when one holds the other ("amg" and "amg line") or they overlap at
    an end ("amg line" and "line night"). Other trims ("amg line" and "night
    edition") are separate trims as a rule; a line priced from one of them
    for a car whose trim names both says so (see
    :func:`src.cost.snapshot.passed_over`).
    """
    if _specificity(a) != _specificity(b) or not _years_meet(a, b):
        return False
    if a["segment"] != b["segment"]:
        return False
    return all(
        not a[f]
        or any(meet(x, y) for x in alternatives(a[f]) for y in alternatives(b[f]))
        for f, meet in MEET.items()
    )


def _duplicate_scopes(
    session: Session, parsed: dict[tuple, dict], origin: str, prune: bool
) -> list[str]:
    """Scopes that can match a vehicle another matches: which one wins would be arbitrary.

    Scopes the database holds but the file does not list count too, unless
    ``prune`` deletes them.
    """
    checked = (
        []
        if prune
        else [
            (scope.code, vars(scope))
            for scope in session.scalars(select(tables.VehicleScope))
            if (scope.code,) not in parsed
        ]
    )
    problems = []
    for (code,), values in parsed.items():
        other = next((c for c, v in checked if _same_vehicles(values, v)), None)
        if other is not None:
            problems.append(
                f"{origin}: scope '{code}' can match the same vehicles as '{other}', "
                "and neither is more specific"
            )
        checked.append((code, values))
    return problems


def import_rows(
    session: Session,
    table: str,
    rows: Iterable[dict[str, str]],
    origin: str | None = None,
    listed: dict[type, set[str]] | None = None,
    prune: bool = False,
) -> Counts:
    """Validate and upsert CSV rows into one catalog table.

    Parameters
    ----------
    session : Session
        Database session; nothing is committed.
    table : str
        Table name, a key of :data:`TABLES`.
    rows : Iterable[dict[str, str]]
        CSV rows as :class:`csv.DictReader` gives them. Empty cells are
        missing values.
    origin : str or None
        Name for error messages, the file name by default.
    listed : dict or None
        For tables imported from files in the same run, the codes their files
        list. A reference to such a table must name one of them, whatever the
        database still holds.
    prune : bool
        Whether the caller deletes the rows the file does not list; they are
        then left out of the checks against the database.

    Returns
    -------
    Counts
        With the table's rows the file does not list in ``stale``.

    Raises
    ------
    CatalogueError
        A row is invalid, refers to an unknown code, or repeats a key; a
        column is unknown, or a row has more cells than the header.
    """
    spec = TABLES[table]
    origin = origin or f"{table}.csv"
    listed = listed or {}
    known = {name: _references(session, target) for name, target in spec.refers.items()}
    for name, target in spec.refers.items():
        if target in listed:
            known[name] = {c: v for c, v in known[name].items() if c in listed[target]}
    file_of = {s.model: f"{name}.csv" for name, s in TABLES.items()}
    problems: list[str] = []
    parsed: dict[tuple, dict[str, Any]] = {}

    # The header is line 1
    for line, raw in enumerate(rows, start=2):
        if header := _header_problems(raw, spec, origin, line):
            problems += [p for p in header if p not in problems]
            continue
        cells = {k.strip(): v.strip() for k, v in raw.items() if v and v.strip()}
        try:
            row = spec.row.model_validate(cells).model_dump()
        except ValidationError as exc:
            for error in exc.errors():
                where = ".".join(str(part) for part in error["loc"]) or "row"
                problems.append(f"{origin}:{line}: {where}: {error['msg']}")
            continue
        unknown = [
            name
            for name, value in row.items()
            if name in known and value is not None and value not in known[name]
        ]
        for name in unknown:
            target = spec.refers[name]
            where = f"not in {file_of[target]}" if target in listed else "unknown code"
            problems.append(f"{origin}:{line}: {name}: {where} '{row[name]}'")
        if unknown:
            continue
        values = {}
        for name, value in row.items():
            if name in known and value is not None:
                value = known[name][value]
            values[_column(name, spec)] = value
        key = tuple(values[_column(name, spec)] for name in spec.key)
        if key in parsed:
            problems.append(f"{origin}:{line}: repeats the key {dict(zip(spec.key, key))}")
        parsed[key] = values
    if table == "vehicle_scopes" and not problems:
        problems += _duplicate_scopes(session, parsed, origin, prune)
    if problems:
        raise CatalogueError(problems)

    key_columns = [_column(name, spec) for name in spec.key]
    existing = {
        tuple(getattr(record, column) for column in key_columns): record
        for record in session.scalars(select(spec.model))
    }
    counts = Counts(stale=[r for key, r in existing.items() if key not in parsed])
    if spec.key == ("code",):
        counts.codes = {code for (code,) in parsed}
    for key, values in parsed.items():
        record = existing.get(key)
        if record is None:
            session.add(spec.model(**values))
            counts.added += 1
            continue
        changed = False
        for column, value in values.items():
            if getattr(record, column) != value:
                setattr(record, column, value)
                changed = True
        if changed:
            counts.updated += 1
        else:
            counts.unchanged += 1
    session.flush()
    return counts


def import_csv(
    session: Session,
    table: str,
    text: str,
    origin: str | None = None,
    listed: dict[type, set[str]] | None = None,
    prune: bool = False,
) -> Counts:
    """:func:`import_rows` for the text of one CSV file."""
    return import_rows(session, table, csv.DictReader(io.StringIO(text)), origin, listed, prune)


def import_directory(session: Session, directory: Path, prune: bool = False) -> dict[str, Counts]:
    """Import ``<table>.csv`` for every table, in an order that resolves references.

    Files that are absent are skipped. Problems in all files are gathered
    before raising, so one run reports them all; nothing is committed.

    Parameters
    ----------
    prune : bool
        Also delete the rows of the imported tables that their files do not
        list, so the database equals the files. Cost lines that referred to a
        deleted rule or allowance keep their amounts.
    """
    counts: dict[str, Counts] = {}
    listed: dict[type, set[str]] = {}
    problems: list[str] = []
    for table, spec in TABLES.items():
        path = directory / f"{table}.csv"
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
            counts[table] = import_csv(session, table, text, path.name, listed, prune)
        except CatalogueError as exc:
            problems += exc.problems
            continue
        if spec.key == ("code",):
            listed[spec.model] = counts[table].codes
    if problems:
        raise CatalogueError(problems)
    if prune:
        # Rows that refer to others go first
        for table in reversed(list(counts)):
            for record in counts[table].stale:
                session.delete(record)
            try:
                session.flush()
            except IntegrityError as exc:
                session.rollback()
                raise CatalogueError(
                    [f"{table}: a stale row is still referred to by a table not imported"]
                ) from exc
            counts[table].removed = len(counts[table].stale)
    return counts


def catalogue_is_empty(session: Session) -> bool:
    return session.scalars(select(tables.PriceSource).limit(1)).first() is None
