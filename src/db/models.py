"""Relational model: users, assessments, their photos and their cost estimates.

Stage outputs live in the assessment's ``results`` JSON, except the cost
estimate, which is kept only as rows (``cost_estimates``, ``cost_lines``) so
estimates can be queried across assessments. The cost catalogue is in
:mod:`src.db.catalogue`.

The schema is created and changed by Alembic migrations (``src/db/migrations``).
"""

import uuid
from datetime import UTC, date, datetime
from decimal import Decimal

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from src.domain.repair import LINE_ACTIONS
from src.domain.status import AssessmentStatus

JSONType = JSON().with_variant(JSONB(), "postgresql")

# The names PostgreSQL gives constraints itself, so migrations can refer to them
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "%(table_name)s_%(column_0_N_name)s_key",
    "ck": "%(table_name)s_%(constraint_name)s_check",
    "fk": "%(table_name)s_%(column_0_N_name)s_fkey",
    "pk": "%(table_name)s_pkey",
}

# US dollars, cents
Money = Numeric(12, 2)
SEGMENT_BASES = ("model", "make", "default")
Hours = Numeric(6, 2)


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # Stored lower-case
    email: Mapped[str] = mapped_column(String(255), unique=True)
    # scrypt$<log2 n>$<r>$<p>$<salt>$<hash>, see src.auth.passwords
    password_hash: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class UserSession(Base):
    """A signed-in browser. The cookie holds the token; only its hash is stored."""

    __tablename__ = "user_sessions"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)

    user: Mapped[User] = relationship()


class Assessment(Base):
    __tablename__ = "assessments"
    __table_args__ = (
        CheckConstraint(
            "status IN (" + ", ".join(f"'{s}'" for s in AssessmentStatus) + ")",
            name="status",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # Deleting an account goes through src.retention.delete_account, which
    # deletes the photo files too; the cascade only catches what bypasses it
    owner_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[str] = mapped_column(String(16), index=True)
    # Stage name -> StageStatus value
    stages: Mapped[dict] = mapped_column(JSONType, default=dict)
    # LotInput as submitted
    lot: Mapped[dict] = mapped_column(JSONType, default=dict)
    # Stage name -> that stage's output; the cost stage's is in cost_estimates
    results: Mapped[dict] = mapped_column(JSONType, default=dict)
    error: Mapped[str | None] = mapped_column(Text, default=None)
    # Deliveries of the job now running; a hand-over to the next worker and a
    # re-run start the count again
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )

    photos: Mapped[list["Photo"]] = relationship(
        back_populates="assessment",
        order_by="Photo.position",
        cascade="all, delete-orphan",
    )


class Photo(Base):
    __tablename__ = "photos"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    assessment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("assessments.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer)
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(32))
    storage_key: Mapped[str] = mapped_column(String(255))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    size_bytes: Mapped[int] = mapped_column(Integer)

    assessment: Mapped[Assessment] = relationship(back_populates="photos")


class CostEstimate(Base):
    """The repair cost of one assessment, in US dollars.

    Amounts are copied from the catalogue when the estimate is made, so
    changing a price later never changes an existing estimate.
    """

    __tablename__ = "cost_estimates"
    __table_args__ = (
        CheckConstraint(
            "segment_basis IN (" + ", ".join(f"'{b}'" for b in SEGMENT_BASES) + ")",
            name="segment_basis",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    assessment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("assessments.id", ondelete="CASCADE"), unique=True
    )
    segment: Mapped[str] = mapped_column(String(16))
    # How the segment was found: "model", "make" or "default"
    segment_basis: Mapped[str] = mapped_column(String(16))
    low_usd: Mapped[Decimal] = mapped_column(Money)
    expected_usd: Mapped[Decimal] = mapped_column(Money)
    high_usd: Mapped[Decimal] = mapped_column(Money)
    retail_value_usd: Mapped[Decimal | None] = mapped_column(Money)
    # Expected cost over the retail value
    repair_ratio: Mapped[Decimal | None] = mapped_column(Numeric(12, 4))
    # NBU rate the UAH amounts are shown at
    uah_per_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 4))
    rate_date: Mapped[date | None] = mapped_column(Date)
    # Day whose catalogue prices were used
    priced_on: Mapped[date] = mapped_column(Date)
    # Messages (src/domain/messages.py)
    warnings: Mapped[list] = mapped_column(JSONType, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    lines: Mapped[list["CostLine"]] = relationship(
        back_populates="estimate",
        order_by="CostLine.position",
        cascade="all, delete-orphan",
    )


class CostLine(Base):
    """One priced repair: a damaged part, or an allowance for unseen damage."""

    __tablename__ = "cost_lines"
    __table_args__ = (
        CheckConstraint(
            "action IN (" + ", ".join(f"'{a}'" for a in LINE_ACTIONS) + ")", name="action"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    estimate_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cost_estimates.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(Integer)
    # "rear left door"; None for an allowance or damage on no detected part
    part: Mapped[str | None] = mapped_column(String(64))
    # A code of part_kinds, without a foreign key: an estimate is a record of what
    # was priced and outlives a kind the catalogue drops
    part_kind: Mapped[str | None] = mapped_column(String(32))
    # Damage types that led to the action
    damage: Mapped[list] = mapped_column(JSONType, default=list)
    # replace, repair_heavy, repair_light, refinish, allowance or none
    action: Mapped[str] = mapped_column(String(16))
    parts_low_usd: Mapped[Decimal] = mapped_column(Money, default=0)
    parts_high_usd: Mapped[Decimal] = mapped_column(Money, default=0)
    labour_hours_low: Mapped[Decimal] = mapped_column(Hours, default=0)
    labour_hours_high: Mapped[Decimal] = mapped_column(Hours, default=0)
    labour_low_usd: Mapped[Decimal] = mapped_column(Money, default=0)
    labour_high_usd: Mapped[Decimal] = mapped_column(Money, default=0)
    paint_low_usd: Mapped[Decimal] = mapped_column(Money, default=0)
    paint_high_usd: Mapped[Decimal] = mapped_column(Money, default=0)
    # Parts, labour and paint added up, or a single amount for an allowance and
    # for what low-confidence damage would add to a part's repair
    low_usd: Mapped[Decimal] = mapped_column(Money, default=0)
    high_usd: Mapped[Decimal] = mapped_column(Money, default=0)
    # Not seen in the photos: an allowance from the lot details
    assumed: Mapped[bool] = mapped_column(Boolean, default=False)
    # Low-confidence damage, or a part that may be the same as another line:
    # counts towards the high total only
    uncertain: Mapped[bool] = mapped_column(Boolean, default=False)
    # Why the line is priced so, a message (src/domain/messages.py)
    reason: Mapped[dict] = mapped_column(JSONType)
    # Messages on what could not be priced, e.g. a missing labour time
    notes: Mapped[list] = mapped_column(JSONType, default=list)
    # Codes of the price sources behind the amounts
    sources: Mapped[list] = mapped_column(JSONType, default=list)
    # Code of the vehicle scope whose rows priced the line
    scope: Mapped[str | None] = mapped_column(String(64))
    # Versions of the part the price spans ("halogen", "matrix LED")
    variants: Mapped[list] = mapped_column(JSONType, default=list)
    lead_time_days: Mapped[int | None] = mapped_column(Integer)
    rule_id: Mapped[int | None] = mapped_column(
        ForeignKey("damage_rules.id", ondelete="SET NULL"), index=True
    )
    allowance_id: Mapped[int | None] = mapped_column(
        ForeignKey("hidden_allowances.id", ondelete="SET NULL"), index=True
    )

    estimate: Mapped[CostEstimate] = relationship(back_populates="lines")

