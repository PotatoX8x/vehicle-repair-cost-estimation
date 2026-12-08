import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from src.auth import passwords
from src.domain.lot import LotInput
from src.domain.results import Results


class AssessmentCreated(BaseModel):
    id: uuid.UUID
    status: str


class StageRead(BaseModel):
    name: str
    label: str
    status: str


class PhotoRead(BaseModel):
    id: uuid.UUID
    url: str = Field(description="Where to download the stored photo.")
    filename: str
    width: int
    height: int


class AssessmentRead(BaseModel):
    id: uuid.UUID
    status: str
    title: str = Field(description="Vehicle name built from the lot fields, may be empty.")
    error: str | None
    created_at: datetime
    updated_at: datetime
    lot: LotInput
    stages: list[StageRead]
    photos: list[PhotoRead]
    results: Results


class AssessmentSummary(BaseModel):
    id: uuid.UUID
    status: str
    title: str
    created_at: datetime
    current_bid: float | None = Field(description="From the lot details, US dollars.")
    repair_low_usd: float | None
    repair_high_usd: float | None
    verdict: str | None = Field(description="reasonable, caution or avoid, once advised.")


class HealthResponse(BaseModel):
    status: str = Field(description="ok when every dependency is, else degraded.")
    version: str
    database: str
    queue: str
    storage: str


class Credentials(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(max_length=passwords.MAX_LENGTH)


class NewAccount(Credentials):
    password: str = Field(min_length=passwords.MIN_LENGTH, max_length=passwords.MAX_LENGTH)


class PasswordCheck(BaseModel):
    password: str = Field(max_length=passwords.MAX_LENGTH)


class UserRead(BaseModel):
    email: str
