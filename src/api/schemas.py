import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from src.domain.lot import LotInput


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
    results: dict[str, Any] = Field(description="Output of each finished stage, by stage name.")


class AssessmentSummary(BaseModel):
    id: uuid.UUID
    status: str
    title: str
    photo_count: int
    created_at: datetime


class HealthResponse(BaseModel):
    status: str = Field(description="ok when every dependency is, else degraded.")
    version: str
    database: str
    queue: str
    storage: str
