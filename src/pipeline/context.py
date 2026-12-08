"""Data passed between pipeline stages.

Kept free of NumPy/OpenCV imports so the API process, which only needs the
runner's types, stays light.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.domain.lot import LotInput


@dataclass(frozen=True)
class PhotoRef:
    id: uuid.UUID
    storage_key: str


@dataclass
class LoadedPhoto:
    image: Any  # np.ndarray, BGR
    # Analysis size divided by stored size; 1.0 when the photo was not shrunk
    scale: float
    # src.vision.frame.Frame the parts stage analysed, reused by the damage stage
    frame: Any = None


@dataclass
class PipelineContext:
    assessment_id: uuid.UUID
    lot: LotInput
    photos: list[PhotoRef]
    images: dict[uuid.UUID, LoadedPhoto] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    # Stages recorded as skipped, in this run or an earlier part of it
    skipped: set[str] = field(default_factory=set)


class StageSkipped(Exception):
    """Raised by a stage that cannot run as configured; the runner records it
    skipped, without output, and carries on."""


class Stage(Protocol):
    name: str
    # Stages whose output it reads: it is skipped when one of them was
    needs: tuple[str, ...]

    def run(self, ctx: PipelineContext) -> Any: ...
