from enum import StrEnum


class AssessmentStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


# The worker's stage list must follow the same names in the same order
STAGES: tuple[tuple[str, str], ...] = (
    ("photos", "Load photos"),
    ("vehicle", "Vehicle data"),
    ("parts", "Part segmentation"),
    ("damage", "Damage detection"),
    ("cost", "Cost estimate"),
    ("advice", "Recommendation"),
)

STAGE_NAMES: tuple[str, ...] = tuple(name for name, _ in STAGES)


def initial_stages() -> dict[str, str]:
    """Every stage pending, for a newly created assessment."""
    return {name: StageStatus.PENDING.value for name in STAGE_NAMES}
