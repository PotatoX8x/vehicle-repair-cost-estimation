"""``settings.yaml``, typed and validated when a process starts.

Every block is a model here, and every default is a field default here: the
code that receives a block takes its values as given. An unknown key or a
value of the wrong type stops the process with the key's path, so a typo is
never a silent fallback to a default.
"""

import tomllib
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from src.core.config import load_config
from src.core.paths import detect_project_root
from src.domain.parts import PART_KINDS

if TYPE_CHECKING:
    from src.llm.base import LLMReply

# Time a job has after its soft limit to record the failure before it is killed
HARD_LIMIT_GRACE = 60


class Block(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RateLimits(Block):
    """Requests per address, in the limits library's notation."""

    # Every API route without a limit of its own. A result page polls every
    # 1.2 s and loads up to 30 photos, so a user with two tabs open stays under it
    default: str = "300/minute"
    create: str = "10/minute"
    # Sign-up and sign-in: slows down password guessing
    auth: str = "10/minute"


def _project_version() -> str:
    with (detect_project_root() / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["version"]


class ApiSettings(Block):
    """The API, and the limits on one upload, which the UI also enforces."""

    title: str = "Vehicle Repair Cost Estimation API"
    version: str = Field(default_factory=_project_version)
    # Comma-separated in the file
    allowed_origins: list[str] = ["http://localhost:8000"]
    max_upload_mb: int = Field(10, gt=0)
    max_photos: int = Field(30, gt=0)
    max_megapixels: float = Field(50, gt=0)
    rate_limit: RateLimits = Field(default_factory=RateLimits)

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @property
    def max_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def upload_limits(self) -> dict[str, float]:
        return self.model_dump(include={"max_photos", "max_upload_mb", "max_megapixels"})


class AuthSettings(Block):
    session_days: int = Field(7, gt=0)
    # Send the cookie over HTTPS only; off for http://localhost
    secure_cookie: bool = False
    # scrypt cost as log2 n; tests lower it to stay fast
    password_cost: int = Field(17, ge=1, le=30)


class RetentionSettings(Block):
    days: int = Field(gt=0)


class DatabaseSettings(Block):
    url: str


class StorageSettings(Block):
    endpoint_url: str
    bucket: str
    access_key: str
    secret_key: str
    region: str = "us-east-1"


class QueueSettings(Block):
    broker_url: str


class JobSettings(Block):
    # Seconds one task may run: the vision stages, or the recommendation
    time_limit: int = Field(900, gt=0)
    # Deliveries of one job before its assessment is failed
    max_attempts: int = Field(3, ge=1)
    # Queued or running assessments unchanged for this long are failed
    stale_after_minutes: int = Field(30, gt=0)

    @model_validator(mode="after")
    def _outlasts_the_time_limit(self) -> "JobSettings":
        if self.stale_after.total_seconds() <= self.time_limit + HARD_LIMIT_GRACE:
            raise ValueError(
                "jobs.stale_after_minutes must exceed jobs.time_limit, "
                "or runs still within their limit would be failed."
            )
        return self

    @property
    def stale_after(self) -> timedelta:
        return timedelta(minutes=self.stale_after_minutes)


class CostSettings(Block):
    # Price segment for makes the catalogue does not list
    default_segment: str = "mid"
    # Damage detected with less confidence counts towards the high total only
    min_confidence: float = Field(0.5, ge=0, le=1)


class TracingSettings(Block):
    tracking_uri: str
    experiment: str = "assessments"


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float

    def cost(self, reply: "LLMReply") -> float:
        return round(
            (reply.input_tokens * self.input + reply.output_tokens * self.output) / 1_000_000, 6
        )


@dataclass(frozen=True)
class Retry:
    """How :class:`LLMClient` retries errors a provider marks retryable.

    Parameters
    ----------
    attempts : int
        Requests in all, the first included.
    base_delay : float
        Seconds the first wait is drawn up to; each later wait doubles it.
    max_delay : float
        Longest wait in seconds, also for a wait the provider asks for.
    """

    attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0

    def __post_init__(self) -> None:
        if self.attempts < 1 or self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("retry needs at least one attempt and delays of zero or more.")


class LlmTask(BaseModel):
    """One task's model; keys other than these go to the provider's class."""

    model_config = ConfigDict(extra="allow", frozen=True)

    provider: str
    # US dollars per million tokens, for the spend record
    price: Price | None = None
    retry: Retry = Retry()

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class LlmSettings(Block):
    # The recommendation on whether to bid; without it, the template
    advice: LlmTask | None = None


Color = tuple[
    Annotated[int, Field(ge=0, le=255)],
    Annotated[int, Field(ge=0, le=255)],
    Annotated[int, Field(ge=0, le=255)],
]


def _known_kind(kind: str) -> str:
    if kind not in PART_KINDS:
        raise ValueError(f"part kind {kind!r} is not in src.domain.parts.PART_KINDS")
    return kind


# A code of src/domain/parts.py and costs/seed/part_kinds.csv
PartKind = Annotated[str, AfterValidator(_known_kind)]


class DetectorSettings(Block):
    weights: str
    # Both from the model card next to the weights when not set
    conf: float | None = Field(None, ge=0, le=1)
    imgsz: int | None = Field(None, gt=0)


class VehicleSettings(DetectorSettings):
    # COCO class names that count as a vehicle
    classes: list[str] = Field(min_length=1)


class OrientationSettings(Block):
    weights: str
    size: Literal["small", "base", "large"] = "base"
    # Estimates less sure than this name nothing
    min_confidence: float = Field(0.5, ge=0, le=1)


class PartClass(Block):
    # Class name in the weights
    model: str
    # UI label
    name: str
    kind: PartKind
    # Where the class name already puts the part
    side: Literal["left", "right"] | None = None
    end: Literal["front", "rear"] | None = None
    color: Color


class DamageClass(Block):
    model: str
    # The code the damage rules price
    type: str = Field(min_length=1)
    name: str
    color: Color
    # Kinds the damage goes to whenever one overlaps it at all
    parts: list[PartKind] = []


def _unique_models(classes: list) -> list:
    seen = [entry.model for entry in classes]
    twice = sorted({model for model in seen if seen.count(model) > 1})
    if twice:
        raise ValueError(f"classes listed twice: {', '.join(twice)}")
    return classes



class PartsSettings(DetectorSettings):
    classes: Annotated[list[PartClass], AfterValidator(_unique_models)] = Field(min_length=1)


class DamageSettings(DetectorSettings):
    classes: Annotated[list[DamageClass], AfterValidator(_unique_models)] = Field(min_length=1)


class VisionSettings(Block):
    # Without it, the whole photo is analysed
    vehicle: VehicleSettings | None = None
    # Without it, parts are named from their labels only
    orientation: OrientationSettings | None = None
    parts: PartsSettings
    # Without it, the damage stage is skipped
    damage: DamageSettings | None = None

    def part_kinds(self) -> set[str]:
        """Kinds the part classes report and the damage classes are tied to."""
        kinds = {entry.kind for entry in self.parts.classes}
        for entry in self.damage.classes if self.damage else []:
            kinds.update(entry.parts)
        return kinds

    def damage_types(self) -> set[str]:
        return {entry.type for entry in self.damage.classes} if self.damage else set()


class LoggingSettings(Block):
    level: Literal["debug", "info", "warning", "error", "critical"] = "info"
    rich_tracebacks: bool = True
    show_time: bool = True
    show_level: bool = True
    show_path: bool = False

    @field_validator("level", mode="before")
    @classmethod
    def _lower(cls, value: Any) -> Any:
        return value.lower() if isinstance(value, str) else value


class Settings(Block):
    api: ApiSettings = Field(default_factory=ApiSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    # Without it, assessments are kept
    retention: RetentionSettings | None = None
    database: DatabaseSettings
    storage: StorageSettings
    queue: QueueSettings
    jobs: JobSettings = Field(default_factory=JobSettings)
    cost: CostSettings = Field(default_factory=CostSettings)
    # Without it, nothing is traced
    tracing: TracingSettings | None = None
    llm: LlmSettings = Field(default_factory=LlmSettings)
    vision: VisionSettings
    logging: LoggingSettings = Field(default_factory=LoggingSettings)


def load_settings(filename: str = "settings.yaml") -> Settings:
    """Read and validate ``settings.yaml``; a mistake in it raises with its path."""
    return Settings.model_validate(load_config(filename) or {})
