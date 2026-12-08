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


class FramingTuning(Block):
    # Margin added around the vehicle's box, as a share of its width and height,
    # so parts at the edge (mirrors, bumper corners) are not cut off
    margin: float = Field(0.08, ge=0)
    # A vehicle smaller than this share of the photo is not the subject: the photo
    # is a close-up of a panel and the detector found something in the background
    min_area: float = Field(0.04, ge=0, le=1)
    # Crop only when the crop would cover less than this share of the photo. Above
    # it the crop gains little resolution, while the part model proved sensitive
    # to the changed framing and lost borderline parts; the mask alone then filters
    max_crop: float = Field(0.6, gt=0, le=1)
    # Share of a detection's area that must lie on the subject's mask to be kept
    min_inside: float = Field(0.5, ge=0, le=1)


class OrientationTuning(Block):
    # Within this many degrees of a straight front, rear or side view, both sides
    # (or both ends) of the car are in view and a part's position decides
    both_visible: float = Field(15.0, ge=0, le=45)
    # Lamps of one end with a gap across the car wider than this share of the
    # narrower one are on two sides; closer, they are units of one lamp
    lamps_apart: float = Field(0.5, ge=0)
    # More than this many degrees off a straight front or rear view, a lone lamp
    # of the near end is the near one: the far one is behind the corner
    lone_lamp_near: float = Field(45.0, ge=0, le=90)
    # A nose shorter than this in the photo (a unit vector foreshortened; within
    # about 17 degrees of the front or rear at eye level) means a nearly head-on
    # view, where the end face is most of the silhouette and all of it is the
    # reference for left and right
    head_on_nose: float = Field(0.3, ge=0, le=1)
    # Share of the silhouette's length, at the near end, taken as the end face
    end_band: float = Field(0.2, gt=0, le=1)
    # Share of the silhouette cut off at each end when finding its nose and tail,
    # so a stray pixel of the mask does not move the midpoint
    length_trim: float = Field(0.02, ge=0, lt=0.5)


class DamageTuning(Block):
    # Share of a damage's own area that must lie on a part for it to be attached.
    # Below this the damage sits mostly on something the part model did not find
    # (a sill, a pillar, the background) and is reported without a part
    min_on_part: float = Field(0.15, ge=0, le=1)
    # Part detections sharing at least this share of the smaller one's pixels are
    # one piece found twice and are measured together
    same_piece: float = Field(0.5, gt=0, le=1)
    # Same-named part detections no further apart than this share of the smaller
    # one's shorter side are pieces or units of one part
    near: float = Field(0.25, ge=0)
    # Below this length of the car's left in the photo (a unit vector
    # foreshortened; within about 20 degrees of a straight side view at eye
    # level) the car's width hardly shows, and perspective rather than the side
    # decides where a far part lies
    min_width_shown: float = Field(0.35, ge=0, le=1)
    # A named piece smaller than this share of the largest piece chained with it,
    # lying beside it towards the far side, is kept apart from it: most likely the
    # far part of that name showing beside the near one (a far wheel under the
    # car), not a piece of the near part
    sliver: float = Field(0.1, ge=0, le=1)


class VisionTuning(Block):
    """Hand-tuned thresholds of the vision heuristics, for ablations."""

    # Photos are shrunk to this longest side before analysis. Auction photos are
    # usually smaller already; this caps memory for the occasional 12 MP upload
    max_side: int = Field(2048, gt=0)
    # Outline simplification tolerance, as a share of the outline's perimeter.
    # Keeps outlines small without visibly changing their shape
    polygon_tolerance: float = Field(0.002, ge=0)
    framing: FramingTuning = Field(default_factory=FramingTuning)
    orientation: OrientationTuning = Field(default_factory=OrientationTuning)
    damage: DamageTuning = Field(default_factory=DamageTuning)


# The values code run without settings (tests, notebooks) uses
DEFAULT_TUNING = VisionTuning()


class VisionSettings(Block):
    # Without it, the whole photo is analysed
    vehicle: VehicleSettings | None = None
    # Without it, parts are named from their labels only
    orientation: OrientationSettings | None = None
    parts: PartsSettings
    # Without it, the damage stage is skipped
    damage: DamageSettings | None = None
    tuning: VisionTuning = Field(default_factory=VisionTuning)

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
