"""Pipeline stages.

Each stage reads what earlier stages left in the context and returns its own
output, which the runner stores under the stage's name. Stages marked as stubs
return ``"stub": True`` so the UI can say the step is not built yet instead of
showing made-up numbers.
"""

import logging
from collections.abc import Callable
from datetime import date
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from src.advice.advisor import Advisor
from src.cost.catalogue import load_catalogue
from src.cost.engine import estimate
from src.cost.rates import fetch_nbu_rate, kyiv_today, usd_rate
from src.cost.records import save_estimate
from src.domain.lot import vin_check_digit_ok
from src.pipeline.context import LoadedPhoto, PipelineContext
from src.storage.file_store import FileStore
from src.vision.damage import DamageAnalyzer, summarise
from src.vision.frame import Frame
from src.vision.parts import PartAnalyzer
from src.vision.vehicle import VehicleFinder

logger = logging.getLogger(__name__)

# Photos are shrunk to this longest side before analysis. Auction photos are
# usually smaller already; this caps memory for the occasional 12 MP upload
MAX_ANALYSIS_SIDE = 2048


def decode(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode a stored photo.")
    return image


def shrink(image: np.ndarray, max_side: int = MAX_ANALYSIS_SIDE) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / longest
    size = (round(width * scale), round(height * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


class LoadPhotosStage:
    """Fetch and decode every photo."""

    name = "photos"

    def __init__(self, file_store: FileStore) -> None:
        self._store = file_store

    def run(self, ctx: PipelineContext) -> list[dict[str, Any]]:
        output = []
        for photo in ctx.photos:
            image, scale = shrink(decode(self._store.get(photo.storage_key)))
            ctx.images[photo.id] = LoadedPhoto(image, scale)
            output.append({
                "photo_id": str(photo.id),
                # Triage (exterior / interior / engine / document) is not built
                # yet; every photo is treated as an exterior shot
                "view": "exterior",
                "usable": True,
            })
        return output


class VehicleStage:
    """Vehicle identity. Uses what the user typed; VIN decoding comes next."""

    name = "vehicle"

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        lot = ctx.lot
        return {
            "stub": True,
            "note": "VIN decoding is not implemented yet; using the entered fields.",
            "vin": lot.vin,
            "vin_check_digit_ok": vin_check_digit_ok(lot.vin) if lot.vin else None,
            "year": lot.year,
            "make": lot.make,
            "model": lot.model,
            "trim": lot.trim,
            "title": lot.title() or None,
        }


class PartsStage:
    """Segment parts on every photo and name them.

    With a vehicle finder, only the subject vehicle of each photo is analysed;
    without one, the whole photo is.
    """

    name = "parts"

    def __init__(self, analyzer: PartAnalyzer, finder: VehicleFinder | None = None) -> None:
        self._analyzer = analyzer
        self._finder = finder

    def run(self, ctx: PipelineContext) -> list[dict[str, Any]]:
        output = []
        for photo in ctx.photos:
            loaded = ctx.images[photo.id]
            if self._finder is None:
                frame, vehicle = Frame.whole(loaded.image, loaded.scale), None
            else:
                frame, vehicle = self._finder.frame(loaded.image, loaded.scale)
            loaded.frame = frame
            analysis = self._analyzer.analyze(frame)
            output.append({"photo_id": str(photo.id), "vehicle": vehicle, **analysis})
            logger.info(
                "Assessment %s photo %s: %s, %d parts, %s",
                ctx.assessment_id, photo.id,
                f"{vehicle['label']} framed, {vehicle['others']} other(s) ignored"
                if vehicle else "whole photo",
                len(analysis["detections"]),
                f"azimuth {analysis['orientation']['azimuth']:.0f}°"
                if analysis["orientation"] else "orientation unknown",
            )
        return output


class DamageStage:
    """Damage segmentation on every photo, each damage placed on a part.

    Without a damage model (no ``vision.damage`` in the settings) the stage
    reports itself as a stub.
    """

    name = "damage"

    def __init__(self, analyzer: DamageAnalyzer | None = None) -> None:
        self._analyzer = analyzer

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        if self._analyzer is None:
            return {
                "stub": True,
                "note": "No damage model is configured (vision.damage in settings.yaml).",
                "damaged_parts": [],
            }

        parts = {entry["photo_id"]: entry for entry in ctx.results.get("parts", [])}
        photos = []
        for photo in ctx.photos:
            loaded = ctx.images[photo.id]
            frame = loaded.frame or Frame.whole(loaded.image, loaded.scale)
            seen = parts.get(str(photo.id), {})
            analysis = self._analyzer.analyze(
                frame, seen.get("detections", []), seen.get("orientation")
            )
            photos.append({"photo_id": str(photo.id), **analysis})
            logger.info("Assessment %s photo %s: %d damage(s)",
                        ctx.assessment_id, photo.id, len(analysis["detections"]))
        return {"photos": photos, "damaged_parts": summarise(photos)}


class CostStage:
    """Repair cost range from the damaged parts and the cost catalogue.

    The estimate is stored as rows (``cost_estimates``, ``cost_lines``) and
    returned for the UI, with the NBU dollar rate to show it in hryvnias.

    Parameters
    ----------
    sessions : sessionmaker
        Database sessions; the catalogue and the estimate live in the database.
    default_segment : str
        Segment for makes the catalogue does not list.
    min_confidence : float
        Damage detected with less confidence counts towards the high total only.
    fetch_rate : callable
        Gets the dollar rate for a day when none is stored.
    today : callable
        The day whose prices and rate are used; by default today in Kyiv.
    """

    name = "cost"

    def __init__(
        self,
        sessions: sessionmaker[Session],
        default_segment: str = "mid",
        min_confidence: float = 0.5,
        fetch_rate: Callable[[date], Any] = fetch_nbu_rate,
        today: Callable[[], date] = kyiv_today,
    ) -> None:
        self._sessions = sessions
        self._default_segment = default_segment
        self._min_confidence = min_confidence
        self._fetch_rate = fetch_rate
        self._today = today

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        damaged_parts = (ctx.results.get("damage") or {}).get("damaged_parts", [])
        day = self._today()
        rate = usd_rate(self._sessions, day, self._fetch_rate)
        with self._sessions() as session:
            result = estimate(
                damaged_parts,
                ctx.lot,
                load_catalogue(session, day),
                default_segment=self._default_segment,
                min_confidence=self._min_confidence,
            )
            save_estimate(session, ctx.assessment_id, result, rate)
            session.commit()
            output = result.to_dict()
            output["uah_per_usd"] = None if rate is None else float(rate.uah_per_usd)
            output["rate_date"] = None if rate is None else rate.rate_date.isoformat()
        logger.info(
            "Assessment %s: repair cost %s to %s USD (%s, %d lines)",
            ctx.assessment_id,
            output["low_usd"],
            output["high_usd"],
            output["segment"],
            len(output["lines"]),
        )
        return output


class AdviceStage:
    """Recommendation on whether to bid, written from the results of the stages before.

    Parameters
    ----------
    advisor : Advisor, optional
        Writes it; without one, the template sums up the numbers.
    """

    name = "advice"

    def __init__(self, advisor: Advisor | None = None) -> None:
        self._advisor = advisor or Advisor(None)

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        return self._advisor.advise(ctx.lot, ctx.results)
