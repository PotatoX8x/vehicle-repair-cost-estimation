"""Builds the object graph for the three processes: the API, the vision
worker and the advice worker.

The API never loads a model and the advice worker calls only the language
model; the vision worker loads the vision models. Tests build the same
dataclasses by hand with in-memory replacements.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.db.session import make_engine, make_session_factory
from src.jobs.queue import ADVISE_TASK, CeleryJobQueue, JobQueue
from src.pipeline.runner import PipelineRunner
from src.settings import (
    DamageSettings,
    DetectorSettings,
    PartClass,
    Settings,
    StorageSettings,
    VehicleSettings,
    VisionSettings,
)
from src.storage.file_store import FileStore, S3FileStore


@dataclass
class AppServices:
    settings: Settings
    engine: Engine
    session_factory: sessionmaker[Session]
    file_store: FileStore
    job_queue: JobQueue

    def startup(self) -> None:
        self.file_store.ensure_bucket()


@dataclass
class WorkerServices:
    settings: Settings
    engine: Engine
    session_factory: sessionmaker[Session]
    file_store: FileStore
    runner: PipelineRunner


@dataclass
class AdviceServices:
    settings: Settings
    engine: Engine
    session_factory: sessionmaker[Session]
    file_store: FileStore
    runner: PipelineRunner


def build_file_store(storage: StorageSettings) -> S3FileStore:
    return S3FileStore(
        endpoint_url=storage.endpoint_url,
        bucket=storage.bucket,
        access_key=storage.access_key,
        secret_key=storage.secret_key,
        region=storage.region,
    )


def build_app_services(settings: Settings) -> AppServices:
    engine = make_engine(settings.database.url)
    return AppServices(
        settings=settings,
        engine=engine,
        session_factory=make_session_factory(engine),
        file_store=build_file_store(settings.storage),
        job_queue=CeleryJobQueue(settings.queue.broker_url),
    )


def segmenter_classes(entries: list[PartClass]) -> dict:
    """Class table from settings, keyed by ``model``: the class name in the weights."""
    from src.vision.schemas import VehicleClass

    return {
        entry.model: VehicleClass(name=entry.name, kind=entry.kind, side=entry.side, end=entry.end)
        for entry in entries
    }


def model_card(weights: str | Path) -> dict:
    """The card the training pipeline promotes next to the weights, or ``{}``."""
    path = Path(weights).with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def segmenter_options(detector: DetectorSettings) -> dict:
    """``conf`` and ``imgsz`` from the settings, else from the model card; the
    segmenter's own defaults where neither has them."""
    card = model_card(detector.weights)
    options = {}
    conf = detector.conf if detector.conf is not None else card.get("recommended_conf")
    if conf is not None:
        options["conf"] = float(conf)
    imgsz = detector.imgsz if detector.imgsz is not None else card.get("imgsz")
    if imgsz is not None:
        options["imgsz"] = int(imgsz)
    return options


def build_segmenter(detector: DetectorSettings, classes: dict):
    from src.vision.segmenter import VehicleSegmenter

    return VehicleSegmenter(detector.weights, classes, **segmenter_options(detector))


def build_damage_analyzer(damage: DamageSettings):
    """Damage detections are labelled with their type code."""
    from src.vision.damage import DamageAnalyzer
    from src.vision.schemas import VehicleClass

    classes = {entry.model: VehicleClass(name=entry.type) for entry in damage.classes}
    kinds = {entry.type: entry.parts for entry in damage.classes if entry.parts}
    return DamageAnalyzer(build_segmenter(damage, classes), kinds)


def build_vehicle_finder(vehicle: VehicleSettings):
    from src.vision.schemas import VehicleClass
    from src.vision.vehicle import VehicleFinder

    classes = {label: VehicleClass(label) for label in vehicle.classes}
    return VehicleFinder(build_segmenter(vehicle, classes), vehicle.classes)


def build_part_analyzer(vision: VisionSettings):
    from src.vision.parts import PartAnalyzer

    segmenter = build_segmenter(vision.parts, segmenter_classes(vision.parts.classes))
    orientation = vision.orientation
    if orientation is None:
        return PartAnalyzer(segmenter)
    from src.vision.orientation import OrientationModel

    return PartAnalyzer(
        segmenter,
        OrientationModel(orientation.weights, orientation.size),
        min_confidence=orientation.min_confidence,
    )


def build_worker_services(settings: Settings) -> WorkerServices:
    # Imported here so the API process never pulls in OpenCV-heavy stage code
    from src.core.tracing import setup_tracing
    from src.pipeline.stages import (
        CostStage,
        DamageStage,
        LoadPhotosStage,
        PartsStage,
        VehicleStage,
    )

    engine = make_engine(settings.database.url)
    session_factory = make_session_factory(engine)
    file_store = build_file_store(settings.storage)
    setup_tracing(settings.tracing)

    vision = settings.vision
    stages = [
        LoadPhotosStage(file_store),
        VehicleStage(),
        PartsStage(
            build_part_analyzer(vision),
            build_vehicle_finder(vision.vehicle) if vision.vehicle else None,
        ),
        DamageStage(build_damage_analyzer(vision.damage) if vision.damage else None),
        CostStage(session_factory, settings.cost),
    ]
    advice_queue = CeleryJobQueue(settings.queue.broker_url, ADVISE_TASK)
    return WorkerServices(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        file_store=file_store,
        runner=PipelineRunner(
            stages,
            session_factory,
            then=advice_queue.enqueue,
            max_attempts=settings.jobs.max_attempts,
        ),
    )


def build_advice_services(settings: Settings) -> AdviceServices:
    from src.advice.advisor import Advisor
    from src.advice.rules import RuleBase
    from src.core.tracing import setup_tracing
    from src.llm import build_llm
    from src.pipeline.advice import AdviceStage

    engine = make_engine(settings.database.url)
    session_factory = make_session_factory(engine)
    setup_tracing(settings.tracing)
    advisor = Advisor(build_llm(settings.llm.advice), RuleBase(session_factory))
    return AdviceServices(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        file_store=build_file_store(settings.storage),
        runner=PipelineRunner(
            [AdviceStage(advisor, session_factory)],
            session_factory,
            max_attempts=settings.jobs.max_attempts,
        ),
    )
