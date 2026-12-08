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
from src.jobs.queue import ADVISE_TASK, CeleryJobQueue, JobQueue, JobSettings
from src.pipeline.runner import PipelineRunner
from src.storage.file_store import FileStore, S3FileStore


@dataclass
class AppServices:
    config: dict
    engine: Engine
    session_factory: sessionmaker[Session]
    file_store: FileStore
    job_queue: JobQueue

    def startup(self) -> None:
        self.file_store.ensure_bucket()


@dataclass
class WorkerServices:
    config: dict
    engine: Engine
    session_factory: sessionmaker[Session]
    file_store: FileStore
    runner: PipelineRunner


@dataclass
class AdviceServices:
    config: dict
    engine: Engine
    session_factory: sessionmaker[Session]
    file_store: FileStore
    runner: PipelineRunner
    # Assessments older than this are deleted; None keeps them
    retention_days: int | None
    jobs: JobSettings


def build_file_store(config: dict) -> S3FileStore:
    block = config["storage"]
    return S3FileStore(
        endpoint_url=block["endpoint_url"],
        bucket=block["bucket"],
        access_key=block["access_key"],
        secret_key=block["secret_key"],
        region=block.get("region", "us-east-1"),
    )


def build_app_services(config: dict) -> AppServices:
    engine = make_engine(config["database"]["url"])
    return AppServices(
        config=config,
        engine=engine,
        session_factory=make_session_factory(engine),
        file_store=build_file_store(config),
        job_queue=CeleryJobQueue(config["queue"]["broker_url"]),
    )


def segmenter_classes(entries: list[dict]) -> dict:
    """Class table from settings, keyed by ``model``: the class name in the weights."""
    from src.vision.schemas import VehicleClass

    return {
        entry["model"]: VehicleClass(
            name=entry["name"],
            kind=entry.get("kind"),
            side=entry.get("side"),
            end=entry.get("end"),
        )
        for entry in entries
    }


def model_card(weights: str | Path) -> dict:
    """The card the training pipeline promotes next to the weights, or ``{}``."""
    path = Path(weights).with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def segmenter_options(block: dict) -> dict:
    """``conf`` and ``imgsz`` from the settings block, else from the model card;
    the segmenter's own defaults where neither has them."""
    card = model_card(block["weights"])
    options = {}
    conf = block.get("conf", card.get("recommended_conf"))
    if conf is not None:
        options["conf"] = float(conf)
    imgsz = block.get("imgsz", card.get("imgsz"))
    if imgsz is not None:
        options["imgsz"] = int(imgsz)
    return options


def build_segmenter(block: dict):
    from src.vision.segmenter import VehicleSegmenter

    return VehicleSegmenter(
        block["weights"], segmenter_classes(block.get("classes", [])), **segmenter_options(block)
    )


def build_damage_analyzer(block: dict):
    from src.vision.damage import DamageAnalyzer

    kinds = {entry["name"]: entry["parts"]
             for entry in block.get("classes", []) if entry.get("parts")}
    return DamageAnalyzer(build_segmenter(block), kinds)


def build_vehicle_finder(block: dict):
    from src.vision.schemas import VehicleClass
    from src.vision.segmenter import VehicleSegmenter
    from src.vision.vehicle import VehicleFinder

    labels = block.get("classes", [])
    segmenter = VehicleSegmenter(
        block["weights"],
        {label: VehicleClass(label) for label in labels},
        **segmenter_options(block),
    )
    return VehicleFinder(segmenter, labels)


def build_part_analyzer(vision: dict):
    from src.vision.parts import PartAnalyzer

    block = vision.get("orientation")
    orienter = None
    if block:
        from src.vision.orientation import OrientationModel

        orienter = OrientationModel(block["weights"], block.get("size", "base"))
    return PartAnalyzer(
        build_segmenter(vision["parts"]),
        orienter,
        min_confidence=float((block or {}).get("min_confidence", 0.5)),
    )


def build_worker_services(config: dict) -> WorkerServices:
    # Imported here so the API process never pulls in OpenCV-heavy stage code
    from src.core.tracing import setup_tracing
    from src.pipeline.stages import (
        CostStage,
        DamageStage,
        LoadPhotosStage,
        PartsStage,
        VehicleStage,
    )
    engine = make_engine(config["database"]["url"])
    session_factory = make_session_factory(engine)
    file_store = build_file_store(config)
    setup_tracing(config.get("tracing"))

    vision = config["vision"]
    damage = vision.get("damage")
    vehicle = vision.get("vehicle")
    cost = config.get("cost", {})

    stages = [
        LoadPhotosStage(file_store),
        VehicleStage(),
        PartsStage(
            build_part_analyzer(vision),
            build_vehicle_finder(vehicle) if vehicle else None,
        ),
        DamageStage(build_damage_analyzer(damage) if damage else None),
        CostStage(
            session_factory,
            default_segment=cost.get("default_segment", "mid"),
            min_confidence=float(cost.get("min_confidence", 0.5)),
        ),
    ]
    advice_queue = CeleryJobQueue(config["queue"]["broker_url"], ADVISE_TASK)
    return WorkerServices(
        config=config,
        engine=engine,
        session_factory=session_factory,
        file_store=file_store,
        runner=PipelineRunner(
            stages,
            session_factory,
            then=advice_queue.enqueue,
            max_attempts=JobSettings.from_config(config).max_attempts,
        ),
    )


def build_advice_services(config: dict) -> AdviceServices:
    from src.advice.advisor import Advisor
    from src.advice.rules import RuleBase
    from src.core.tracing import setup_tracing
    from src.llm import build_llm
    from src.pipeline.advice import AdviceStage

    engine = make_engine(config["database"]["url"])
    session_factory = make_session_factory(engine)
    setup_tracing(config.get("tracing"))
    advisor = Advisor(
        build_llm((config.get("llm") or {}).get("advice")), RuleBase(session_factory)
    )
    days = (config.get("retention") or {}).get("days")
    jobs = JobSettings.from_config(config)
    return AdviceServices(
        config=config,
        engine=engine,
        session_factory=session_factory,
        file_store=build_file_store(config),
        runner=PipelineRunner(
            [AdviceStage(advisor, session_factory)],
            session_factory,
            max_attempts=jobs.max_attempts,
        ),
        retention_days=None if days is None else int(days),
        jobs=jobs,
    )
