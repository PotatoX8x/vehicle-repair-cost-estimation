import uuid
from decimal import Decimal

import numpy as np
import pytest

from src.db.models import Assessment, Photo
from src.db.session import create_tables, make_engine, make_session_factory
from src.domain.status import initial_stages
from src.pipeline.runner import PipelineRunner
from src.pipeline.stages import (
    AdviceStage,
    CostStage,
    DamageStage,
    LoadPhotosStage,
    PartsStage,
    VehicleStage,
    shrink,
)
from src.storage.file_store import InMemoryFileStore
from src.vision.frame import Frame
from src.vision.orientation import Orientation
from src.vision.parts import PartAnalyzer
from src.vision.schemas import Detection, SegmentationResult
from tests.conftest import image_bytes


def detection(label, box):
    x1, y1, x2, y2 = box
    return Detection(label, 0.9, (0, 0, 0), [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], box)


class FakeSegmenter:
    def __init__(self, detections=()):
        self.detections = list(detections)
        self.shapes = []

    def predict(self, image):
        self.shapes.append(image.shape)
        return SegmentationResult(image=image, counts={}, colors={}, detections=self.detections)


@pytest.fixture
def setup():
    engine = make_engine("sqlite:///:memory:")
    create_tables(engine)
    sessions = make_session_factory(engine)
    store = InMemoryFileStore()
    return sessions, store


def create(sessions, store, photos=1, lot=None, data=None):
    assessment = Assessment(
        id=uuid.uuid4(), status="queued", stages=initial_stages(), lot=lot or {}, results={}
    )
    for position in range(photos):
        key = f"p{position}.jpg"
        store.put(key, data or image_bytes("JPEG"), "image/jpeg")
        assessment.photos.append(
            Photo(
                position=position,
                filename=key,
                content_type="image/jpeg",
                storage_key=key,
                width=32,
                height=24,
                size_bytes=1,
            )
        )
    with sessions() as session:
        session.add(assessment)
        session.commit()
    return assessment.id


def runner(sessions, store, segmenter=None, **overrides):
    stages = {
        "photos": LoadPhotosStage(store),
        "vehicle": VehicleStage(),
        "parts": PartsStage(PartAnalyzer(segmenter or FakeSegmenter())),
        "damage": DamageStage(),
        "cost": CostStage(sessions, fetch_rate=lambda day: Decimal("41.5")),
        "advice": AdviceStage(),
    }
    stages.update(overrides)
    return PipelineRunner(list(stages.values()), sessions)


def load(sessions, assessment_id):
    with sessions() as session:
        return session.get(Assessment, assessment_id)


def test_successful_run_marks_every_stage_done(setup):
    sessions, store = setup
    assessment_id = create(sessions, store, photos=2, lot={"vin": "1HGCM82633A004352"})

    runner(sessions, store).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert assessment.status == "done"
    assert set(assessment.stages.values()) == {"done"}
    assert len(assessment.results["photos"]) == 2
    assert assessment.results["vehicle"]["vin_check_digit_ok"] is True
    assert assessment.results["damage"]["stub"] is True
    assert assessment.results["cost"]["lines"] == []


class FakeOrienter:
    def __init__(self, azimuth):
        self.azimuth = azimuth

    def estimate(self, image):
        return Orientation(self.azimuth, 0.0, 0.99)


def test_parts_are_named_from_the_orientation(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    # A side view with the nose on the right: the camera stands at the car's right
    segmenter = FakeSegmenter(
        [
            detection("Wheel", (2.0, 16.0, 7.0, 22.0)),
            detection("Wheel", (24.0, 16.0, 29.0, 22.0)),
            detection("Headlight", (28.0, 10.0, 31.0, 13.0)),
        ]
    )
    parts = PartsStage(PartAnalyzer(segmenter, FakeOrienter(270.0)))

    runner(sessions, store, segmenter, parts=parts).run(assessment_id)

    (photo,) = load(sessions, assessment_id).results["parts"]
    # Two wheels on the right flank: the one further towards the nose is the front one
    assert [(d["name"], d["side"], d["end"]) for d in photo["detections"]] == [
        ("rear right wheel", "right", "rear"),
        ("front right wheel", "right", "front"),
        ("front right headlight", "right", "front"),
    ]
    assert photo["orientation"]["sides"] == ["right"]


def test_failing_stage_fails_the_job_and_skips_the_rest(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)

    class Broken:
        name = "parts"

        def run(self, ctx):
            raise RuntimeError("model exploded")

    runner(sessions, store, parts=Broken()).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert assessment.status == "failed"
    assert assessment.error == "parts: model exploded"
    assert assessment.stages["photos"] == "done"
    assert assessment.stages["parts"] == "failed"
    assert assessment.stages["advice"] == "skipped"


def test_undecodable_photo_fails_the_photos_stage(setup):
    sessions, store = setup
    assessment_id = create(sessions, store, data=b"garbage")

    runner(sessions, store).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert assessment.stages["photos"] == "failed"


def test_missing_assessment_is_ignored(setup):
    sessions, store = setup

    runner(sessions, store).run(uuid.uuid4())


def test_stage_order_is_enforced(setup):
    sessions, _ = setup

    with pytest.raises(ValueError, match="do not match"):
        PipelineRunner([VehicleStage()], sessions)


def test_large_photos_are_shrunk_and_coordinates_scaled_back(setup):
    image = np.zeros((1000, 4096, 3), dtype=np.uint8)

    small, scale = shrink(image, max_side=2048)

    assert small.shape[:2] == (500, 2048)
    assert scale == 0.5

    segmenter = FakeSegmenter([detection("Bumper", (10.0, 20.0, 30.0, 40.0))])
    out = PartAnalyzer(segmenter).analyze(Frame.whole(small, scale))
    assert out["detections"][0]["box"] == [20.0, 40.0, 60.0, 80.0]
