import uuid
from decimal import Decimal

import numpy as np
import pytest

from src.advice.advisor import Advisor
from src.cost.records import load_estimate
from src.db.models import Assessment, Photo
from src.db.session import create_tables, make_engine, make_session_factory
from src.domain.status import initial_stages
from src.pipeline.advice import AdviceStage
from src.pipeline.runner import PipelineRunner
from src.pipeline.stages import (
    CostStage,
    DamageStage,
    LoadPhotosStage,
    PartsStage,
    VehicleStage,
    shrink,
)
from src.storage.file_store import InMemoryFileStore
from src.vision.damage import DamageAnalyzer
from src.vision.frame import Frame
from src.vision.orientation import Orientation
from src.vision.parts import PartAnalyzer
from src.vision.schemas import Detection
from tests.conftest import image_bytes, new_owner


def detection(label, box):
    x1, y1, x2, y2 = box
    return Detection(label, 0.9, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], box)


class FakeSegmenter:
    def __init__(self, detections=()):
        self.detections = list(detections)
        self.shapes = []

    def predict(self, image):
        self.shapes.append(image.shape)
        return self.detections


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
        assessment.owner_id = new_owner(session)
        session.add(assessment)
        session.commit()
    return assessment.id


def vision_stages(sessions, store, segmenter=None, **overrides):
    stages = {
        "photos": LoadPhotosStage(store),
        "vehicle": VehicleStage(),
        "parts": PartsStage(PartAnalyzer(segmenter or FakeSegmenter())),
        "damage": DamageStage(DamageAnalyzer(FakeSegmenter())),
        "cost": CostStage(sessions, fetch_rate=lambda day: Decimal("41.5")),
    }
    stages.update(overrides)
    return list(stages.values())


def runner(sessions, store, segmenter=None, **overrides):
    advice = overrides.pop("advice", AdviceStage())
    stages = vision_stages(sessions, store, segmenter, **overrides)
    return PipelineRunner([*stages, advice], sessions)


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
    assert assessment.results["damage"]["damaged_parts"] == []
    assert "advice" in assessment.results


def test_without_a_damage_model_the_damage_and_cost_stages_are_skipped(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)

    runner(sessions, store, damage=DamageStage()).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert assessment.status == "done"
    assert (assessment.stages["damage"], assessment.stages["cost"]) == ("skipped", "skipped")
    assert assessment.stages["advice"] == "done"
    assert "damage" not in assessment.results


def test_the_advice_worker_skips_what_needs_a_stage_skipped_before_it(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    PipelineRunner(
        vision_stages(sessions, store, damage=DamageStage()), sessions, then=lambda _: None
    ).run(assessment_id)

    class NeedsCost(AdviceStage):
        needs = ("cost",)

    PipelineRunner([NeedsCost()], sessions).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert (assessment.status, assessment.stages["advice"]) == ("done", "skipped")


def test_the_cost_is_kept_as_rows_only(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)

    runner(sessions, store).run(assessment_id)

    assert "cost" not in load(sessions, assessment_id).results
    with sessions() as session:
        assert load_estimate(session, assessment_id)["lines"] == []


def test_the_vision_stages_hand_the_assessment_over_for_advice(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    handed = []

    PipelineRunner(vision_stages(sessions, store), sessions, then=handed.append).run(
        assessment_id
    )

    assessment = load(sessions, assessment_id)
    assert handed == [assessment_id]
    assert (assessment.status, assessment.stages["cost"]) == ("running", "done")
    assert assessment.stages["advice"] == "pending"


def test_the_advice_worker_finishes_from_the_stored_results(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    PipelineRunner(vision_stages(sessions, store), sessions, then=lambda _: None).run(
        assessment_id
    )
    seen = {}

    class Recording(Advisor):
        def advise(self, lot, results):
            seen.update(results)
            return super().advise(lot, results)

    PipelineRunner([AdviceStage(Recording(None), sessions)], sessions).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert (assessment.status, assessment.results["advice"]["source"]) == ("done", "template")
    assert {"photos", "vehicle", "damage", "cost"} <= seen.keys()


def test_a_failed_hand_over_fails_the_next_stage(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)

    def broker_down(_):
        raise ConnectionError("broker down")

    PipelineRunner(vision_stages(sessions, store), sessions, then=broker_down).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert (assessment.status, assessment.stages["advice"]) == ("failed", "failed")
    assert assessment.error == "advice: not queued: broker down"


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
            detection("wheel", (2.0, 16.0, 7.0, 22.0)),
            detection("wheel", (24.0, 16.0, 29.0, 22.0)),
            detection("headlight", (28.0, 10.0, 31.0, 13.0)),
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


def test_an_output_that_does_not_match_its_model_fails_the_stage(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)

    class Renamed(VehicleStage):
        def run(self, ctx):
            output = super().run(ctx)
            output["maker"] = output.pop("make")
            return output

    runner(sessions, store, vehicle=Renamed()).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert (assessment.status, assessment.stages["vehicle"]) == ("failed", "failed")
    assert assessment.error.startswith("vehicle: the output does not match its model at vehicle.")
    assert "vehicle" not in assessment.results


def test_later_stages_see_the_outputs_as_they_are_stored(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    seen = {}

    class Damage(DamageStage):
        def run(self, ctx):
            seen.update(ctx.results)
            return super().run(ctx)

    segmenter = FakeSegmenter([detection("wheel", (2.0, 16.0, 7.0, 22.0))])
    runner(sessions, store, segmenter, damage=Damage()).run(assessment_id)

    stored = load(sessions, assessment_id).results
    assert seen["parts"] == stored["parts"]
    assert isinstance(stored["parts"][0]["detections"][0]["box"], list)


def test_an_assessment_deleted_during_its_run_stops_it_quietly(setup, caplog):
    caplog.set_level("INFO", logger="src.pipeline.runner")
    sessions, store = setup
    assessment_id = create(sessions, store)

    class Deleting(VehicleStage):
        def run(self, ctx):
            with sessions() as session:
                session.delete(session.get(Assessment, assessment_id))
                session.commit()
            raise RuntimeError("the estimate's assessment is gone")

    runner(sessions, store, vehicle=Deleting()).run(assessment_id)

    assert load(sessions, assessment_id) is None
    assert "was deleted during its run" in caplog.text
    assert "failed at stage" not in caplog.text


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
        PipelineRunner([DamageStage(), VehicleStage()], sessions, then=print)


def test_stages_short_of_the_last_need_a_hand_over(setup):
    sessions, _ = setup

    with pytest.raises(ValueError, match="do not match"):
        PipelineRunner([VehicleStage()], sessions)


def test_large_photos_are_shrunk_and_coordinates_scaled_back(setup):
    image = np.zeros((1000, 4096, 3), dtype=np.uint8)

    small, scale = shrink(image, max_side=2048)

    assert small.shape[:2] == (500, 2048)
    assert scale == 0.5

    segmenter = FakeSegmenter([detection("bumper", (10.0, 20.0, 30.0, 40.0))])
    out = PartAnalyzer(segmenter).analyze(Frame.whole(small, scale))
    assert out["detections"][0]["box"] == [20.0, 40.0, 60.0, 80.0]


def test_a_finished_assessment_is_not_run_again(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    runner(sessions, store).run(assessment_id)
    finished = load(sessions, assessment_id).updated_at

    runner(sessions, store).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert (assessment.status, assessment.updated_at) == ("done", finished)


def test_a_failed_assessment_is_not_run_again(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    with sessions() as session:
        session.get(Assessment, assessment_id).status = "failed"
        session.commit()

    runner(sessions, store).run(assessment_id)

    assert set(load(sessions, assessment_id).stages.values()) == {"pending"}


def test_a_job_delivered_too_often_fails_at_the_step_it_kept_stopping_in(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    with sessions() as session:
        assessment = session.get(Assessment, assessment_id)
        assessment.status = "running"
        assessment.stages = {**assessment.stages, "photos": "done", "vehicle": "done",
                             "parts": "running"}
        assessment.attempts = 2
        session.commit()

    PipelineRunner(vision_stages(sessions, store), sessions, then=print, max_attempts=2).run(
        assessment_id
    )

    assessment = load(sessions, assessment_id)
    assert assessment.status == "failed"
    assert assessment.attempts == 3
    assert assessment.error == "parts: the worker stopped during this step 2 times; giving up."
    assert [assessment.stages[name] for name in ("vehicle", "parts", "damage", "advice")] == [
        "done", "failed", "skipped", "skipped",
    ]


def test_each_delivery_is_counted(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)

    runner(sessions, store).run(assessment_id)

    assert load(sessions, assessment_id).attempts == 1


def test_the_hand_over_starts_the_count_again_for_the_next_worker(setup):
    sessions, store = setup
    assessment_id = create(sessions, store)
    counted = []

    def hand_over(handed_id):
        counted.append(load(sessions, handed_id).attempts)

    PipelineRunner(vision_stages(sessions, store), sessions, then=hand_over).run(assessment_id)

    assert counted == [0]


def test_a_stage_past_the_time_limit_fails_with_a_plain_message(setup):
    from celery.exceptions import SoftTimeLimitExceeded

    sessions, store = setup
    assessment_id = create(sessions, store)

    class Slow:
        name = "damage"

        def run(self, ctx):
            raise SoftTimeLimitExceeded()

    runner(sessions, store, damage=Slow()).run(assessment_id)

    assessment = load(sessions, assessment_id)
    assert assessment.error == "damage: the run took longer than its time limit."
    assert (assessment.stages["damage"], assessment.stages["cost"]) == ("failed", "skipped")
