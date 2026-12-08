"""Picking the subject vehicle, framing it, and filtering detections by it."""

import uuid

import numpy as np
import pytest

from src.pipeline.context import LoadedPhoto, PhotoRef, PipelineContext
from src.pipeline.stages import DamageStage, PartsStage
from src.settings import DEFAULT_TUNING, FramingTuning
from src.vision.damage import DamageAnalyzer
from src.vision.frame import Frame, polygon_mask
from src.vision.parts import PartAnalyzer
from src.vision.schemas import Detection
from src.vision.vehicle import VehicleFinder, crop_box, prominence


def square(x1, y1, x2, y2):
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def det(label, box, confidence=0.9):
    return Detection(label, confidence, square(*box), tuple(float(v) for v in box))


class FakeSegmenter:
    def __init__(self, detections):
        self.detections = detections
        self.shapes = []

    def predict(self, image):
        self.shapes.append(image.shape[:2])
        return self.detections


def test_a_central_vehicle_beats_a_larger_one_in_the_corner():
    central = prominence((350, 250, 650, 450), 1000, 700)
    corner = prominence((0, 0, 420, 300), 1000, 700)

    assert central > corner


def test_prominence_is_zero_for_an_empty_box():
    assert prominence((10, 10, 10, 50), 100, 100) == 0.0


def test_the_crop_grows_by_the_margin_and_stays_inside_the_photo():
    assert crop_box((100, 100, 200, 150), 1000, 700, margin=0.1) == (90, 95, 210, 155)
    assert crop_box((0, 0, 1000, 700), 1000, 700, margin=0.1) == (0, 0, 1000, 700)


def test_the_most_prominent_vehicle_is_framed():
    image = np.zeros((1000, 1000, 3), np.uint8)
    finder = VehicleFinder(
        FakeSegmenter(
            [
                det("car", (0, 0, 150, 150)),  # corner
                det("car", (400, 400, 600, 600)),  # centre
                det("person", (450, 450, 550, 550)),
            ]
        ),
        ["car", "truck"],
    )

    frame, vehicle = finder.frame(image)

    assert vehicle["box"] == [400.0, 400.0, 600.0, 600.0]
    assert vehicle["others"] == 1, "the person is not a vehicle"
    assert frame.origin == (384, 384)
    assert frame.image.shape[:2] == (232, 232)


def test_a_subject_filling_most_of_the_photo_is_not_cropped():
    image = np.zeros((100, 100, 3), np.uint8)
    side = int(100 * DEFAULT_TUNING.framing.max_crop**0.5) + 5
    finder = VehicleFinder(FakeSegmenter([det("car", (0, 0, side, side))]), ["car"])

    frame, vehicle = finder.frame(image)

    assert frame.image.shape[:2] == (100, 100)
    assert frame.mask is not None, "other vehicles are still filtered by the mask"
    assert vehicle["crop"] == [0.0, 0.0, 100.0, 100.0]


def test_the_framing_tuning_sets_the_crop_and_the_mask_filter():
    image = np.zeros((100, 100, 3), np.uint8)
    segmenter = FakeSegmenter([det("car", (20, 20, 80, 80))])
    tuning = FramingTuning(margin=0, max_crop=1, min_inside=0.9)

    frame, vehicle = VehicleFinder(segmenter, ["car"], tuning).frame(image)

    assert vehicle["crop"] == [20.0, 20.0, 80.0, 80.0]
    assert frame.min_inside == 0.9


NO_SUBJECT = [[], [det("car", (0, 0, 10, 10))], [det("person", (0, 0, 90, 90))]]


@pytest.mark.parametrize("found", NO_SUBJECT)
def test_without_a_clear_subject_the_whole_photo_is_analysed(found):
    image = np.zeros((100, 100, 3), np.uint8)

    frame, vehicle = VehicleFinder(FakeSegmenter(found), ["car"]).frame(image)

    assert vehicle is None
    assert frame.mask is None
    assert frame.image.shape[:2] == (100, 100)


def test_frame_coordinates_go_back_to_the_stored_photo():
    frame = Frame(np.zeros((10, 10, 3), np.uint8), origin=(100, 50), scale=0.5)

    assert frame.to_stored([(10, 20)]) == [[220.0, 140.0]]
    assert frame.box_to_stored((0, 0, 10, 10)) == [200.0, 100.0, 220.0, 120.0]


def test_frame_keeps_only_detections_mostly_on_the_subject():
    mask = polygon_mask(square(0, 0, 50, 100), (0, 0), (100, 100))
    frame = Frame(np.zeros((100, 100, 3), np.uint8), mask=mask)

    assert frame.keeps(square(10, 10, 40, 40))
    assert frame.keeps(square(30, 10, 60, 40)), "two thirds on the subject"
    assert not frame.keeps(square(60, 10, 90, 40))
    assert Frame.whole(frame.image).keeps(square(60, 10, 90, 40))


def test_parts_off_the_subject_are_dropped_before_the_pose_fit():
    mask = polygon_mask(square(0, 0, 50, 100), (0, 0), (100, 100))
    frame = Frame(np.zeros((100, 100, 3), np.uint8), origin=(10, 0), mask=mask)
    segmenter = FakeSegmenter([det("door", (5, 5, 45, 45)), det("door", (60, 5, 95, 45))])

    out = PartAnalyzer(segmenter).analyze(frame)

    assert [d["box"] for d in out["detections"]] == [[15.0, 5.0, 55.0, 45.0]]


def context(image):
    photo = PhotoRef(uuid.uuid4(), "p.jpg")
    ctx = PipelineContext(uuid.uuid4(), lot=None, photos=[photo])
    ctx.images[photo.id] = LoadedPhoto(image, 1.0)
    return ctx, photo


def test_the_damage_stage_looks_at_the_frame_the_parts_stage_chose():
    image = np.zeros((1000, 1000, 3), np.uint8)
    ctx, photo = context(image)
    finder = VehicleFinder(FakeSegmenter([det("car", (400, 400, 600, 600))]), ["car"])
    damage_model = FakeSegmenter([det("dent", (50, 50, 80, 80))])

    parts = PartsStage(PartAnalyzer(FakeSegmenter([])), finder).run(ctx)
    ctx.results["parts"] = parts
    damage = DamageStage(DamageAnalyzer(damage_model)).run(ctx)

    assert parts[0]["vehicle"]["label"] == "car"
    assert damage_model.shapes == [(232, 232)]
    assert damage["photos"][0]["detections"][0]["box"] == [434.0, 434.0, 464.0, 464.0]


def test_without_a_finder_the_parts_stage_analyses_the_whole_photo():
    image = np.zeros((40, 60, 3), np.uint8)
    ctx, photo = context(image)
    segmenter = FakeSegmenter([])

    parts = PartsStage(PartAnalyzer(segmenter)).run(ctx)

    assert parts[0]["vehicle"] is None
    assert segmenter.shapes == [(40, 60)]


def test_a_box_touching_the_frame_border_runs_out_of_the_photo():
    import numpy as np

    from src.vision.frame import Frame

    frame = Frame(np.zeros((100, 200, 3), np.uint8))

    assert frame.at_edge((0, 10, 50, 50))
    assert frame.at_edge((150, 10, 200, 50))
    assert not frame.at_edge((10, 10, 190, 90))
