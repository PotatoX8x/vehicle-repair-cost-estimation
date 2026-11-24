"""Damage placement on parts, the per-part summary, and the damage stage."""

import uuid

import numpy as np
import pytest

from src.pipeline.context import LoadedPhoto, PhotoRef, PipelineContext
from src.pipeline.stages import DamageStage
from src.vision.damage import MIN_ON_PART, DamageAnalyzer, locate, summarise
from src.vision.frame import Frame
from src.vision.schemas import Detection, SegmentationResult


def square(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def part(label, box, kind=None, landmark=None, side=None, end=None):
    return {"label": label, "kind": kind or label, "landmark": landmark,
            "side": side, "end": end, "polygon": square(*box), "box": list(box)}


class FakeSegmenter:
    def __init__(self, detections):
        self.detections = detections

    def predict(self, image):
        return SegmentationResult(image=image, counts={}, colors={}, detections=self.detections)


def damage(label, box, confidence=0.8):
    return Detection(label, confidence, (255, 0, 0), [tuple(p) for p in square(*box)], box)


def test_damage_goes_to_the_part_holding_most_of_it():
    parts = [part("Door", (0, 0, 100, 100)), part("Hood", (100, 0, 200, 100))]
    placed = locate(square(60, 10, 120, 50), (60, 10, 120, 50), parts)

    assert placed["part_index"] == 0
    assert placed["part"] == "door"
    assert placed["on_part"] == pytest.approx(40 / 60, abs=0.02)


def test_the_landmark_name_and_position_are_carried_over():
    parts = [part("Headlight", (0, 0, 100, 100), landmark="front left headlight",
                  side="left", end="front")]
    placed = locate(square(10, 10, 50, 50), (10, 10, 50, 50), parts)

    assert placed["part"] == "front left headlight"
    assert (placed["side"], placed["end"]) == ("left", "front")


def test_part_share_is_the_fraction_of_the_part_covered():
    parts = [part("Door", (0, 0, 100, 100))]
    placed = locate(square(0, 0, 50, 50), (0, 0, 50, 50), parts)

    assert placed["part_share"] == pytest.approx(0.25, abs=0.02)


def test_damage_mostly_off_every_part_is_not_attached():
    parts = [part("Door", (0, 0, 100, 100))]
    # Only the last 5 of 100 columns lie on the door
    placed = locate(square(95, 0, 195, 20), (95, 0, 195, 20), parts)

    assert placed["on_part"] < MIN_ON_PART
    assert placed["part"] is None
    assert placed["part_index"] is None


def test_a_damage_type_prefers_the_part_it_belongs_to():
    # A broken lamp spilling over the bumper around a small headlight
    parts = [part("Front bumper", (0, 0, 200, 100), kind="Bumper"),
             part("Headlight", (40, 40, 60, 60))]
    box = (20, 20, 120, 80)

    assert locate(square(*box), box, parts)["part"] == "front bumper"
    assert locate(square(*box), box, parts, frozenset({"Headlight"}))["part"] == "headlight"


def test_without_parts_nothing_is_attached():
    placed = locate(square(0, 0, 10, 10), (0, 0, 10, 10), [])

    assert placed["part"] is None
    assert placed["on_part"] == 0.0


def test_a_degenerate_box_is_not_attached():
    parts = [part("Door", (0, 0, 100, 100))]

    assert locate(square(5, 5, 5, 5), (5, 5, 5, 5), parts)["part"] is None


def test_the_analyzer_scales_coordinates_back_to_the_stored_photo():
    segmenter = FakeSegmenter([damage("Dent", (10.0, 10.0, 20.0, 20.0))])
    parts = [part("Door", (0, 0, 100, 100))]
    frame = Frame.whole(np.zeros((50, 50, 3), np.uint8), 0.5)
    out = DamageAnalyzer(segmenter).analyze(frame, parts)

    det = out["detections"][0]
    assert det["box"] == [20.0, 20.0, 40.0, 40.0]
    assert det["part"] == "door"
    assert det["area"] == pytest.approx(400.0)


def test_the_analyzer_applies_the_configured_part_kinds():
    segmenter = FakeSegmenter([damage("Broken lamp", (20.0, 20.0, 120.0, 80.0))])
    parts = [part("Front bumper", (0, 0, 200, 100), kind="Bumper"),
             part("Front left headlight", (40, 40, 60, 60), kind="Headlight")]
    analyzer = DamageAnalyzer(segmenter, {"Broken lamp": ["Headlight", "Rear light"]})

    out = analyzer.analyze(Frame.whole(np.zeros((100, 200, 3), np.uint8)), parts)

    assert out["detections"][0]["part"] == "front left headlight"


def test_the_summary_lists_each_part_once_with_the_best_confidence():
    photos = [
        {"photo_id": "a", "detections": [
            {"label": "Dent", "confidence": 0.6, "part": "hood", "side": None,
             "end": "front", "part_share": 0.1},
            {"label": "Scratch", "confidence": 0.9, "part": "hood", "side": None,
             "end": "front", "part_share": 0.3},
        ]},
        {"photo_id": "b", "detections": [
            {"label": "Dent", "confidence": 0.8, "part": "hood", "side": None,
             "end": "front", "part_share": 0.2},
            {"label": "Crack", "confidence": 0.95, "part": None, "side": None,
             "end": None, "part_share": 0.0},
        ]},
    ]
    summary = summarise(photos)

    hood = summary[0]
    assert hood["part"] == "hood"
    assert hood["photos"] == 2
    assert hood["part_share"] == 0.3
    assert hood["damage"] == [{"type": "Scratch", "confidence": 0.9},
                              {"type": "Dent", "confidence": 0.8}]
    # Unplaced damage comes last even when it is the most confident
    assert summary[-1]["part"] is None


def test_an_empty_photo_set_summarises_to_nothing():
    assert summarise([{"photo_id": "a", "detections": []}]) == []


def context_with(parts):
    photo = PhotoRef(uuid.uuid4(), "p.jpg")
    ctx = PipelineContext(uuid.uuid4(), lot=None, photos=[photo])
    ctx.images[photo.id] = LoadedPhoto(np.zeros((100, 100, 3), np.uint8), 1.0)
    ctx.results["parts"] = [{"photo_id": str(photo.id), "detections": parts}]
    return ctx


def test_without_a_model_the_stage_is_a_stub():
    result = DamageStage().run(context_with([]))

    assert result["stub"] is True
    assert result["damaged_parts"] == []


def test_the_stage_places_damage_on_the_parts_of_the_same_photo():
    segmenter = FakeSegmenter([damage("Dent", (10.0, 10.0, 30.0, 30.0))])
    ctx = context_with([part("Hood", (0, 0, 50, 50))])

    result = DamageStage(DamageAnalyzer(segmenter)).run(ctx)

    assert "stub" not in result
    assert result["photos"][0]["detections"][0]["part"] == "hood"
    assert result["damaged_parts"][0]["part"] == "hood"
    assert result["damaged_parts"][0]["damage"][0]["type"] == "Dent"


def test_a_named_and_an_unnamed_sighting_of_a_part_merge():
    # The pose named the door on one photo; on the other it kept the model's label
    named = [part("Front left door", (0, 0, 100, 100), landmark="front left door")]
    unnamed = [part("Front left door", (0, 0, 100, 100))]
    photos = [
        {"photo_id": "a", "detections": [
            {"label": "Dent", "confidence": 0.7, "part_share": 0.1,
             **{k: v for k, v in locate(square(10, 10, 40, 40), (10, 10, 40, 40), named).items()
                if k in ("part", "side", "end")}}]},
        {"photo_id": "b", "detections": [
            {"label": "Scratch", "confidence": 0.6, "part_share": 0.1,
             **{k: v for k, v in locate(square(10, 10, 40, 40), (10, 10, 40, 40), unnamed).items()
                if k in ("part", "side", "end")}}]},
    ]

    (entry,) = summarise(photos)

    assert entry["part"] == "front left door"
    assert entry["photos"] == 2
