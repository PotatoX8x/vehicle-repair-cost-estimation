"""Damage placement on parts, the per-part summary, and the damage stage."""

import itertools
import uuid

import numpy as np
import pytest

from src.pipeline.context import LoadedPhoto, PhotoRef, PipelineContext, StageSkipped
from src.pipeline.stages import DamageStage
from src.settings import DEFAULT_TUNING
from src.vision.damage import (
    DamageAnalyzer,
    locate,
    part_instances,
    summarise,
)
from src.vision.frame import Frame
from src.vision.schemas import Detection


def square(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def part(label, box, kind=None, name=None, side=None, end=None):
    return {"label": label, "kind": kind or label, "name": name,
            "side": side, "end": end, "polygon": square(*box), "box": list(box)}


class FakeSegmenter:
    def __init__(self, detections):
        self.detections = detections

    def predict(self, image):
        return self.detections


def damage(label, box, confidence=0.8):
    return Detection(label, confidence, [tuple(p) for p in square(*box)], box)


def test_damage_goes_to_the_part_holding_most_of_it():
    parts = [part("door", (0, 0, 100, 100)), part("hood", (100, 0, 200, 100))]
    placed = locate(square(60, 10, 120, 50), (60, 10, 120, 50), parts)

    assert placed["part_index"] == 0
    assert placed["part"] == "door"
    assert placed["on_part"] == pytest.approx(40 / 60, abs=0.02)


def test_the_part_name_and_position_are_carried_over():
    parts = [part("headlight", (0, 0, 100, 100), name="front left headlight",
                  side="left", end="front")]
    placed = locate(square(10, 10, 50, 50), (10, 10, 50, 50), parts)

    assert placed["part"] == "front left headlight"
    assert (placed["side"], placed["end"]) == ("left", "front")


def test_part_share_is_the_fraction_of_the_part_covered():
    parts = [part("door", (0, 0, 100, 100))]
    placed = locate(square(0, 0, 50, 50), (0, 0, 50, 50), parts)

    assert placed["part_share"] == pytest.approx(0.25, abs=0.02)


def test_damage_mostly_off_every_part_is_not_attached():
    parts = [part("door", (0, 0, 100, 100))]
    # Only the last 5 of 100 columns lie on the door
    placed = locate(square(95, 0, 195, 20), (95, 0, 195, 20), parts)

    assert placed["on_part"] < DEFAULT_TUNING.damage.min_on_part
    assert placed["part"] is None
    assert placed["part_index"] is None


def test_a_lower_min_on_part_attaches_damage_mostly_off_the_part():
    parts = [part("door", (0, 0, 100, 100))]

    placed = locate(square(95, 0, 195, 20), (95, 0, 195, 20), parts, min_on_part=0.01)

    assert placed["part"] == "door"


def test_a_damage_type_prefers_the_part_it_belongs_to():
    # A broken lamp spilling over the bumper around a small headlight
    parts = [part("Front bumper", (0, 0, 200, 100), kind="bumper"),
             part("headlight", (40, 40, 60, 60))]
    box = (20, 20, 120, 80)

    assert locate(square(*box), box, parts)["part"] == "front bumper"
    assert locate(square(*box), box, parts, frozenset({"headlight"}))["part"] == "headlight"


def test_without_parts_nothing_is_attached():
    placed = locate(square(0, 0, 10, 10), (0, 0, 10, 10), [])

    assert placed["part"] is None
    assert placed["on_part"] == 0.0


def test_a_degenerate_box_is_not_attached():
    parts = [part("door", (0, 0, 100, 100))]

    assert locate(square(5, 5, 5, 5), (5, 5, 5, 5), parts)["part"] is None


def test_the_analyzer_scales_coordinates_back_to_the_stored_photo():
    segmenter = FakeSegmenter([damage("dent", (10.0, 10.0, 20.0, 20.0))])
    parts = [part("door", (0, 0, 100, 100))]
    frame = Frame.whole(np.zeros((50, 50, 3), np.uint8), 0.5)
    out = DamageAnalyzer(segmenter).analyze(frame, parts)

    det = out["detections"][0]
    assert det["box"] == [20.0, 20.0, 40.0, 40.0]
    assert det["part"] == "door"
    # Whole pixels, edges included
    assert det["area"] == 21 * 21


def test_the_analyzer_applies_the_configured_part_kinds():
    segmenter = FakeSegmenter([damage("broken_lamp", (20.0, 20.0, 120.0, 80.0))])
    parts = [part("Front bumper", (0, 0, 200, 100), kind="bumper"),
             part("Front left headlight", (40, 40, 60, 60), kind="headlight")]
    analyzer = DamageAnalyzer(segmenter, {"broken_lamp": ["headlight", "rear_light"]})

    out = analyzer.analyze(Frame.whole(np.zeros((100, 200, 3), np.uint8)), parts)

    assert out["detections"][0]["part"] == "front left headlight"


def test_the_summary_lists_each_part_once_with_the_best_confidence():
    photos = [
        {"photo_id": "a", "detections": [
            {"label": "dent", "confidence": 0.6, "part": "hood", "side": None,
             "end": "front", "part_share": 0.1},
            {"label": "scratch", "confidence": 0.9, "part": "hood", "side": None,
             "end": "front", "part_share": 0.3},
        ]},
        {"photo_id": "b", "detections": [
            {"label": "dent", "confidence": 0.8, "part": "hood", "side": None,
             "end": "front", "part_share": 0.2},
            {"label": "crack", "confidence": 0.95, "part": None, "side": None,
             "end": None, "part_share": 0.0},
        ]},
    ]
    summary = summarise(photos)

    hood = summary[0]
    assert hood["part"] == "hood"
    assert hood["photos"] == 2
    assert hood["part_share"] == 0.3
    assert hood["damage"] == [{"type": "scratch", "confidence": 0.9, "share": 0.3},
                              {"type": "dent", "confidence": 0.8, "share": 0.2}]
    # Unplaced damage comes last even when it is the most confident
    assert summary[-1]["part"] is None


def found(label, part, share, confidence=0.9, side=None, end=None, kind="door", cut=False):
    return {"label": label, "confidence": confidence, "part": part, "kind": kind,
            "side": side, "end": end, "part_share": share, "part_cut": cut}


def test_each_damage_type_keeps_its_own_share():
    photos = [
        {"photo_id": "a", "detections": [found("scratch", "front left door", 0.6)]},
        {"photo_id": "b", "detections": [found("dent", "front left door", 0.05)]},
    ]

    (door,) = summarise(photos)

    assert {d["type"]: d["share"] for d in door["damage"]} == {"scratch": 0.6, "dent": 0.05}


def test_separate_damages_of_one_type_in_a_photo_add_up():
    dents = [found("dent", "front left door", 0.1) for _ in range(3)]

    (door,) = summarise([{"photo_id": "a", "detections": dents}])

    assert door["damage"][0]["share"] == 0.3


def test_the_same_damage_seen_from_two_photos_is_not_counted_twice():
    photos = [
        {"photo_id": "a", "detections": [found("dent", "front left door", 0.2)]},
        {"photo_id": "b", "detections": [found("dent", "front left door", 0.25)]},
    ]

    (door,) = summarise(photos)

    assert door["damage"][0]["share"] == 0.25
    assert door["photos"] == 2


def test_a_photo_cutting_the_part_off_counts_only_without_a_whole_view():
    close_up = {"photo_id": "a", "detections": [found("dent", "hood", 0.6, cut=True)]}
    whole = {"photo_id": "b", "detections": [found("dent", "hood", 0.2)]}

    assert summarise([close_up, whole])[0]["damage"][0]["share"] == 0.2
    assert summarise([close_up])[0]["damage"][0]["share"] == 0.6


def test_a_part_with_an_unknown_side_is_folded_into_the_one_it_can_be():
    photos = [
        {"photo_id": "a", "detections": [
            found("dent", "rear left door", 0.1, side="left", end="rear")]},
        {"photo_id": "b", "detections": [found("scratch", "rear door", 0.3, end="rear")]},
    ]

    (door,) = summarise(photos)

    assert door["part"] == "rear left door"
    assert door["merged"] == ["rear door"]
    assert sorted(d["type"] for d in door["damage"]) == ["dent", "scratch"]
    assert door["photos"] == 2


def test_a_part_that_could_be_several_stays_apart_and_ambiguous():
    photos = [
        {"photo_id": "a", "detections": [
            found("dent", "rear left door", 0.1, side="left", end="rear"),
            found("dent", "rear right door", 0.1, side="right", end="rear"),
        ]},
        {"photo_id": "b", "detections": [found("scratch", "rear door", 0.3, end="rear")]},
    ]

    summary = {entry["part"]: entry for entry in summarise(photos)}

    assert len(summary) == 3
    assert summary["rear door"]["ambiguous"]
    assert not summary["rear left door"]["ambiguous"]


def test_an_empty_photo_set_summarises_to_nothing():
    assert summarise([{"photo_id": "a", "detections": []}]) == []


def context_with(parts):
    photo = PhotoRef(uuid.uuid4(), "p.jpg")
    ctx = PipelineContext(uuid.uuid4(), lot=None, photos=[photo])
    image = np.zeros((100, 100, 3), np.uint8)
    ctx.images[photo.id] = LoadedPhoto(image, 1.0, Frame.whole(image))
    ctx.results["parts"] = [
        {"photo_id": str(photo.id), "detections": parts, "orientation": None}
    ]
    return ctx


def test_without_a_model_the_stage_is_skipped():
    with pytest.raises(StageSkipped):
        DamageStage().run(context_with([]))


def test_the_stage_refuses_a_photo_the_parts_stage_did_not_frame():
    ctx = context_with([])
    next(iter(ctx.images.values())).frame = None

    with pytest.raises(RuntimeError, match="did not analyse"):
        DamageStage(DamageAnalyzer(FakeSegmenter([]))).run(ctx)


def test_the_stage_places_damage_on_the_parts_of_the_same_photo():
    segmenter = FakeSegmenter([damage("dent", (10.0, 10.0, 30.0, 30.0))])
    ctx = context_with([part("hood", (0, 0, 50, 50))])

    result = DamageStage(DamageAnalyzer(segmenter)).run(ctx)

    assert result["photos"][0]["detections"][0]["part"] == "hood"
    assert result["damaged_parts"][0]["part"] == "hood"
    assert result["damaged_parts"][0]["damage"][0]["type"] == "dent"


def test_a_named_and_an_unnamed_sighting_of_a_part_merge():
    # The door was named on one photo; on the other only its label is known
    named = [part("Front left door", (0, 0, 100, 100), name="front left door")]
    unnamed = [part("Front left door", (0, 0, 100, 100))]
    photos = [
        {"photo_id": "a", "detections": [
            {"label": "dent", "confidence": 0.7, "part_share": 0.1,
             **{k: v for k, v in locate(square(10, 10, 40, 40), (10, 10, 40, 40), named).items()
                if k in ("part", "side", "end")}}]},
        {"photo_id": "b", "detections": [
            {"label": "scratch", "confidence": 0.6, "part_share": 0.1,
             **{k: v for k, v in locate(square(10, 10, 40, 40), (10, 10, 40, 40), unnamed).items()
                if k in ("part", "side", "end")}}]},
    ]

    (entry,) = summarise(photos)

    assert entry["part"] == "front left door"
    assert entry["photos"] == 2


def test_overlapping_outlines_of_one_damage_cover_the_part_once():
    segmenter = FakeSegmenter([damage("dent", (0.0, 0.0, 50.0, 100.0)),
                               damage("dent", (0.0, 0.0, 50.0, 100.0), 0.6)])
    parts = [part("door", (0, 0, 100, 100))]

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((100, 100, 3), np.uint8)), parts)
    (door,) = summarise([{"photo_id": "a", **out}])

    assert door["damage"][0]["share"] == pytest.approx(0.5, abs=0.02)


def headlight(share, index, side=None, name=None):
    return {**found("broken_lamp", name or "headlight", share, kind="headlight", side=side,
                    end="front"), "part_index": index}


def test_two_parts_of_one_name_in_a_photo_are_priced_apart():
    front = {"photo_id": "a", "detections": [headlight(0.4, 0), headlight(0.5, 1)]}

    summary = summarise([front])

    assert sorted(e["damage"][0]["share"] for e in summary) == [0.4, 0.5]
    assert not any(e["ambiguous"] for e in summary)


def test_two_parts_of_one_name_in_a_photo_are_never_folded_into_a_named_one():
    front = {"photo_id": "a", "detections": [headlight(0.4, 0), headlight(0.5, 1)]}
    side = {"photo_id": "b", "detections": [
        headlight(0.3, 0, side="left", name="left headlight")]}

    summary = summarise([front, side])

    named = [e for e in summary if e["part"] == "left headlight"]
    unnamed = [e for e in summary if e["part"] == "headlight"]
    assert named[0]["damage"][0]["share"] == 0.3
    assert not named[0]["ambiguous"] and named[0]["merged"] == []
    assert len(unnamed) == 2 and all(e["ambiguous"] for e in unnamed)


def test_a_part_is_not_folded_into_one_its_photo_shows_apart_from_it():
    photo = {"photo_id": "a", "detections": [
        {**found("dent", "rear left door", 0.1, side="left", end="rear"), "part_index": 0},
        {**found("scratch", "rear door", 0.3, end="rear"), "part_index": 1},
    ]}

    summary = {entry["part"]: entry for entry in summarise([photo])}

    assert set(summary) == {"rear left door", "rear door"}
    assert summary["rear left door"]["merged"] == []


def test_headlights_another_photo_shows_again_are_marked_alike():
    single = {"photo_id": "a", "detections": [headlight(0.6, 0)]}
    pair = {"photo_id": "b", "detections": [headlight(0.4, 0), headlight(0.5, 1)]}

    summary = summarise([single, pair])

    assert len(summary) == 3
    assert {(e["alike"], e["alike_firm"], e["ambiguous"]) for e in summary} == {
        ("headlight", 2, False)
    }


def test_headlights_only_one_photo_shows_are_not_marked_alike():
    pair = {"photo_id": "a", "detections": [headlight(0.4, 0), headlight(0.5, 1)]}

    assert {e["alike"] for e in summarise([pair])} == {None}


def test_a_part_found_in_two_overlapping_pieces_is_covered_as_one_part():
    named = {"kind": "door", "name": "front left door", "side": "left", "end": "front"}
    parts = [part("door", (0, 0, 100, 80), **named), part("door", (0, 20, 100, 100), **named)]
    segmenter = FakeSegmenter([damage("dent", (0.0, 0.0, 100.0, 30.0)),
                               damage("dent", (0.0, 70.0, 100.0, 100.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((101, 101, 3), np.uint8)), parts)
    (door,) = summarise([{"photo_id": "a", **out}])

    assert {d["part_index"] for d in out["detections"]} == {0, 1}
    assert door["damage"][0]["share"] == pytest.approx(0.6, abs=0.03)


def light(box, name=None, side=None):
    return part("rear_light", box, name=name, side=side, end="rear")


def test_units_of_one_light_that_only_touch_are_measured_one_by_one():
    parts = [light((0, 0, 60, 40), "rear left light", "left"),
             light((62, 5, 90, 35), "rear left light", "left")]
    segmenter = FakeSegmenter([damage("broken_lamp", (0.0, 0.0, 60.0, 40.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((100, 200, 3), np.uint8)), parts)
    (lamp,) = summarise([{"photo_id": "a", **out}])

    assert lamp["damage"][0]["share"] == pytest.approx(1.0, abs=0.02)
    assert out["detections"][0]["part_share"] == lamp["damage"][0]["share"]


def test_units_of_a_partly_named_light_that_touch_are_one_part():
    parts = [light((0, 0, 60, 40)), light((62, 5, 90, 35))]
    segmenter = FakeSegmenter([damage("broken_lamp", (0.0, 0.0, 60.0, 40.0)),
                               damage("scratch", (62.0, 5.0, 90.0, 35.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((100, 200, 3), np.uint8)), parts)
    (lamp,) = summarise([{"photo_id": "a", **out}])

    assert {d["type"] for d in lamp["damage"]} == {"broken_lamp", "scratch"}


def test_partly_named_lights_apart_from_each_other_are_two_parts():
    parts = [light((0, 0, 40, 40)), light((150, 0, 190, 40))]
    segmenter = FakeSegmenter([damage("broken_lamp", (0.0, 0.0, 40.0, 40.0)),
                               damage("broken_lamp", (150.0, 0.0, 190.0, 40.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((100, 200, 3), np.uint8)), parts)

    assert len(summarise([{"photo_id": "a", **out}])) == 2


def test_a_panel_found_in_pieces_side_by_side_is_measured_whole():
    named = {"kind": "door", "name": "rear left door", "side": "left", "end": "rear"}
    parts = [part("door", (0, 0, 100, 50), **named), part("door", (0, 51, 100, 100), **named)]
    segmenter = FakeSegmenter([damage("dent", (0.0, 30.0, 100.0, 50.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((101, 101, 3), np.uint8)), parts)
    (door,) = summarise([{"photo_id": "a", **out}])

    assert door["damage"][0]["share"] == pytest.approx(0.2, abs=0.02)


def test_a_part_named_like_a_larger_one_apart_from_it_is_kept_apart_and_unsure():
    parts = [light((0, 0, 60, 40), "rear left light", "left"),
             light((150, 0, 180, 20), "rear left light", "left")]
    segmenter = FakeSegmenter([damage("broken_lamp", (150.0, 0.0, 180.0, 20.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((100, 200, 3), np.uint8)), parts)
    (lamp,) = summarise([{"photo_id": "a", **out}])

    assert lamp["part"] == "rear left light"
    assert lamp["ambiguous"]


def test_the_summary_lists_the_photos_each_part_is_seen_in():
    photos = [{"photo_id": "b", "detections": [found("dent", "front left door", 0.1)]},
              {"photo_id": "a", "detections": [found("dent", "front left door", 0.2)]}]

    assert summarise(photos)[0]["photo_ids"] == ["a", "b"]


def test_a_part_named_like_a_larger_one_in_two_photos_is_one_unsure_line():
    def photo(photo_id, share):
        return {"photo_id": photo_id, "detections": [
            {**found("broken_lamp", "rear left light", share, kind="rear_light", side="left",
                     end="rear"), "part_index": 1, "instance": 1}]}

    (lamp,) = summarise([photo("a", 0.3), photo("b", 0.6)])

    assert lamp["ambiguous"] and lamp["photos"] == 2
    assert lamp["damage"][0]["share"] == 0.6


def test_a_panel_in_three_pieces_listed_out_of_order_is_one_part():
    named = {"kind": "door", "name": "rear left door", "side": "left", "end": "rear"}
    parts = [part("door", (0, 0, 100, 30), **named), part("door", (0, 70, 100, 100), **named),
             part("door", (0, 31, 100, 69), **named)]
    segmenter = FakeSegmenter([damage("dent", (0.0, 88.0, 100.0, 100.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((101, 101, 3), np.uint8)), parts)
    (door,) = summarise([{"photo_id": "a", **out}])

    assert not door["ambiguous"]
    assert door["damage"][0]["share"] == pytest.approx(0.13, abs=0.02)


def test_a_hood_split_by_something_in_front_of_it_is_one_part():
    parts = [part("hood", (0, 0, 100, 100)), part("hood", (150, 0, 250, 100))]
    segmenter = FakeSegmenter([damage("dent", (150.0, 0.0, 250.0, 50.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((101, 251, 3), np.uint8)), parts)
    (hood,) = summarise([{"photo_id": "a", **out}])

    assert not hood["ambiguous"]
    assert hood["damage"][0]["share"] == pytest.approx(0.25, abs=0.02)


def lights_in_every_order(boxes, damaged):
    """The firm and unsure lines a rear photo gives, for every order the pieces come in."""
    results = set()
    for order in itertools.permutations(range(len(boxes))):
        parts = [light(boxes[i]) for i in order]
        segmenter = FakeSegmenter([damage("broken_lamp", tuple(map(float, boxes[i])))
                                   for i in damaged])
        out = DamageAnalyzer(segmenter).analyze(
            Frame.whole(np.zeros((100, 320, 3), np.uint8)), parts)
        summary = summarise([{"photo_id": "a", **out}])
        results.add(tuple(sorted((e["ambiguous"], e["damage"][0]["share"]) for e in summary)))
    return results


LEFT_BODY, LEFT_LID = (0, 0, 40, 40), (42, 0, 80, 40)
BAR = (82, 10, 218, 30)
RIGHT_LID, RIGHT_BODY = (220, 0, 258, 40), (260, 0, 300, 40)


def test_lights_joined_by_a_bar_count_once_firmly_and_once_unsure_in_any_order():
    boxes = [LEFT_BODY, LEFT_LID, BAR, RIGHT_LID, RIGHT_BODY]

    assert lights_in_every_order(boxes, damaged=[0, 1]) == {((False, 1.0), (True, 1.0))}


def test_a_light_seen_whole_is_one_firm_line_in_any_order():
    assert lights_in_every_order([LEFT_BODY, LEFT_LID], damaged=[0, 1]) == {((False, 1.0),)}


def test_two_units_a_bar_and_a_lone_light_never_price_a_light_twice_firmly():
    boxes = [LEFT_BODY, LEFT_LID, BAR, (220, 0, 300, 40)]

    assert lights_in_every_order(boxes, damaged=[0, 1]) == {((False, 1.0), (True, 1.0))}


def test_a_bar_found_twice_never_prices_a_light_twice_firmly():
    boxes = [LEFT_BODY, LEFT_LID, BAR, (84, 12, 216, 30), RIGHT_LID, RIGHT_BODY]

    results = lights_in_every_order(boxes, damaged=[0, 1])

    assert results == {((False, 1.0), (True, 1.0))}


def test_the_named_part_is_the_largest_by_area_however_often_found():
    named = {"kind": "mirror", "name": "left mirror", "side": "left"}
    parts = [part("mirror", (0, 0, 100, 100), **named),
             part("mirror", (300, 0, 380, 80), **named), part("mirror", (305, 0, 385, 80), **named)]

    key_of, _, _ = part_instances(parts)

    assert key_of == {0: "left mirror", 1: "left mirror#1", 2: "left mirror#1"}


# From the front left, level: the car's left points right in the photo
FRONT_LEFT = {"azimuth": 45.0, "elevation": 0.0}


def fender(box, cut=False):
    return {**part("fender", box, name="front left fender", side="left", end="front"),
            "cut": cut}


def test_the_named_part_is_the_near_one_even_when_the_far_one_runs_out_of_the_photo():
    # The far fender at the far corner, cut by the frame; the near one in the middle
    parts = [fender((0, 100, 60, 200), cut=True), fender((300, 100, 700, 400))]

    key_of, _, _ = part_instances(parts, FRONT_LEFT)

    assert key_of == {0: "front left fender#1", 1: "front left fender"}


def test_the_named_part_is_the_near_one_even_when_the_frame_cuts_it_smaller():
    parts = [fender((300, 100, 380, 160)), fender((740, 100, 800, 150), cut=True)]

    key_of, _, _ = part_instances(parts, FRONT_LEFT)

    assert key_of == {0: "front left fender#1", 1: "front left fender"}


def test_from_the_right_the_near_part_lies_the_other_way():
    parts = [fender((0, 100, 60, 200), cut=True), fender((300, 100, 700, 400))]
    front_right = {"azimuth": -45.0, "elevation": 0.0}

    key_of, _, _ = part_instances(
        [{**p, "name": "front right fender", "side": "right"} for p in parts], front_right)

    assert key_of == {0: "front right fender", 1: "front right fender#1"}


def test_a_bar_joining_one_of_two_lights_named_by_position_adds_no_second_light():
    left, right = ("rear left light", "left"), ("rear right light", "right")
    parts = [light(LEFT_BODY, *left), light(LEFT_LID, *left), light(BAR, *left),
             light(RIGHT_LID, *right), light(RIGHT_BODY, *right)]
    segmenter = FakeSegmenter([damage("broken_lamp", (0.0, 0.0, 40.0, 40.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((100, 320, 3), np.uint8)), parts)

    assert [e["ambiguous"] for e in summarise([{"photo_id": "a", **out}])] == [False]


def test_named_lights_joined_by_a_bar_count_once_firmly_and_once_unsure():
    boxes = [(0, 0, 40, 40), (42, 10, 158, 30), (160, 0, 200, 40)]
    parts = [light(box, "rear left light", "left") for box in boxes]
    segmenter = FakeSegmenter([damage("broken_lamp", (0.0, 0.0, 40.0, 40.0)),
                               damage("crack", (160.0, 0.0, 200.0, 40.0))])

    out = DamageAnalyzer(segmenter).analyze(Frame.whole(np.zeros((100, 320, 3), np.uint8)), parts)
    summary = summarise([{"photo_id": "a", **out}])

    assert sorted(e["ambiguous"] for e in summary) == [False, True]
    assert all({d["type"] for d in e["damage"]} == {"broken_lamp", "crack"} for e in summary)


def test_an_unsure_second_light_is_never_folded_into_a_named_one():
    bar_photo = {"photo_id": "a", "detections": [
        {**found("broken_lamp", "rear light", 0.9, kind="rear_light", end="rear"),
         "part_index": 0, "instance": 0, "several": True}]}
    both = {"photo_id": "b", "detections": [
        {**found("scratch", "rear light", 0.1, kind="rear_light", end="rear"),
         "part_index": 0, "instance": 0},
        {**found("scratch", "rear right light", 0.1, kind="rear_light", side="right",
                 end="rear"), "part_index": 1, "instance": "rear right light"}]}

    summary = summarise([bar_photo, both])

    right = next(e for e in summary if e["part"] == "rear right light")
    assert right["merged"] == []
    assert [d["type"] for d in right["damage"]] == ["scratch"]


def test_of_two_parts_in_one_unsure_entry_the_whole_one_counts():
    def extra(share, cut, index):
        return {**found("dent", "left mirror", share, kind="mirror", side="left", cut=cut),
                "part_index": index, "instance": f"left mirror#{index}"}

    photos = [{"photo_id": "a", "detections": [extra(0.8, True, 1), extra(0.3, False, 2)]},
              {"photo_id": "b", "detections": [extra(0.1, False, 1)]}]

    (others,) = summarise(photos)

    assert others["damage"][0]["share"] == 0.3


def test_other_parts_of_one_name_are_one_unsure_line_whatever_their_order():
    def photo(photo_id, labels):
        return {"photo_id": photo_id, "detections": [
            {**found(label, "left mirror", share, kind="mirror", side="left"),
             "part_index": index, "instance": f"left mirror#{index}"}
            for index, (label, share) in enumerate(labels, 1)]}

    summary = summarise([photo("a", [("scratch", 0.1), ("dent", 0.2)]),
                         photo("b", [("dent", 0.3), ("scratch", 0.4)])])

    (others,) = summary
    assert others["ambiguous"]
    assert sorted((d["type"], d["share"]) for d in others["damage"]) == [
        ("dent", 0.3), ("scratch", 0.4)
    ]


def test_the_stage_tells_near_from_far_by_the_parts_stage_orientation():
    segmenter = FakeSegmenter([damage("dent", (5.0, 5.0, 25.0, 25.0))])
    # Seen from the front right, the far fender lies right of the near one; here
    # the near one is the smaller
    ctx = context_with([
        {**part("fender", (0, 0, 30, 30), name="front right fender", side="right"),
         "end": "front", "cut": True},
        {**part("fender", (40, 0, 99, 60), name="front right fender", side="right"),
         "end": "front"}])
    ctx.results["parts"][0]["orientation"] = {"azimuth": -45.0, "elevation": 0.0}

    result = DamageStage(DamageAnalyzer(segmenter)).run(ctx)

    assert result["photos"][0]["detections"][0]["instance"] == "front right fender"
    assert not result["damaged_parts"][0]["ambiguous"]


def headlight_part(box, cut=False):
    return {**part("headlight", box, name="front left headlight", side="left", end="front"),
            "cut": cut}


@pytest.mark.parametrize("orientation", [{"azimuth": 90.0, "elevation": 0.0},
                                         {"azimuth": 88.0, "elevation": 7.0}])
def test_from_the_side_the_larger_part_is_the_near_one(orientation):
    # The far headlight shows as a sliver right of the near one
    parts = [headlight_part((100, 100, 200, 160)), headlight_part((210, 110, 225, 150))]

    key_of, _, _ = part_instances(parts, orientation)

    assert key_of == {0: "front left headlight", 1: "front left headlight#1"}


def test_a_sliver_of_a_near_panel_does_not_take_its_name():
    door = {"kind": "door", "name": "front left door", "side": "left", "end": "front"}
    parts = [part("door", (400, 100, 700, 400), **door), part("door", (730, 100, 760, 400), **door)]

    key_of, _, _ = part_instances(parts, {"azimuth": 36.0, "elevation": 7.0})

    assert key_of == {0: "front left door", 1: "front left door#1"}


def test_a_far_wheel_showing_beside_the_near_one_is_kept_apart():
    wheel = {"kind": "wheel", "name": "front left wheel", "side": "left", "end": "front"}
    parts = [part("wheel", (100, 100, 200, 200), **wheel),
             part("wheel", (201, 150, 210, 190), **wheel)]

    key_of, _, _ = part_instances(parts, {"azimuth": 100.0, "elevation": 0.0})

    assert key_of == {0: "front left wheel", 1: "front left wheel#1"}


def test_a_cut_strip_along_the_near_edge_of_a_door_stays_with_the_door():
    door = {"kind": "door", "name": "front left door", "side": "left", "end": "front"}
    parts = [part("door", (0, 0, 400, 300), **door),
             {**part("door", (150, 300, 230, 318), **door), "cut": True}]

    for orientation in ({"azimuth": 60.0, "elevation": 10.0}, {"azimuth": 40.0, "elevation": 25.0}):
        key_of, _, _ = part_instances(parts, orientation)

        assert key_of == {0: "front left door", 1: "front left door"}


def test_a_small_box_inside_a_door_is_the_door_found_twice():
    door = {"kind": "door", "name": "front left door", "side": "left", "end": "front"}
    parts = [part("door", (100, 100, 130, 130), **door), part("door", (0, 0, 400, 300), **door)]

    key_of, _, _ = part_instances(parts, {"azimuth": 60.0, "elevation": 10.0})

    assert key_of == {0: "front left door", 1: "front left door"}
