"""Orientation geometry, part naming, and loading the orientation model."""

import numpy as np
import pytest

from src.vision.frame import Frame, polygon_mask
from src.vision.orientation import (
    RENAMES,
    Orientation,
    OrientationModel,
    Part,
    Silhouette,
    car_centre,
    image_axes,
    object_image,
    part_name,
    place,
    place_parts,
    visible,
)
from src.vision.parts import PartAnalyzer
from src.vision.schemas import Detection, SegmentationResult


def facing(azimuth, elevation=0.0):
    return Orientation(azimuth, elevation, 0.99)


def test_facing_the_car_puts_its_left_on_the_image_right():
    nose, left = image_axes(0)

    assert left[0] == pytest.approx(1.0)
    assert np.linalg.norm(nose) == pytest.approx(0.0, abs=1e-9), "the nose points at the camera"


@pytest.mark.parametrize("azimuth, nose_x", [(90, -1.0), (270, 1.0)])
def test_from_a_flank_the_nose_points_sideways(azimuth, nose_x):
    nose, _ = image_axes(azimuth)

    assert nose[0] == pytest.approx(nose_x)


def test_from_above_the_nose_of_a_car_facing_the_camera_points_down_the_image():
    nose, _ = image_axes(0, elevation=30)

    assert nose[1] > 0


@pytest.mark.parametrize(
    "azimuth, sides, ends",
    [
        (0, {"left", "right"}, {"front"}),
        (30, {"left"}, {"front"}),
        (90, {"left"}, {"front", "rear"}),
        (150, {"left"}, {"rear"}),
        (180, {"left", "right"}, {"rear"}),
        (300, {"right"}, {"front"}),
    ],
)
def test_what_the_camera_sees(azimuth, sides, ends):
    assert visible(azimuth) == (sides, ends)


# A car filling a 100 x 100 frame
CAR = Silhouette(np.array([(x, y) for x in range(0, 101, 2) for y in range(0, 101, 2)], float))


def test_from_a_quarter_view_the_whole_near_flank_shows():
    # Front-left view: both left wheels show, and the nose points to the image left
    assert place((20, 60), CAR, facing(60), "Wheel")[:2] == ("left", "front")
    assert place((80, 60), CAR, facing(60), "Wheel")[:2] == ("left", "rear")


def test_from_a_quarter_view_both_lamps_of_the_near_end_show():
    # Front-left view: the front face is the band at the image left (the nose's
    # end), about 40% of the car at 30 degrees, and across it the car's left is
    # on the image right
    assert place((35, 50), CAR, facing(30), "Headlight")[:2] == ("left", "front")
    assert place((5, 50), CAR, facing(30), "Headlight")[:2] == ("right", "front")


def lamps(*boxes):
    return [Part(((x1 + x2) / 2, (y1 + y2) / 2), "Headlight", size=(x2 - x1, y2 - y1))
            for x1, y1, x2, y2 in boxes]


def sides(placed):
    return [side for side, _, _ in placed]


@pytest.mark.parametrize("azimuth", [30, 50, 65])
def test_two_lamps_far_apart_are_one_on_each_side(azimuth):
    # From the front left the car's left lies right in the photo
    placed = place_parts(lamps((2, 45, 8, 55), (14, 45, 20, 55)), CAR, facing(azimuth))

    assert sides(placed) == ["right", "left"]


def test_two_units_of_one_lamp_from_well_off_the_end_are_the_near_lamp():
    placed = place_parts(lamps((2, 45, 8, 55), (8, 45, 14, 55)), CAR, facing(65))

    assert sides(placed) == ["left", "left"]


def test_a_lone_lamp_from_well_off_the_end_is_the_near_one():
    assert sides(place_parts(lamps((2, 45, 8, 55)), CAR, facing(65))) == ["left"]
    assert sides(place_parts(lamps((2, 45, 8, 55)), CAR, facing(-65))) == ["right"]


def test_without_a_silhouette_a_lamp_side_stays_open():
    assert sides(place_parts(lamps((2, 45, 8, 55)), None, facing(65))) == [None]


def test_from_the_front_a_wheel_side_follows_the_position():
    assert place((80, 50), CAR, facing(0), "Wheel")[:2] == ("left", "front")
    assert place((20, 50), CAR, facing(0), "Wheel")[:2] == ("right", "front")


def test_from_a_flank_a_lamp_takes_the_near_side():
    assert place((20, 50), CAR, facing(90), "Rear light")[0] == "left"


def test_without_a_silhouette_only_the_view_decides():
    assert place((80, 50), None, facing(0), "Wheel") == (None, "front", False)
    assert place((80, 50), None, facing(60), "Wheel") == ("left", None, False)


def test_two_wheels_on_a_flank_are_told_apart_by_their_order():
    # Left flank (90°): the nose points to the image left, so the left wheel is the front one
    parts = [Part((70, 80), "Wheel"), Part((30, 80), "Wheel")]

    placed = place_parts(parts, None, facing(90))

    assert [p[:2] for p in placed] == [("left", "rear"), ("left", "front")]


def test_a_lone_wheel_is_compared_with_the_labelled_front_and_rear():
    # The front bumper and the trunk are labelled; the wheel lies nearer the bumper
    parts = [
        Part((10, 60), "Bumper", end="front"),
        Part((90, 50), "Trunk", end="rear"),
        Part((40, 80), "Wheel"),
    ]

    assert place_parts(parts, None, facing(90))[2][:2] == ("left", "front")


def test_without_references_the_silhouette_midpoint_decides():
    assert place_parts([Part((30, 80), "Wheel")], CAR, facing(90))[0][:2] == ("left", "front")
    assert place_parts([Part((30, 80), "Wheel")], None, facing(90))[0][:2] == ("left", None)


def test_a_labelled_end_is_kept():
    placed = place_parts([Part((90, 80), "Door", side="left", end="front")], CAR, facing(90))

    assert placed[0] == ("left", "front", False)


def test_what_the_label_says_is_kept_and_checked():
    side, _, conflict = place((0, 0), CAR, facing(30), "Mirror", side="right")

    assert side == "right"
    assert conflict, "the right flank is turned away from a front-left camera"
    assert not place((0, 0), CAR, facing(30), "Headlight", side="right", end="front")[2]
    assert place((0, 0), CAR, facing(30), "Rear light", side="left", end="rear")[2]


@pytest.mark.parametrize(
    "kind, side, end, name",
    [
        ("Wheel", "left", "front", "front left wheel"),
        ("Door", "right", "rear", "rear right door"),
        ("Mirror", "left", None, "left mirror"),
        ("Headlight", "right", "front", "front right headlight"),
        ("Rear light", "left", "rear", "rear left light"),
        ("Bumper", None, "rear", "rear bumper"),
        ("Fender", "left", None, "front left fender"),
        ("Quarter panel", "right", None, "rear right quarter panel"),
        ("Rocker panel", "left", None, "left rocker panel"),
        ("Window", "right", "rear", "rear right window"),
        ("License plate", None, "front", "front license plate"),
        ("Wheel", None, "front", None),
        ("Hood", None, None, None),
    ],
)
def test_part_names(kind, side, end, name):
    assert part_name(kind, side, end) == name


def subject_frame():
    image = np.zeros((100, 100, 3), np.uint8)
    image[:, :, 2] = 200  # red in BGR
    mask = polygon_mask([(20, 40), (60, 40), (60, 80), (20, 80)], (0, 0), (100, 100))
    return Frame(image, mask=mask)


def test_the_subject_is_cut_out_on_white_and_squared():
    out = object_image(subject_frame())

    assert out.shape[0] == out.shape[1] == int(41 / 0.85)
    assert tuple(out[0, 0]) == (255, 255, 255)
    assert tuple(out[out.shape[0] // 2, out.shape[1] // 2]) == (200, 0, 0), "RGB"


def test_without_a_mask_the_whole_frame_is_used():
    frame = Frame(np.zeros((10, 20, 3), np.uint8))

    assert object_image(frame).shape == (10, 20, 3)
    assert car_centre(frame) == (10.0, 5.0)


def test_the_car_centre_is_the_centre_of_its_mask():
    assert car_centre(subject_frame()) == pytest.approx((40.0, 60.0))


class FakeSegmenter:
    def __init__(self, detections):
        self.detections = detections

    def predict(self, image):
        return SegmentationResult(image=image, counts={}, colors={}, detections=self.detections)


class FakeOrienter:
    def __init__(self, orientation):
        self.orientation = orientation

    def estimate(self, image):
        return self.orientation


def det(label, box, kind=None, side=None, end=None):
    x1, y1, x2, y2 = box
    return Detection(
        label,
        0.9,
        (0, 0, 0),
        [(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
        box,
        kind=kind,
        side=side,
        end=end,
    )


def test_the_analyzer_names_what_labels_leave_open_and_flags_conflicts():
    mask = polygon_mask([(0, 0), (99, 0), (99, 99), (0, 99)], (0, 0), (100, 100))
    frame = Frame(np.zeros((100, 100, 3), np.uint8), mask=mask)
    segmenter = FakeSegmenter(
        [
            det("Wheel", (10.0, 70.0, 30.0, 90.0)),
            det("Front door", (40.0, 40.0, 60.0, 60.0), kind="Door", end="front"),
            det("Right mirror", (70.0, 30.0, 80.0, 40.0), kind="Mirror", side="right"),
            det("Hood", (60.0, 30.0, 90.0, 50.0)),
        ]
    )

    out = PartAnalyzer(segmenter, FakeOrienter(facing(60))).analyze(frame)
    by_label = {d["label"]: d for d in out["detections"]}

    assert by_label["Wheel"]["name"] == "front left wheel"
    assert by_label["Front door"]["name"] == "front left door"
    assert by_label["Right mirror"]["name"] == "right mirror", "the label is never overruled"
    assert by_label["Right mirror"]["conflict"]
    assert by_label["Hood"]["name"] == "hood"
    assert out["orientation"]["azimuth"] == 60


def test_an_unsure_orientation_is_not_used():
    frame = Frame(np.zeros((100, 100, 3), np.uint8))
    segmenter = FakeSegmenter([det("Wheel", (10.0, 70.0, 30.0, 90.0))])

    out = PartAnalyzer(segmenter, FakeOrienter(Orientation(60, 0, 0.2))).analyze(frame)

    assert out["orientation"] is None
    assert out["detections"][0]["name"] == "wheel"


def test_without_an_orientation_model_labels_still_give_names():
    frame = Frame(np.zeros((100, 100, 3), np.uint8))
    segmenter = FakeSegmenter(
        [det("Front left door", (40.0, 40.0, 60.0, 60.0), kind="Door", side="left", end="front")]
    )

    out = PartAnalyzer(segmenter).analyze(frame)

    assert out["detections"][0]["name"] == "front left door"


def test_a_checkpoint_in_the_old_layout_loads_strictly(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from src.vision.orientation import _Network

    config = transformers.Dinov2Config(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        image_size=28,
        patch_size=14,
    )
    config.save_pretrained(tmp_path / "base")
    transformers.BitImageProcessor(
        size={"shortest_edge": 28},
        crop_size={"height": 28, "width": 28},
        do_center_crop=True,
    ).save_pretrained(tmp_path / "base")
    state = _Network(transformers.Dinov2Model(config), 722).state_dict()
    for old, new in RENAMES.items():
        state = {key.replace(new, old): value for key, value in state.items()}
    torch.save(state, tmp_path / "base.pt")

    model = OrientationModel(tmp_path, "base", device="cpu")
    result = model.estimate(np.zeros((40, 30, 3), np.uint8))

    assert 0 <= result.azimuth < 360
    assert 0 <= result.confidence <= 1


def test_missing_weights_say_how_to_get_them(tmp_path):
    pytest.importorskip("transformers")
    with pytest.raises(FileNotFoundError, match="orientation download"):
        OrientationModel(tmp_path, "base")


def test_three_touching_lamp_boxes_from_well_off_the_end_are_the_near_lamp():
    # Two lamps joined by a light bar, or one lamp of three units: the boxes
    # cannot tell, so none of them is taken for the far lamp
    placed = place_parts(lamps((2, 45, 8, 55), (8, 48, 14, 52), (14, 45, 20, 55)), CAR, facing(65))

    assert sides(placed) == ["left", "left", "left"]


def test_a_box_holding_two_units_opens_no_gap_between_them():
    placed = place_parts(lamps((2, 45, 14, 55), (2, 45, 7, 55), (9, 45, 14, 55)), CAR, facing(65))

    assert sides(placed) == ["left", "left", "left"]
