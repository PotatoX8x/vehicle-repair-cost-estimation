"""Template fitting, tested on synthetic part layouts rather than a model."""

import numpy as np
import pytest

from src.vision import pose
from src.vision.constants import GOOD_FIT, TAIL_BED, TAIL_BOOT, TAIL_HATCH
from src.vision.templates import SHAPES, TEMPLATES, build

# A saloon photographed from its left flank: nose to the image left, both wheels
# and both doors along the body, tail parts to the right
SIDE_ON_CLASSES = ["Headlight", "Hood", "Windscreen", "Mirror", "Wheel", "Wheel",
                   "Door", "Door", "Rear glass", "Trunk", "Rear light"]
SIDE_ON_CENTRES = np.array([
    [0.08, 0.55], [0.16, 0.48], [0.28, 0.38], [0.33, 0.45],
    [0.22, 0.72], [0.72, 0.72], [0.40, 0.52], [0.56, 0.52],
    [0.66, 0.38], [0.82, 0.48], [0.90, 0.52],
])


def boxes_for(centres, width=800, height=600, half=20):
    """Plausible boxes around normalised centres, in pixels."""
    x = centres[:, 0] * width
    y = centres[:, 1] * height
    return np.column_stack([x - half, y - half, x + half, y + half])


def test_every_shape_builds():
    assert set(TEMPLATES) == {shape.name for shape in SHAPES}


def test_landmark_arrays_agree_in_length():
    for template in TEMPLATES.values():
        assert len(template.xyz) == len(template)
        assert len(template.normals) == len(template)
        assert len(template.classes) == len(template)
        assert len(template.sides) == len(template)
        assert len(template.ends) == len(template)


def test_normals_are_unit_length():
    for template in TEMPLATES.values():
        lengths = np.linalg.norm(template.normals, axis=1)
        assert np.allclose(lengths, 1.0)


def test_wireframe_edges_index_real_vertices():
    for template in TEMPLATES.values():
        assert template.edges
        highest = max(max(edge) for edge in template.edges)
        assert highest < len(template.vertices)


@pytest.mark.parametrize(("shape", "doors"), [("coupe", 2), ("sedan", 4)])
def test_door_count_follows_the_body_style(shape, doors):
    assert sum("door" in name for name in TEMPLATES[shape].names) == doors


@pytest.mark.parametrize("tail", [TAIL_BOOT, TAIL_HATCH, TAIL_BED])
def test_every_tail_treatment_builds(tail):
    shape = TEMPLATES["sedan"].shape
    assert build(type(shape)(**{**shape.__dict__, "tail": tail})) is not None


def test_a_pickup_puts_its_trunk_behind_a_saloon_s():
    """The tailgate is at the very back; a boot lid sits forward of the tail."""
    def trunk_x(name):
        template = TEMPLATES[name]
        return template.xyz[template.names.index("trunk")][0]

    # More negative x is further back
    assert trunk_x("pickup") < trunk_x("sedan")


def test_shapes_are_actually_distinct():
    """Guards the bug where every style was a scaled copy of the saloon."""
    signatures = {name: (t.shape.roof_back, t.shape.deck, t.shape.roof_z)
                  for name, t in TEMPLATES.items()}
    assert len(set(signatures.values())) == len(signatures)


def test_facing_the_nose_puts_the_cars_left_on_the_image_right():
    """The mirroring the landmark rule has to special-case is just projection."""
    template = TEMPLATES["sedan"]
    xy, _ = pose.project(template.xyz, yaw=0, pitch=0)

    assert xy[template.names.index("left mirror")][0] > 0
    assert xy[template.names.index("right mirror")][0] < 0


def test_standing_at_the_left_flank_puts_the_nose_on_the_image_left():
    template = TEMPLATES["sedan"]
    xy, _ = pose.project(template.xyz, yaw=90, pitch=0)

    assert xy[template.names.index("front bumper")][0] < 0
    assert xy[template.names.index("rear bumper")][0] > 0


def test_rear_landmarks_are_hidden_from_the_front():
    template = TEMPLATES["sedan"]
    to_camera, _, _ = pose.camera_basis(yaw=0, pitch=0)
    seen = {template.names[i] for i in pose.visible(template, to_camera)}

    assert "front bumper" in seen
    assert "rear bumper" not in seen
    assert "trunk" not in seen


def test_far_side_landmarks_are_hidden_from_a_flank():
    template = TEMPLATES["sedan"]
    to_camera, _, _ = pose.camera_basis(yaw=90, pitch=0)
    seen = {template.names[i] for i in pose.visible(template, to_camera)}

    assert "left mirror" in seen
    assert "right mirror" not in seen


def test_roll_rotates_the_projection():
    template = TEMPLATES["sedan"]
    upright, _ = pose.project(template.xyz, yaw=90, pitch=0)
    tilted, _ = pose.project(template.xyz, yaw=90, pitch=0, roll=20)

    assert not np.allclose(upright, tilted)


def test_too_few_detections_abstains():
    assert pose.fit(["Wheel", "Door"], SIDE_ON_CENTRES[:2]) is None


def test_no_detections_abstains():
    assert pose.fit([], np.empty((0, 2))) is None


def test_a_side_on_layout_puts_the_camera_at_a_flank():
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)

    assert fit is not None
    # Nose to the image left means the camera is on the car's left, near yaw 90
    assert 60 <= fit.yaw <= 120
    assert fit.trusted


def test_a_side_on_layout_names_the_wheels_apart():
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)
    named = [fit.landmark(i) for i in range(len(SIDE_ON_CLASSES))]

    assert "front left wheel" in named
    assert "rear left wheel" in named


def test_a_flank_view_puts_every_part_on_one_side():
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)
    sides = {fit.side_of(i) for i in range(len(SIDE_ON_CLASSES))} - {None}

    assert sides == {"left"}, "one vehicle, one visible flank"


def test_the_fit_reports_a_score_for_every_shape_it_tried():
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)

    assert set(fit.per_shape) == set(TEMPLATES)
    assert fit.per_shape[fit.shape] == pytest.approx(fit.score)


def test_margin_is_the_gap_to_the_runner_up():
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)
    others = sorted(v for k, v in fit.per_shape.items() if k != fit.shape)

    assert fit.margin == pytest.approx(others[0] - fit.score)


def test_restricting_to_one_template_still_fits():
    only = {"sedan": TEMPLATES["sedan"]}
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES, templates=only)

    assert fit.shape == "sedan"
    assert fit.per_shape == {"sedan": pytest.approx(fit.score)}


def test_scattered_parts_are_reported_as_untrusted():
    """Positions that cannot be a car should not come back looking confident."""
    rng = np.random.default_rng(0)
    scattered = rng.random((len(SIDE_ON_CLASSES), 2))

    fit = pose.fit(SIDE_ON_CLASSES, scattered)

    assert fit is None or fit.score > GOOD_FIT


def test_unmatched_detections_are_not_free():
    """The bug that reversed a car: culled evidence must still cost something.

    A layout with a duplicate class the pose cannot place should score worse than
    the same layout without it, not better.
    """
    clean = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)

    padded_classes = SIDE_ON_CLASSES + ["Trunk"]
    padded = np.vstack([SIDE_ON_CENTRES, [[0.5, 0.05]]])
    noisy = pose.fit(padded_classes, padded)

    assert noisy.score > clean.score


def test_landmark_lookups_return_none_when_unmatched():
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)
    missing = len(SIDE_ON_CLASSES) + 5

    assert fit.landmark(missing) is None
    assert fit.side_of(missing) is None
    assert fit.end_of(missing) is None


def test_wireframe_segments_cover_every_edge():
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)
    segments = pose.wireframe_segments(fit, boxes_for(SIDE_ON_CENTRES))

    assert len(segments) == len(fit.template.edges)
    assert all(len(segment) == 2 and len(segment[0]) == 2 for segment in segments)


def test_the_wireframe_lands_near_the_detections():
    """A blown-up scale was the bug; the shell should be the size of the car."""
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES)
    boxes = boxes_for(SIDE_ON_CENTRES)
    points = np.array(pose.wireframe_segments(fit, boxes)).reshape(-1, 2)

    car_span = np.linalg.norm(boxes[:, 2:].max(axis=0) - boxes[:, :2].min(axis=0))
    shell_span = np.linalg.norm(points.max(axis=0) - points.min(axis=0))

    assert shell_span == pytest.approx(car_span, rel=0.05)


def test_a_known_end_rules_out_the_other_axle():
    # The wheel nearer the nose, declared a rear wheel, cannot be the front one
    ends = [None] * len(SIDE_ON_CLASSES)
    ends[4] = "rear"
    fit = pose.fit(SIDE_ON_CLASSES, SIDE_ON_CENTRES, ends=ends)

    assert fit.landmark(4) != "front left wheel"


def test_a_known_side_must_agree_with_the_landmark():
    template = TEMPLATES["sedan"]
    allowed = pose._allowed(template, ["Mirror"], ["right"], [None])[0]
    named = {template.names[j] for j in np.flatnonzero(allowed)}

    assert named == {"right mirror"}


def test_a_landmark_without_an_end_accepts_any_end():
    # A coupe has one door per side, with no front or rear
    template = TEMPLATES["coupe"]
    allowed = pose._allowed(template, ["Door"], ["left"], ["front"])[0]
    named = {template.names[j] for j in np.flatnonzero(allowed)}

    assert named == {"left door"}
