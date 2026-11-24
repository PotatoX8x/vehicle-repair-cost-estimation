import numpy as np

from src.vision.utils import (
    blend_mask,
    render_masks,
    resize_masks,
    simplify_polygon,
    tally,
)


def test_tally_counts_repeats():
    assert tally(["Car", "Bus", "Car"]) == {"Car": 2, "Bus": 1}


def test_tally_of_nothing_is_empty():
    assert tally([]) == {}


def test_simplify_polygon_drops_redundant_vertices():
    # A square walked with many collinear points along each edge
    edge = np.linspace(0, 100, 30)
    points = np.array(
        [[x, 0] for x in edge] + [[100, y] for y in edge]
        + [[x, 100] for x in reversed(edge)] + [[0, y] for y in reversed(edge)],
        dtype=np.float32,
    )

    simplified = simplify_polygon(points)

    assert 4 <= len(simplified) < len(points)
    xs = [x for x, _ in simplified]
    ys = [y for _, y in simplified]
    assert min(xs) == 0 and max(xs) == 100
    assert min(ys) == 0 and max(ys) == 100


def test_simplify_polygon_keeps_degenerate_contours():
    points = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    assert simplify_polygon(points) == [(1.0, 2.0), (3.0, 4.0)]


def test_simplify_polygon_rounds_to_one_decimal():
    points = np.array([[0.123, 0.987], [10.0, 0.0], [10.0, 10.0]], dtype=np.float32)

    assert all(round(value, 1) == value for point in simplify_polygon(points) for value in point)


def test_resize_masks_changes_shape_and_stays_boolean():
    masks = np.zeros((2, 4, 4), dtype=bool)
    masks[0, :2, :2] = True

    resized = resize_masks(masks, 8, 8)

    assert resized.shape == (2, 8, 8)
    assert resized.dtype == bool
    assert resized[0].any() and not resized[1].any()


def test_resize_masks_passes_through_empty_input():
    empty = np.zeros((0, 4, 4), dtype=bool)

    assert resize_masks(empty, 8, 8).shape == (0, 4, 4)


def test_blend_mask_only_touches_masked_pixels():
    canvas = np.zeros((6, 6, 3), dtype=np.uint8)
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:3, 1:3] = True

    blend_mask(canvas, mask, (255, 0, 0), 1.0)

    # Colour is RGB but the canvas is BGR, so red lands in the last channel
    assert (canvas[1:3, 1:3] == (0, 0, 255)).all()
    assert (canvas[0] == 0).all()
    assert (canvas[4:] == 0).all()


def test_blend_mask_respects_alpha():
    canvas = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.ones((4, 4), dtype=bool)

    blend_mask(canvas, mask, (255, 255, 255), 0.5)

    assert canvas.max() < 255
    assert canvas.min() > 0


def test_blend_mask_ignores_an_empty_mask():
    canvas = np.zeros((4, 4, 3), dtype=np.uint8)

    blend_mask(canvas, np.zeros((4, 4), dtype=bool), (255, 255, 255), 1.0)

    assert (canvas == 0).all()


def test_render_masks_leaves_the_source_image_untouched():
    image = np.zeros((5, 5, 3), dtype=np.uint8)
    mask = np.ones((1, 5, 5), dtype=bool)

    rendered = render_masks(image, mask, [(255, 255, 255)], 1.0)

    assert (image == 0).all()
    assert (rendered == 255).all()


def test_render_masks_applies_one_colour_per_mask():
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    masks = np.zeros((2, 4, 8), dtype=bool)
    masks[0, :, :4] = True
    masks[1, :, 4:] = True

    rendered = render_masks(image, masks, [(255, 0, 0), (0, 0, 255)], 1.0)

    assert (rendered[:, :4] == (0, 0, 255)).all()  # red, in BGR
    assert (rendered[:, 4:] == (255, 0, 0)).all()  # blue, in BGR
