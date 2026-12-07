import numpy as np

from src.vision.segmenter import simplify_polygon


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
