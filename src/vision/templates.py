"""Parametric 3D vehicle templates.

A body style is described by a handful of proportions rather than a table of
coordinates. The landmarks the fitter matches against, and the wireframe drawn
over the image, are both generated from those proportions, so changing a shape
changes everything downstream consistently.

Geometry is in the car's own frame: **x** forward towards the nose, **y** to the
car's left, **z** up, origin on the ground at the centre of the car.
"""

from dataclasses import dataclass

import numpy as np

from src.vision.constants import (
    TAIL_BED,
    TAIL_BOOT,
    TAIL_HATCH,
    WHEEL_SEGMENTS,
)


@dataclass(frozen=True)
class Shape:
    """A body style as proportions.

    The *stations* are fractions of ``length`` measured back from the nose, so
    ``0.0`` is the nose and ``1.0`` the tail. They carry most of what
    distinguishes one body style from another: a pickup's roof ends at 0.53 and
    its deck runs to the tail, while a saloon's roof ends at 0.66 and its boot
    deck occupies only the last quarter.

    Attributes
    ----------
    name : str
        Identifier reported with a fit.
    length, width, height : float
        Overall dimensions in metres.
    wheelbase : float
        Axle separation as a fraction of ``length``.
    hood_end : float
        Station where the bonnet meets the base of the windscreen.
    roof_front, roof_back : float
        Stations where the roofline starts and ends.
    cabin_rear : float
        Station at the back of the rear door, ending the passenger space.
    deck : float
        Station where the rear deck begins: a boot lid, a hatch, or a bed floor.
    belt, roof_z, deck_z : float
        Window sill, roofline and rear deck heights, as fractions of ``height``.
    ride, wheel : float
        Wheel centre height and wheel radius, as fractions of ``height``.
    greenhouse : float
        Roof width as a fraction of ``width``.
    rear_doors : bool
        Whether the body has a second row of doors.
    tail : str
        What closes the back: ``"boot"``, ``"hatch"`` or ``"bed"``.
    """

    name: str
    length: float
    width: float
    height: float
    wheelbase: float
    hood_end: float
    roof_front: float
    cabin_rear: float
    roof_back: float
    deck: float
    belt: float
    roof_z: float
    deck_z: float
    ride: float
    wheel: float
    greenhouse: float
    rear_doors: bool
    tail: str


@dataclass(frozen=True)
class Template:
    """A shape expanded into landmarks, plus a wireframe shell for drawing.

    Attributes
    ----------
    shape : Shape
        The proportions this was generated from.
    names : tuple[str, ...]
        Landmark names, e.g. ``"rear left wheel"``.
    classes : tuple[str, ...]
        The detector class each landmark would be detected as.
    sides, ends : tuple[str | None, ...]
        Which side and end of the vehicle each landmark sits on.
    xyz : np.ndarray
        Landmark positions, shape ``(n, 3)``.
    normals : np.ndarray
        Outward unit normal per landmark, shape ``(n, 3)``. A landmark is
        visible when its normal points towards the camera, which reduces
        visibility culling to one dot product.
    vertices : np.ndarray
        Wireframe vertices, shape ``(m, 3)``. Drawing only; never fitted.
    edges : tuple[tuple[int, int], ...]
        Vertex index pairs to join.
    """

    shape: Shape
    names: tuple[str, ...]
    classes: tuple[str, ...]
    sides: tuple[str | None, ...]
    ends: tuple[str | None, ...]
    xyz: np.ndarray
    normals: np.ndarray
    vertices: np.ndarray
    edges: tuple[tuple[int, int], ...]

    def __len__(self) -> int:
        return len(self.names)

    @property
    def name(self) -> str:
        """Name of the body style."""
        return self.shape.name


def _unit(vector) -> np.ndarray:
    """Normalise to unit length, tolerating a zero vector."""
    array = np.asarray(vector, dtype=float)
    return array / (np.linalg.norm(array) or 1.0)


# How the back of the car faces, and where within the deck its landmark sits. A
# boot lid points mostly up from the middle of the deck, a hatch is steep and
# near the tail, a tailgate is vertical and right at the tail
TAIL_GEOMETRY = {
    TAIL_BOOT: {"normal": (-0.40, 0.0, 0.92), "along": 0.50, "lift": 0.00},
    TAIL_HATCH: {"normal": (-0.80, 0.0, 0.60), "along": 0.80, "lift": 0.30},
    TAIL_BED: {"normal": (-0.98, 0.0, 0.15), "along": 1.00, "lift": 0.00},
}


def build(shape: Shape) -> Template:
    """Expand a shape into landmarks and a wireframe.

    Parameters
    ----------
    shape : Shape
        The body style to generate.

    Returns
    -------
    Template
        Landmarks with outward normals, and vertices and edges for drawing.

    Raises
    ------
    KeyError
        When ``shape.tail`` is not one of the known tail treatments.
    """
    length, width, height = shape.length, shape.width, shape.height

    def station(fraction: float) -> float:
        """Car-frame x for a fraction of the length back from the nose."""
        return length * (0.5 - fraction)

    nose = station(0.0)
    hood_x = station(shape.hood_end)
    screen_x = station(shape.roof_front)
    cabin_x = station(shape.cabin_rear)
    roof_x = station(shape.roof_back)
    deck_x = station(shape.deck)
    tail_x = station(1.0)

    belt_z = shape.belt * height
    roof_z = shape.roof_z * height
    deck_z = shape.deck_z * height
    ride = shape.ride * height
    radius = shape.wheel * height
    floor_z = ride * 0.55

    axle = shape.wheelbase * length / 2
    flank, track, lamp = width / 2, width * 0.44, width * 0.34

    rows: list[tuple] = []

    def add(name, cls, side, end, position, normal):
        rows.append((name, cls, side, end, position, _unit(normal)))

    add("front bumper", "Bumper", None, "front", (nose, 0, belt_z * 0.42), (1, 0, 0))
    add("front left headlight", "Headlight", "left", "front",
        (nose - 0.02 * length, lamp, belt_z * 0.72), (0.85, 0.50, 0.15))
    add("front right headlight", "Headlight", "right", "front",
        (nose - 0.02 * length, -lamp, belt_z * 0.72), (0.85, -0.50, 0.15))
    add("hood", "Hood", None, "front",
        ((nose + hood_x) / 2, 0, belt_z * 0.95), (0.35, 0, 0.94))
    add("windscreen", "Windscreen", None, "front",
        ((hood_x + screen_x) / 2, 0, (belt_z + roof_z) / 2), (0.62, 0, 0.78))
    add("left mirror", "Mirror", "left", None,
        (hood_x - 0.02 * length, flank * 1.06, belt_z), (0.15, 0.99, 0))
    add("right mirror", "Mirror", "right", None,
        (hood_x - 0.02 * length, -flank * 1.06, belt_z), (0.15, -0.99, 0))
    add("front left wheel", "Wheel", "left", "front", (axle, track, ride), (0, 1, 0))
    add("front right wheel", "Wheel", "right", "front", (axle, -track, ride), (0, -1, 0))
    add("rear left wheel", "Wheel", "left", "rear", (-axle, track, ride), (0, 1, 0))
    add("rear right wheel", "Wheel", "right", "rear", (-axle, -track, ride), (0, -1, 0))

    cabin = hood_x - cabin_x
    if shape.rear_doors:
        doors = [("front", hood_x - 0.28 * cabin), ("rear", hood_x - 0.74 * cabin)]
    else:
        doors = [(None, hood_x - 0.50 * cabin)]
    for end, door_x in doors:
        prefix = f"{end} " if end else ""
        add(f"{prefix}left door", "Door", "left", end,
            (door_x, flank, belt_z * 0.92), (0, 1, 0))
        add(f"{prefix}right door", "Door", "right", end,
            (door_x, -flank, belt_z * 0.92), (0, -1, 0))

    add("rear glass", "Rear glass", None, "rear",
        ((roof_x + deck_x) / 2, 0, (roof_z + deck_z) / 2), (-0.62, 0, 0.78))

    tail_geometry = TAIL_GEOMETRY[shape.tail]
    add("trunk", "Trunk", None, "rear",
        (deck_x + tail_geometry["along"] * (tail_x - deck_x),
         0,
         deck_z + tail_geometry["lift"] * (roof_z - deck_z)),
        tail_geometry["normal"])
    add("rear left light", "Rear light", "left", "rear",
        (tail_x + 0.02 * length, lamp, deck_z * 0.80), (-0.85, 0.50, 0.15))
    add("rear right light", "Rear light", "right", "rear",
        (tail_x + 0.02 * length, -lamp, deck_z * 0.80), (-0.85, -0.50, 0.15))
    add("rear bumper", "Bumper", None, "rear", (tail_x, 0, belt_z * 0.42), (-1, 0, 0))

    vertices, edges = _shell(shape, nose, hood_x, screen_x, roof_x, deck_x, tail_x,
                             belt_z, roof_z, deck_z, floor_z, ride, radius, axle,
                             flank, track)

    return Template(
        shape=shape,
        names=tuple(row[0] for row in rows),
        classes=tuple(row[1] for row in rows),
        sides=tuple(row[2] for row in rows),
        ends=tuple(row[3] for row in rows),
        xyz=np.array([row[4] for row in rows], dtype=float),
        normals=np.array([row[5] for row in rows], dtype=float),
        vertices=vertices,
        edges=edges,
    )


def _shell(shape, nose, hood_x, screen_x, roof_x, deck_x, tail_x, belt_z, roof_z,
           deck_z, floor_z, ride, radius, axle, flank, track):
    """Wireframe body: the side profile swept across the width, plus four wheels.

    Purely for drawing. The eight profile points are the same stations the
    landmarks are generated from, so the shell and the landmarks always agree.

    Returns
    -------
    tuple[np.ndarray, tuple[tuple[int, int], ...]]
        Vertices and the index pairs to join.
    """
    green = flank * shape.greenhouse
    silhouette = [
        (nose, floor_z, flank),
        (nose, belt_z * 0.78, flank),
        (hood_x, belt_z, flank),
        (screen_x, roof_z, green),
        (roof_x, roof_z, green),
        (deck_x, deck_z, flank),
        (tail_x, deck_z, flank),
        (tail_x, floor_z, flank),
    ]

    vertices: list[tuple[float, float, float]] = []
    edges: list[tuple[int, int]] = []

    count = len(silhouette)
    vertices += [(x, half, z) for x, z, half in silhouette]
    vertices += [(x, -half, z) for x, z, half in silhouette]
    for i in range(count):
        edges.append((i, (i + 1) % count))  # near rail
        edges.append((count + i, count + (i + 1) % count))  # far rail
        edges.append((i, count + i))  # rung across

    edges.append((2, 5))
    edges.append((count + 2, count + 5))

    angles = np.linspace(0, 2 * np.pi, WHEEL_SEGMENTS, endpoint=False)
    for wheel_x in (axle, -axle):
        for wheel_y in (track, -track):
            start = len(vertices)
            vertices += [(wheel_x + radius * np.cos(angle), wheel_y,
                          ride + radius * np.sin(angle)) for angle in angles]
            edges += [(start + k, start + (k + 1) % WHEEL_SEGMENTS)
                      for k in range(WHEEL_SEGMENTS)]

    return np.array(vertices, dtype=float), tuple(edges)


SHAPES: tuple[Shape, ...] = (
    #     name          len   wid   hgt  wheel  hood roofF  cabR roofB  deck  belt roofZ deckZ  ride   whl green  rear   tail
    Shape("sedan",     4.60, 1.80, 1.45, 0.60, 0.24, 0.31, 0.64, 0.66, 0.73, 0.60, 0.97, 0.60, 0.22, 0.20, 0.80, True, TAIL_BOOT),
    Shape("hatchback", 4.05, 1.75, 1.52, 0.63, 0.22, 0.29, 0.68, 0.80, 0.92, 0.58, 0.97, 0.52, 0.23, 0.21, 0.82, True, TAIL_HATCH),
    Shape("coupe",     4.52, 1.84, 1.32, 0.61, 0.30, 0.39, 0.60, 0.68, 0.78, 0.64, 0.90, 0.58, 0.24, 0.22, 0.78, False, TAIL_BOOT),
    Shape("suv",       4.70, 1.88, 1.75, 0.60, 0.22, 0.29, 0.72, 0.88, 0.95, 0.56, 0.98, 0.55, 0.25, 0.23, 0.85, True, TAIL_HATCH),
    Shape("van",       4.95, 1.90, 2.00, 0.62, 0.11, 0.15, 0.82, 0.94, 0.98, 0.52, 0.99, 0.50, 0.21, 0.19, 0.88, True, TAIL_HATCH),
    Shape("pickup",    5.40, 1.95, 1.88, 0.64, 0.20, 0.27, 0.50, 0.53, 0.58, 0.56, 0.94, 0.52, 0.24, 0.22, 0.80, True, TAIL_BED),
)

TEMPLATES: dict[str, Template] = {shape.name: build(shape) for shape in SHAPES}
