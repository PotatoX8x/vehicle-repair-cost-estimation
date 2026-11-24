from dataclasses import dataclass

import numpy as np

from src.vision.constants import DEFAULT_COLOR, RGB


@dataclass(frozen=True)
class VehicleClass:
    """Display name and overlay colour of one model class.

    Attributes
    ----------
    name : str
        Label shown to the user and used as the key in the prediction counts.
    color : RGB
        Overlay colour as ``(red, green, blue)``, 0-255 per channel.
    pose : str or None
        The 3D template class this part is matched against ("Headlight").
        ``None`` means the same as ``name``.
    side, end : str or None
        Where on the vehicle the model already places this class, when its
        name says so (``front_left_light`` is left and front). The pose fit
        then only matches it to landmarks there.
    """

    name: str
    color: RGB = DEFAULT_COLOR
    pose: str | None = None
    side: str | None = None
    end: str | None = None


@dataclass(frozen=True)
class Detection:
    """One segmented instance.

    Attributes
    ----------
    label : str
        Class name of the instance.
    confidence : float
        Model confidence, between 0 and 1.
    color : RGB
        Overlay colour the instance was drawn in.
    polygon : list[tuple[float, float]]
        Outline in original-image pixel coordinates, simplified for transport.
    box : tuple[float, float, float, float]
        Bounding box as ``(x1, y1, x2, y2)`` in the same coordinates.
    pose : str or None
        Template class for the pose fit; ``None`` means ``label``.
    side, end : str or None
        Position the class itself implies, when it does.

    Notes
    -----
    ``side`` and ``end`` are only what the class name gives away. A model whose
    classes are generic ("Mirror") leaves them empty, and working out *which*
    part it is takes the 3D template fit in :mod:`src.vision.pose`.
    """

    label: str
    confidence: float
    color: RGB
    polygon: list[tuple[float, float]]
    box: tuple[float, float, float, float]
    pose: str | None = None
    side: str | None = None
    end: str | None = None


@dataclass(frozen=True)
class SegmentationResult:
    """Outcome of segmenting a single image.

    Attributes
    ----------
    image : np.ndarray
        BGR image with the class-coloured mask overlays drawn on it.
    counts : dict[str, int]
        Number of instances detected per class name. Empty when nothing was
        detected.
    colors : dict[str, RGB]
        Overlay colour used for each detected class, so a caller can build a
        legend that matches the rendered image.
    detections : list[Detection]
        Per-instance outline, label, and confidence, ordered as the model
        returned them. That order is what the pose fit indexes into.
    """

    image: np.ndarray
    counts: dict[str, int]
    colors: dict[str, RGB]
    detections: list[Detection]

    @property
    def total(self) -> int:
        """Total number of detected instances across all classes."""
        return sum(self.counts.values())
