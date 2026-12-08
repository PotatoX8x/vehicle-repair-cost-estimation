from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class ModelClass:
    """How one model class is reported.

    Attributes
    ----------
    name : str
        The detections' label: the name shown for a part class, the type
        code for a damage class.
    kind : str or None
        Code of the part's kind (``headlight``), shared by every class of that
        kind; ``None`` for a class that is not a part.
    side, end : str or None
        Where on the vehicle the class name already places the part
        (``front_left_light`` is left and front).
    """

    name: str
    kind: str | None = None
    side: str | None = None
    end: str | None = None


@dataclass(frozen=True)
class Detection:
    """One segmented instance, in the pixels of the image it was found in.

    Attributes
    ----------
    label : str
        Class name of the instance.
    confidence : float
        Model confidence, between 0 and 1.
    polygon : list[tuple[float, float]]
        Outline, simplified for transport.
    box : tuple[float, float, float, float]
        Bounding box as ``(x1, y1, x2, y2)``.
    kind, side, end : str or None
        What the class says (see :class:`ModelClass`). A model whose classes
        are generic ("Mirror") leaves the position open; working out *which*
        part it is takes the car's orientation: :mod:`src.vision.orientation`.
    """

    label: str
    confidence: float
    polygon: list[tuple[float, float]]
    box: tuple[float, float, float, float]
    kind: str | None = None
    side: str | None = None
    end: str | None = None


class Segmenter(Protocol):
    """An instance segmentation model, as the analyzers use it."""

    def predict(self, image: "np.ndarray") -> list[Detection]: ...
