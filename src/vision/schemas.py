from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleClass:
    """How one model class is reported.

    Attributes
    ----------
    name : str
        Label shown to the user.
    kind : str or None
        The kind of part ("Headlight"), shared by every class of that kind;
        ``None`` means the same as ``name``.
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
        What the class says (see :class:`VehicleClass`). A model whose classes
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
