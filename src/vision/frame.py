"""The part of a photo the part and damage models look at."""

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from src.settings import DEFAULT_TUNING


def polygon_mask(polygon, origin: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Rasterize a polygon into a boolean mask covering one window of an image.

    Parameters
    ----------
    polygon : sequence of (x, y)
        Outline in image pixels.
    origin : tuple[int, int]
        Top-left corner of the window in the same pixels.
    size : tuple[int, int]
        Window ``(width, height)``.
    """
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    points = np.round(np.asarray(polygon, dtype=float) - origin).astype(np.int32)
    if len(points) >= 3:
        cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


@dataclass
class Frame:
    """A window of the analysis image, and how to get back to the stored photo.

    Attributes
    ----------
    image : np.ndarray
        BGR pixels of the window.
    origin : tuple[int, int]
        Top-left corner of the window in the analysis image.
    scale : float
        Analysis image size divided by the stored photo's size.
    mask : np.ndarray or None
        Subject vehicle's mask in window pixels; ``None`` keeps everything.
    min_inside : float
        Share of a detection's area that must lie on the mask to be kept.
    """

    image: np.ndarray
    origin: tuple[int, int] = (0, 0)
    scale: float = 1.0
    mask: np.ndarray | None = None
    min_inside: float = DEFAULT_TUNING.framing.min_inside

    @classmethod
    def whole(cls, image: np.ndarray, scale: float = 1.0) -> "Frame":
        """The entire photo, with nothing filtered out."""
        return cls(image, (0, 0), scale, None)

    def to_stored(self, points: Iterable) -> list[list[float]]:
        """Window pixels to stored-photo pixels, rounded to a tenth."""
        ox, oy = self.origin
        return [
            [round((x + ox) / self.scale, 1), round((y + oy) / self.scale, 1)] for x, y in points
        ]

    def box_to_stored(self, box) -> list[float]:
        (x1, y1), (x2, y2) = self.to_stored([box[:2], box[2:]])
        return [x1, y1, x2, y2]

    def keeps(self, polygon) -> bool:
        """Whether a detection (in window pixels) lies mostly on the subject."""
        if self.mask is None or len(polygon) < 3:
            return True
        height, width = self.mask.shape
        own = polygon_mask(polygon, (0, 0), (width, height))
        area = int(own.sum())
        if area == 0:
            return True
        return (own & self.mask).sum() / area >= self.min_inside

    def at_edge(self, box, margin: float = 2.0) -> bool:
        """Whether a box (in window pixels) touches the window's border.

        The window holds the whole subject with room around it, so a part
        touching its border runs out of the photo and is only partly seen.
        """
        height, width = self.image.shape[:2]
        x1, y1, x2, y2 = box
        return x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin
