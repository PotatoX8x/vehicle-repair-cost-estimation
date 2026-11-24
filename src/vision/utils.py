import logging
from collections import Counter
from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from src.vision.constants import POLYGON_TOLERANCE, RGB

logger = logging.getLogger(__name__)


def tally(names: Iterable[str]) -> dict[str, int]:
    """Count how many times each name occurs.

    Parameters
    ----------
    names : Iterable[str]
        Class name per detected instance, with repeats.

    Returns
    -------
    dict[str, int]
        Instance count keyed by class name.
    """
    return dict(Counter(names))


def simplify_polygon(
    points: np.ndarray, tolerance: float = POLYGON_TOLERANCE
) -> list[tuple[float, float]]:
    """Reduce a contour to fewer vertices while preserving its shape.

    Mask contours carry far more points than an outline needs once it is drawn
    on screen, and they are sent over the wire per instance.

    Parameters
    ----------
    points : np.ndarray
        Contour of shape ``(N, 2)`` in image pixel coordinates.
    tolerance : float, optional
        Douglas-Peucker epsilon as a fraction of the contour perimeter.

    Returns
    -------
    list[tuple[float, float]]
        Simplified vertices, rounded to one decimal. Contours that cannot be
        simplified without collapsing are returned as they came in.
    """
    contour = np.asarray(points, dtype=np.float32)
    if len(contour) < 3:
        return [(round(float(x), 1), round(float(y), 1)) for x, y in contour]

    epsilon = tolerance * cv2.arcLength(contour, True)
    simplified = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(simplified) < 3:
        simplified = contour

    return [(round(float(x), 1), round(float(y), 1)) for x, y in simplified]


def resize_masks(masks: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize a stack of boolean masks to the given resolution.

    Nearest-neighbour keeps the masks binary instead of introducing
    intermediate values along the edges.

    Parameters
    ----------
    masks : np.ndarray
        Boolean masks of shape ``(N, H, W)``.
    height : int
        Target height in pixels.
    width : int
        Target width in pixels.

    Returns
    -------
    np.ndarray
        Boolean masks of shape ``(N, height, width)``.
    """
    if masks.size == 0:
        return masks

    resized = [
        cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        for mask in masks
    ]
    return np.stack(resized).astype(bool)


def blend_mask(canvas: np.ndarray, mask: np.ndarray, color: RGB, alpha: float) -> None:
    """Blend one mask into ``canvas`` in place.

    Only the mask's bounding box is blended rather than the whole frame, so
    cost scales with the size of the object instead of the size of the image.

    Parameters
    ----------
    canvas : np.ndarray
        BGR image to draw on; modified in place.
    mask : np.ndarray
        Boolean mask of shape ``(H, W)`` matching ``canvas``.
    color : RGB
        Overlay colour as ``(red, green, blue)``.
    alpha : float
        Overlay opacity, where 0 leaves the image untouched and 1 paints the
        mask solid.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return

    top, bottom = rows[0], rows[-1] + 1
    left, right = cols[0], cols[-1] + 1

    region = canvas[top:bottom, left:right]
    overlay = np.full_like(region, color[::-1])  # RGB -> BGR for OpenCV
    blended = cv2.addWeighted(region, 1 - alpha, overlay, alpha, 0)

    inside = mask[top:bottom, left:right]
    region[inside] = blended[inside]


def render_masks(
    image: np.ndarray, masks: np.ndarray, colors: Sequence[RGB], alpha: float
) -> np.ndarray:
    """Draw every mask onto a copy of ``image`` in its own colour.

    Parameters
    ----------
    image : np.ndarray
        BGR image to draw on; left unmodified.
    masks : np.ndarray
        Boolean masks of shape ``(N, H, W)``.
    colors : Sequence[RGB]
        Overlay colour per mask, in the same order as ``masks``.
    alpha : float
        Overlay opacity passed through to :func:`blend_mask`.

    Returns
    -------
    np.ndarray
        New image with all overlays applied.
    """
    canvas = image.copy()
    for mask, color in zip(masks, colors):
        blend_mask(canvas, mask, color, alpha)
    return canvas
