"""The vehicle a photo is about, and the frame the other models look at.

Auction and street photos often hold more than one vehicle: the lot next door,
a van behind, a reflection. The part and damage models would happily describe
all of them. A general detector (COCO-trained YOLO) finds every vehicle, the
most prominent one (large and central) is taken as the subject, and the other
models run on a crop around it. Detections lying mostly outside its mask are
dropped, which also handles a neighbour overlapping the crop.
"""

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from src.vision.frame import Frame, polygon_mask
from src.vision.parts import Segmenter

# Margin added around the vehicle's box, as a share of its width and height, so
# parts at the edge (mirrors, bumper corners) are not cut off
MARGIN = 0.08

# A vehicle smaller than this share of the photo is not the subject: the photo
# is a close-up of a panel and the detector found something in the background
MIN_AREA = 0.04

# Crop only when the crop would cover less than this share of the photo. Above
# it the crop gains little resolution, while the part model proved sensitive to
# the changed framing and lost borderline parts; the mask alone then filters
MAX_CROP = 0.6


def prominence(box, width: int, height: int) -> float:
    """How much a vehicle looks like the subject: its share of the photo,
    discounted by its distance from the centre (0 at the centre, 1 in a corner)."""
    x1, y1, x2, y2 = box
    area = max(x2 - x1, 0) * max(y2 - y1, 0) / max(width * height, 1)
    dx = (x1 + x2) / 2 - width / 2
    dy = (y1 + y2) / 2 - height / 2
    distance = math.hypot(dx, dy) / math.hypot(width / 2, height / 2)
    return area * (1.0 - min(distance, 1.0))


def crop_box(box, width: int, height: int, margin: float = MARGIN) -> tuple[int, int, int, int]:
    """The vehicle's box grown by ``margin`` on every side, clipped to the photo."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return (
        max(0, math.floor(x1 - dx)),
        max(0, math.floor(y1 - dy)),
        min(width, math.ceil(x2 + dx)),
        min(height, math.ceil(y2 + dy)),
    )


class VehicleFinder:
    """Picks the subject vehicle of a photo and frames it.

    Parameters
    ----------
    segmenter : Segmenter
        A general instance segmentation model that knows vehicles.
    labels : Iterable[str]
        Labels (as the segmenter reports them) that count as vehicles.
    """

    def __init__(self, segmenter: Segmenter, labels: Iterable[str]) -> None:
        self._segmenter = segmenter
        self._labels = frozenset(labels)

    def frame(self, image: np.ndarray, scale: float = 1.0) -> tuple[Frame, dict[str, Any] | None]:
        """Frame the subject vehicle of one photo.

        Parameters
        ----------
        image : np.ndarray
            BGR analysis image.
        scale : float, optional
            Analysis size divided by stored size.

        Returns
        -------
        tuple[Frame, dict or None]
            The frame to analyse, and the subject (``label``, ``confidence``,
            ``box``, ``polygon`` in stored-photo pixels, the ``crop`` analysed,
            which is the whole photo when the subject fills most of it, and how
            many ``others`` were ignored). Without a subject the frame is the whole
            photo and the dict is ``None``.
        """
        height, width = image.shape[:2]
        vehicles = [
            d
            for d in self._segmenter.predict(image).detections
            if d.label in self._labels and len(d.polygon) >= 3
        ]
        if not vehicles:
            return Frame.whole(image, scale), None

        subject = max(vehicles, key=lambda d: prominence(d.box, width, height))
        x1, y1, x2, y2 = subject.box
        if (x2 - x1) * (y2 - y1) < MIN_AREA * width * height:
            return Frame.whole(image, scale), None

        cx1, cy1, cx2, cy2 = crop_box(subject.box, width, height)
        if (cx2 - cx1) * (cy2 - cy1) >= MAX_CROP * width * height:
            cx1, cy1, cx2, cy2 = 0, 0, width, height
        frame = Frame(
            image=image[cy1:cy2, cx1:cx2],
            origin=(cx1, cy1),
            scale=scale,
            mask=polygon_mask(subject.polygon, (cx1, cy1), (cx2 - cx1, cy2 - cy1)),
        )
        whole = Frame.whole(image, scale)
        return frame, {
            "label": subject.label,
            "confidence": subject.confidence,
            "box": whole.box_to_stored(subject.box),
            "polygon": whole.to_stored(subject.polygon),
            "crop": whole.box_to_stored((cx1, cy1, cx2, cy2)),
            "others": len(vehicles) - 1,
        }
