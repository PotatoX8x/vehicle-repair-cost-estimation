"""Part segmentation for one photo, with each part named, as plain data.

A part label may carry an end (``front_door``) or a side and an end.
What a label leaves open (the side, which wheel) follows
from the car's orientation: :mod:`src.vision.orientation`.
"""

from typing import Any, Protocol

import numpy as np

from src.domain.parts import part_kind
from src.settings import DEFAULT_TUNING, OrientationTuning
from src.vision.frame import Frame
from src.vision.orientation import (
    Orientation,
    Part,
    Silhouette,
    car_centre,
    image_axes,
    object_image,
    part_name,
    place_parts,
    visible,
)
from src.vision.schemas import Segmenter


class Orienter(Protocol):
    def estimate(self, image: np.ndarray) -> Orientation: ...


class PartAnalyzer:
    """Segments vehicle parts in a photo and names them.

    Parameters
    ----------
    segmenter : Segmenter
        Loaded part segmentation model.
    orienter : Orienter or None
        Orientation model. Without one, parts are named from their labels only.
    min_confidence : float
        Orientations the model is less sure of are not used; 0 uses every one.
    tuning : OrientationTuning
        Thresholds of the rules that name parts from the orientation.
    """

    def __init__(
        self,
        segmenter: Segmenter,
        orienter: Orienter | None = None,
        min_confidence: float = 0.0,
        tuning: OrientationTuning = DEFAULT_TUNING.orientation,
    ) -> None:
        self._segmenter = segmenter
        self._orienter = orienter
        self._min_confidence = min_confidence
        self._tuning = tuning

    def analyze(self, frame: Frame) -> dict[str, Any]:
        """Analyse one photo.

        Parameters
        ----------
        frame : Frame
            The subject vehicle's crop, or the whole photo. Parts lying mostly
            off the subject are dropped; output coordinates refer to the stored
            photo.

        Returns
        -------
        dict
            ``detections`` (label, kind, confidence, polygon, box, name, side,
            end, conflict, and ``cut`` when the part runs out of the photo) and
            ``orientation`` (azimuth, elevation, confidence,
            the visible sides and ends, and an ``arrow`` from the car's centre
            towards its nose for drawing), ``None`` when not known.
        """
        found = [
            d for d in self._segmenter.predict(frame.image) if frame.keeps(d.polygon)
        ]
        orientation = self._orientation(frame) if found else None
        centre = car_centre(frame)
        silhouette = Silhouette.of(frame)

        placed = [(d.side, d.end, False) for d in found]
        if orientation is not None:
            parts = [
                Part(
                    centre=((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2),
                    kind=d.kind or d.label,
                    side=d.side,
                    end=d.end or part_kind(d.kind or d.label).end,
                    size=(d.box[2] - d.box[0], d.box[3] - d.box[1]),
                )
                for d in found
            ]
            placed = place_parts(parts, silhouette, orientation, self._tuning)

        detections = []
        for detection, (side, end, conflict) in zip(found, placed):
            kind = detection.kind or detection.label
            placed_by = part_kind(kind).placed_by
            detections.append(
                {
                    "label": detection.label,
                    "kind": kind,
                    "confidence": detection.confidence,
                    "polygon": frame.to_stored(detection.polygon),
                    "box": frame.box_to_stored(detection.box),
                    "name": part_name(kind, side, end) or detection.label.lower(),
                    "side": side if "side" in placed_by else None,
                    "end": end if "end" in placed_by else detection.end or part_kind(kind).end,
                    # Only parts named by side or end can contradict the view
                    "conflict": conflict and bool(placed_by),
                    "cut": frame.at_edge(detection.box),
                }
            )

        return {"detections": detections, "orientation": self._describe(orientation, frame, centre)}

    def _orientation(self, frame: Frame) -> Orientation | None:
        if self._orienter is None:
            return None
        orientation = self._orienter.estimate(object_image(frame))
        return orientation if orientation.confidence >= self._min_confidence else None

    def _describe(
        self, orientation: Orientation | None, frame: Frame, centre
    ) -> dict[str, Any] | None:
        if orientation is None:
            return None
        sides, ends = visible(orientation.azimuth, self._tuning)
        nose, _ = image_axes(orientation.azimuth, orientation.elevation)
        height, width = frame.image.shape[:2]
        if frame.mask is not None and frame.mask.any():
            ys, xs = np.nonzero(frame.mask)
            height, width = ys.max() - ys.min(), xs.max() - xs.min()
        tip = np.asarray(centre) + nose * 0.45 * max(width, height)
        return {
            "azimuth": orientation.azimuth,
            "elevation": orientation.elevation,
            "confidence": round(orientation.confidence, 3),
            "sides": sorted(sides),
            "ends": sorted(ends),
            "arrow": frame.to_stored([centre, tip]),
        }
