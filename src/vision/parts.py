"""Part segmentation plus pose fitting for one photo, as plain data.

The worker's view of the vision code from the vehicle-segmentation project:
segment the parts, fit the 3D template so each part gets a name like
"front left headlight", and return everything JSON-ready.
"""

from typing import Any, Protocol

import numpy as np

from src.vision import pose
from src.vision.schemas import SegmentationResult


class Segmenter(Protocol):
    def predict(self, image: np.ndarray) -> SegmentationResult: ...


def scale_points(points, factor: float) -> list[list[float]]:
    return [[round(x * factor, 1), round(y * factor, 1)] for x, y in points]


class PartAnalyzer:
    """Segments vehicle parts in a photo and names them with the fitted pose.

    Parameters
    ----------
    segmenter : Segmenter
        Loaded part segmentation model.
    """

    def __init__(self, segmenter: Segmenter) -> None:
        self._segmenter = segmenter

    def analyze(self, image: np.ndarray, scale: float = 1.0) -> dict[str, Any]:
        """Analyse one photo.

        Parameters
        ----------
        image : np.ndarray
            BGR image as fed to the model.
        scale : float, optional
            How much ``image`` was shrunk from the stored photo. Coordinates in
            the output are divided by it, so they refer to the stored photo.

        Returns
        -------
        dict
            ``detections`` (label, confidence, polygon, box, landmark, side,
            end) and ``pose`` (fitted, shape, yaw, pitch, roll, score, trusted,
            edges), with coordinates in the stored photo's pixels.
        """
        result = self._segmenter.predict(image)
        back = 1.0 / scale
        detections = [
            {
                "label": detection.label,
                # The template class ("Headlight"), shared by every label of a kind
                "kind": detection.pose or detection.label,
                "confidence": detection.confidence,
                "polygon": scale_points(detection.polygon, back),
                "box": [round(edge * back, 1) for edge in detection.box],
                "landmark": None,
                # What the class name says; the fit fills in the rest
                "side": detection.side,
                "end": detection.end,
            }
            for detection in result.detections
        ]

        pose_out: dict[str, Any] = {"fitted": False}
        if detections:
            height, width = image.shape[:2]
            boxes = np.array([d.box for d in result.detections], dtype=float)
            centres = np.column_stack([
                (boxes[:, 0] + boxes[:, 2]) / 2 / max(width, 1),
                (boxes[:, 1] + boxes[:, 3]) / 2 / max(height, 1),
            ])
            fit = pose.fit(
                [d.pose or d.label for d in result.detections],
                centres,
                sides=[d.side for d in result.detections],
                ends=[d.end for d in result.detections],
            )
            if fit is not None:
                for index, detection in enumerate(detections):
                    if fit.landmark(index) is None:
                        continue
                    detection["landmark"] = fit.landmark(index)
                    detection["side"] = fit.side_of(index) or detection["side"]
                    detection["end"] = fit.end_of(index) or detection["end"]
                pose_out = {
                    "fitted": True,
                    "shape": fit.shape,
                    "yaw": round(fit.yaw, 1),
                    "pitch": round(fit.pitch, 1),
                    "roll": round(fit.roll, 1),
                    "score": round(fit.score, 4),
                    "trusted": fit.trusted,
                    "edges": [
                        scale_points(segment, back)
                        for segment in pose.wireframe_segments(fit, boxes)
                    ],
                }

        return {"detections": detections, "pose": pose_out}
