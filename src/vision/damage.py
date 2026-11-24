"""Damage segmentation, with each damage placed on the part it lies on.

The damage model says *what* is wrong ("Dent") and where in the photo; the
part segmentation of the same photo says which panel is there. A damage is
attached to the part whose mask it overlaps most, measured in pixels inside the
damage's bounding box, so the cost is proportional to the damage, not the photo.
"""

import math
from collections.abc import Iterable, Mapping
from typing import Any

import cv2
import numpy as np

from src.vision.parts import Segmenter, scale_points

# Share of a damage's own area that must lie on a part for it to be attached.
# Below this the damage sits mostly on something the part model did not find
# (a sill, a pillar, the background) and is reported without a part
MIN_ON_PART = 0.15


def _mask(polygon, origin: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """Rasterise a polygon into a boolean mask covering one window of the photo."""
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    points = np.round(np.asarray(polygon, dtype=float) - origin).astype(np.int32)
    if len(points) >= 3:
        cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def _boxes_meet(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _area(polygon) -> float:
    if len(polygon) < 3:
        return 0.0
    return float(cv2.contourArea(np.asarray(polygon, dtype=np.float32)))


def locate(polygon, box, parts: list[dict[str, Any]],
           kinds: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Find the part a damage lies on.

    The part holding most of the damage wins, unless the damage type names its
    own part: a broken lamp that touches a headlight is on the headlight, even
    when its outline spills further over the bumper around it.

    Parameters
    ----------
    polygon : list[list[float]]
        Damage outline in photo pixels.
    box : list[float]
        Damage box ``[x1, y1, x2, y2]`` in the same pixels.
    parts : list[dict]
        Part detections of the same photo, as the parts stage stores them
        (``polygon``, ``box``, ``label``, ``kind``, ``landmark``, ``side``,
        ``end``).
    kinds : frozenset[str]
        Part kinds this damage type belongs to ("Headlight"); empty when any
        part will do.

    Returns
    -------
    dict
        ``part_index`` (into ``parts``) and ``part`` (its landmark name, or its
        label when the pose did not name it), ``side`` and ``end`` of that part,
        ``on_part`` (share of the damage lying on it) and ``part_share``
        (share of the part the damage covers); the part fields are ``None``
        when no part holds at least ``MIN_ON_PART`` of the damage.
    """
    empty = {"part_index": None, "part": None, "side": None, "end": None,
             "on_part": 0.0, "part_share": 0.0}
    x1, y1 = math.floor(box[0]), math.floor(box[1])
    x2, y2 = math.ceil(box[2]), math.ceil(box[3])
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return empty

    origin, size = (x1, y1), (width, height)
    damage = _mask(polygon, origin, size)
    damage_area = int(damage.sum())
    if damage_area == 0:
        return empty

    overlaps = {}
    for index, part in enumerate(parts):
        if len(part["polygon"]) < 3 or not _boxes_meet(box, part["box"]):
            continue
        overlap = int((damage & _mask(part["polygon"], origin, size)).sum())
        if overlap:
            overlaps[index] = overlap
    if not overlaps:
        return empty

    own = {i: v for i, v in overlaps.items() if parts[i].get("kind") in kinds}
    best_index = max(own or overlaps, key=(own or overlaps).get)
    best_overlap = overlaps[best_index]
    on_part = best_overlap / damage_area
    if not own and on_part < MIN_ON_PART:
        return {**empty, "on_part": round(on_part, 3)}

    part = parts[best_index]
    part_area = _area(part["polygon"])
    return {
        "part_index": best_index,
        "part": part.get("landmark") or part["label"],
        "side": part.get("side"),
        "end": part.get("end"),
        "on_part": round(on_part, 3),
        "part_share": round(min(best_overlap / part_area, 1.0), 4) if part_area else 0.0,
    }


class DamageAnalyzer:
    """Segments damage in a photo and attaches it to the photo's parts.

    Parameters
    ----------
    segmenter : Segmenter
        Loaded damage segmentation model.
    kinds : Mapping[str, Iterable[str]] or None
        Damage label to the part kinds it belongs to ("Broken lamp" to
        Headlight and Rear light). Labels left out may lie on any part.
    """

    def __init__(self, segmenter: Segmenter,
                 kinds: Mapping[str, Iterable[str]] | None = None) -> None:
        self._segmenter = segmenter
        self._kinds = {label: frozenset(values) for label, values in (kinds or {}).items()}

    def analyze(self, image: np.ndarray, scale: float = 1.0,
                parts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Analyse one photo.

        Parameters
        ----------
        image : np.ndarray
            BGR image as fed to the model.
        scale : float, optional
            How much ``image`` was shrunk from the stored photo; output
            coordinates refer to the stored photo, like the parts stage's.
        parts : list[dict] or None
            The parts stage's detections for this photo.

        Returns
        -------
        dict
            ``detections``: label, confidence, polygon, box, plus where it
            lies (see :func:`locate`).
        """
        result = self._segmenter.predict(image)
        back = 1.0 / scale
        detections = []
        for detection in result.detections:
            polygon = scale_points(detection.polygon, back)
            box = [round(edge * back, 1) for edge in detection.box]
            detections.append({
                "label": detection.label,
                "confidence": detection.confidence,
                "polygon": polygon,
                "box": box,
                "area": round(_area(polygon), 1),
                **locate(polygon, box, parts or [],
                         self._kinds.get(detection.label, frozenset())),
            })
        return {"detections": detections}


def summarise(photos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge the damage found on every photo into one entry per part.

    A part seen damaged on several photos is listed once, with each damage
    type at the highest confidence any photo gave it.

    Parameters
    ----------
    photos : list[dict]
        Per-photo damage output (``photo_id``, ``detections``).

    Returns
    -------
    list[dict]
        ``part`` (``None`` for damage not on a detected part), ``side``,
        ``end``, ``damage`` (type and confidence, most confident first),
        ``photos`` (how many photos show it) and ``part_share`` (the largest
        share of the part one damage covered), most confident part first.
    """
    merged: dict[str | None, dict[str, Any]] = {}
    for photo in photos:
        for detection in photo["detections"]:
            entry = merged.setdefault(detection["part"], {
                "part": detection["part"],
                "side": detection["side"],
                "end": detection["end"],
                "damage": {},
                "photos": set(),
                "part_share": 0.0,
            })
            types = entry["damage"]
            types[detection["label"]] = max(types.get(detection["label"], 0.0),
                                            detection["confidence"])
            entry["photos"].add(photo["photo_id"])
            entry["part_share"] = max(entry["part_share"], detection["part_share"])

    summary = []
    for entry in merged.values():
        damage = sorted(entry["damage"].items(), key=lambda item: -item[1])
        summary.append({
            **entry,
            "damage": [{"type": label, "confidence": conf} for label, conf in damage],
            "photos": len(entry["photos"]),
        })
    summary.sort(key=lambda e: (e["part"] is None, -e["damage"][0]["confidence"]))
    return summary
