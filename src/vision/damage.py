"""Damage segmentation, with each damage placed on the part it lies on.

The damage model says *what* is wrong ("Dent") and where in the photo; the
part segmentation of the same photo says which panel is there. A damage is
attached to the part whose mask it overlaps most, measured in pixels inside the
damage's bounding box, so the cost is proportional to the damage, not the photo.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import cv2
import numpy as np

from src.vision.frame import Frame, polygon_mask
from src.vision.orientation import PLACED_BY, image_axes
from src.vision.parts import Segmenter

# Share of a damage's own area that must lie on a part for it to be attached
# Below this the damage sits mostly on something the part model did not find
# (a sill, a pillar, the background) and is reported without a part
MIN_ON_PART = 0.15

# Part detections sharing at least this share of the smaller one's pixels are
# one piece found twice and are measured together
SAME_PIECE = 0.5

# Same-named part detections no further apart than this share of the smaller
# one's shorter side are pieces or units of one part
NEAR = 0.25

# Below this length of the car's left in the photo (a unit vector foreshortened;
# within about 20 degrees of a straight side view at eye level) the car's width
# hardly shows, and perspective rather than the side decides where a far part lies
MIN_WIDTH_SHOWN = 0.35

# A named piece smaller than this share of the largest piece chained with it,
# lying beside it towards the far side, is kept apart from it: most likely the
# far part of that name showing beside the near one (a far wheel under the
# car), not a piece of the near part
SLIVER = 0.1

# Kinds made of separate units the part model finds one by one: the halves
# of a rear light on the body and the boot lid, a door's glass and the fixed
# glass behind it
UNITS = frozenset({"Rear light", "Window", "Headlight"})


def _boxes_meet(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _window(polygons: list, pad: int = 0) -> tuple[tuple[int, int], tuple[int, int]]:
    points = np.concatenate([np.asarray(polygon, dtype=float) for polygon in polygons])
    x1, y1 = np.floor(points.min(axis=0)).astype(int) - pad
    x2, y2 = np.ceil(points.max(axis=0)).astype(int) + pad
    return (int(x1), int(y1)), (int(x2 - x1) + 1, int(y2 - y1) + 1)


def _union(polygons: list, origin: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    mask = np.zeros((size[1], size[0]), dtype=bool)
    for polygon in polygons:
        mask |= polygon_mask(polygon, origin, size)
    return mask


def _union_pixels(polygons: list) -> int:
    return int(_union(polygons, *_window(polygons)).sum()) if polygons else 0


def pixels(polygon) -> int:
    """Area of a polygon in whole pixels, as the shares count it."""
    if len(polygon) < 3:
        return 0
    return int(_union([polygon], *_window([polygon])).sum())


def covered(parts: list[dict[str, Any]], polygons: list) -> float:
    """Share of the union of ``parts`` that the union of ``polygons`` covers.

    Overlapping outlines count once, so two detections of one dent cover no
    more of the part than the dent itself, and a piece found twice is no
    larger than the piece itself.
    """
    shapes = [part["polygon"] for part in parts if len(part["polygon"]) >= 3]
    if not shapes or not polygons:
        return 0.0
    origin, size = _window(shapes)
    part = _union(shapes, origin, size)
    area = int(part.sum())
    if not area:
        return 0.0
    damage = _union(polygons, origin, size)
    return round(min(int((damage & part).sum()) / area, 1.0), 4)


def _same_piece(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two part detections mostly overlap: one piece found twice."""
    if not _boxes_meet(a["box"], b["box"]):
        return False
    origin, size = _window([a["polygon"], b["polygon"]])
    first, second = (polygon_mask(p["polygon"], origin, size) for p in (a, b))
    smaller = min(int(first.sum()), int(second.sum()))
    return bool(smaller) and int((first & second).sum()) >= SAME_PIECE * smaller


def _near(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two part detections touch or nearly touch: units or pieces of one part."""
    small = min(a["box"], b["box"], key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    reach = max(1, round(NEAR * min(small[2] - small[0], small[3] - small[1])))
    gap = max(
        a["box"][0] - b["box"][2],
        b["box"][0] - a["box"][2],
        a["box"][1] - b["box"][3],
        b["box"][1] - a["box"][3],
    )
    if gap > reach:
        return False
    origin, size = _window([a["polygon"], b["polygon"]])
    first = polygon_mask(a["polygon"], origin, size)
    second = polygon_mask(b["polygon"], origin, size)
    if not first.any() or not second.any():
        return False
    # Distance from every pixel to the nearest pixel of the first detection
    away = cv2.distanceTransform((~first).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float(away[second].min()) <= reach


def _components(items: list[int], linked: Callable[[int, int], bool]) -> list[list[int]]:
    """``items`` in groups, two items sharing a group when a chain of links joins them."""
    groups: list[list[int]] = []
    for item in items:
        joined = [group for group in groups if any(linked(item, other) for other in group)]
        groups = [group for group in groups if all(group is not j for j in joined)]
        groups.append(sorted([item, *(other for group in joined for other in group)]))
    return sorted(groups)


def _whole(group: list[int], linked: Callable[[int, int], bool]) -> bool:
    """Whether every member of ``group`` is linked to every other."""
    return all(linked(a, b) for n, a in enumerate(group) for b in group[n + 1 :])


def _where(part: dict[str, Any]) -> dict[str, Any]:
    """The name and position of a part detection, as damage placed on it carries them."""
    return {
        # Lower case, so names from every photo merge in the summary
        "part": (part.get("name") or part["label"]).lower(),
        "kind": part.get("kind") or part["label"],
        "side": part.get("side"),
        "end": part.get("end"),
    }


def part_instances(
    parts: list[dict[str, Any]], orientation: Mapping[str, Any] | None = None
) -> tuple[dict[int, Any], dict[Any, list[list[dict[str, Any]]]], set[Any]]:
    """Which part of the car each part detection of one photo is, and how to measure it.

    The car has one part of a kind without sides (a hood, or a bumper at each
    end), so all same-named pieces of it are one part. For other kinds,
    pieces are one part when a chain of near pieces joins them, and pieces
    apart from each other are separate parts: the two headlights seen from
    the front under a partial name, or a far-side part named like the near
    one. Of fully named parts, the one the name stands for is the near one,
    the largest (in pixels) as a rule. A part the frame cuts may look
    smaller: it is the near one when it also lies furthest towards its side
    of the car, by the photo's ``orientation`` (the parts stage's azimuth and
    elevation). Near a straight side view, where the car's width hardly
    shows, size alone decides.

    Lights and windows whose chain does not all touch may be more than one
    part: two rear lights and a light bar between them look like one light
    of three units. Such a part is reported in ``several``; it counts once
    firmly, and the summary adds an unsure second one. A named one only
    counts so when every part of its kind in the photo has its side, as from
    the side, where every light takes the near side's name.

    A part whose kind is made of units (``UNITS``) is measured unit by unit,
    pieces that mostly overlap counting as one unit found twice; any other
    part is measured over all its pieces together.

    Returns
    -------
    tuple
        Each part index's key: the name for the part a full name stands for,
        ``"<name>#<n>"`` for the n-th of the other parts of that name, the
        lowest index for a partly named part. Each key's pieces, grouped
        into what is measured together. And the keys of parts that may be
        several.
    """
    names: dict[str, list[int]] = {}
    for index, part in enumerate(parts):
        if len(part["polygon"]) >= 3:
            names.setdefault(_where(part)["part"], []).append(index)
    key_of: dict[int, Any] = {}
    pieces: dict[Any, list[list[dict[str, Any]]]] = {}
    several: set[Any] = set()

    def near(a: int, b: int) -> bool:
        return _near(parts[a], parts[b])

    toward: dict[str, np.ndarray] = {}
    if orientation:
        # Where the car's left points in the photo; with the camera above the
        # car it also points down at the near side
        _, left = image_axes(orientation["azimuth"], orientation.get("elevation", 0.0))
        if np.linalg.norm(left) >= MIN_WIDTH_SHOWN:
            toward = {"left": left, "right": -left}

    def near_first(groups: list[list[int]], side: str | None) -> list[list[int]]:
        by_size = sorted(
            groups, key=lambda g: (-_union_pixels([parts[i]["polygon"] for i in g]), g[0])
        )
        if side not in toward or len(groups) < 2:
            return by_size

        def reach(group: list[int]) -> float:
            boxes = [parts[i]["box"] for i in group]
            centre = np.mean([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes], axis=0)
            return float(centre @ toward[side])

        furthest = max(by_size, key=reach)
        if furthest is not by_size[0] and any(parts[i].get("cut") for i in furthest):
            # The near part, made smaller by the frame cutting it
            return [furthest, *(g for g in by_size if g is not furthest)]
        return by_size

    sides: dict[str, set[str | None]] = {}
    for part in parts:
        if len(part["polygon"]) >= 3:
            where = _where(part)
            sides.setdefault(where["kind"], set()).add(where["side"])

    for name, indices in names.items():
        where = _where(parts[indices[0]])
        named = not _missing(where)
        if "side" not in PLACED_BY.get(where["kind"], ()):
            groups = [indices]
        else:
            groups = _components(indices, near)
        if named and "side" in PLACED_BY.get(where["kind"], ()) and where["kind"] not in UNITS:
            groups = _apart_from_slivers(groups, parts, toward.get(where["side"]))
        if named:
            groups = near_first(groups, where["side"])
        for order, group in enumerate(groups):
            if not named:
                key = group[0]
            else:
                key = name if order == 0 else f"{name}#{order}"
            alone = not named or sides[where["kind"]] == {where["side"]}
            if where["kind"] in UNITS and alone and not _whole(group, near):
                several.add(key)
            key_of.update(dict.fromkeys(group, key))
            if where["kind"] in UNITS:
                units = _components(group, lambda a, b: _same_piece(parts[a], parts[b]))
            else:
                units = [group]
            pieces[key] = [[parts[i] for i in unit] for unit in units]
    return key_of, pieces, several


def _apart_from_slivers(
    groups: list[list[int]], parts: list[dict[str, Any]], toward: np.ndarray | None
) -> list[list[int]]:
    """``groups`` with each far-side sliver (see ``SLIVER``) a group of its own.

    A piece mostly inside the largest one is a piece of it found twice, and
    with ``toward`` (the named side's direction in the photo) known, only a
    piece lying further from the named side than the largest one is split off.
    """

    def centre(i: int) -> np.ndarray:
        b = parts[i]["box"]
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    kept = []
    for group in groups:
        size = {i: _union_pixels([parts[i]["polygon"]]) for i in group}
        main = max(group, key=lambda i: (size[i], -i))
        slivers = [
            i
            for i in group
            if size[i] < SLIVER * size[main]
            and not _same_piece(parts[i], parts[main])
            and (toward is None or centre(i) @ toward < centre(main) @ toward)
        ]
        kept.append([i for i in group if i not in slivers])
        kept += [[i] for i in slivers]
    return sorted(kept)


def _instance(index: int | None, where: dict[str, Any]) -> Any:
    """The part key of a detection without an ``instance`` (damage on no part): its
    name or index."""
    if index is None or not _missing(where):
        return where["part"]
    return index


def locate(
    polygon, box, parts: list[dict[str, Any]], kinds: frozenset[str] = frozenset()
) -> dict[str, Any]:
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
        (``polygon``, ``box``, ``label``, ``kind``, ``name``, ``side``,
        ``end``).
    kinds : frozenset[str]
        Part kinds this damage type belongs to ("Headlight"); empty when any
        part will do.

    Returns
    -------
    dict
        ``part_index`` (into ``parts``) and ``part`` (its name, "front left
        door"), ``kind``, ``side`` and ``end`` of that part, ``part_cut``
        when the part runs out of the photo,
        ``on_part`` (share of the damage lying on it) and ``part_share``
        (share of the part the damage covers); the part fields are ``None``
        when no part holds at least ``MIN_ON_PART`` of the damage.
    """
    empty = {
        "part_index": None,
        "part": None,
        "kind": None,
        "side": None,
        "end": None,
        "part_cut": False,
        "on_part": 0.0,
        "part_share": 0.0,
    }
    x1, y1 = math.floor(box[0]), math.floor(box[1])
    x2, y2 = math.ceil(box[2]), math.ceil(box[3])
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return empty

    origin, size = (x1, y1), (width, height)
    damage = polygon_mask(polygon, origin, size)
    damage_area = int(damage.sum())
    if damage_area == 0:
        return empty

    overlaps = {}
    for index, part in enumerate(parts):
        if len(part["polygon"]) < 3 or not _boxes_meet(box, part["box"]):
            continue
        overlap = int((damage & polygon_mask(part["polygon"], origin, size)).sum())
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
    return {
        "part_index": best_index,
        **_where(part),
        "part_cut": bool(part.get("cut")),
        "on_part": round(on_part, 3),
        "part_share": covered([part], [polygon]),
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

    def __init__(
        self, segmenter: Segmenter, kinds: Mapping[str, Iterable[str]] | None = None
    ) -> None:
        self._segmenter = segmenter
        self._kinds = {label: frozenset(values) for label, values in (kinds or {}).items()}

    def analyze(
        self,
        frame: Frame,
        parts: list[dict[str, Any]] | None = None,
        orientation: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Analyse one photo.

        Parameters
        ----------
        frame : Frame
            The same frame the parts stage looked at. Damage lying mostly off
            the subject vehicle is dropped; output coordinates refer to the
            stored photo, like the parts stage's.
        parts : list[dict] or None
            The parts stage's detections for this photo.
        orientation : Mapping or None
            The parts stage's orientation of this photo (``azimuth``,
            ``elevation``); it tells a near part from a far one named alike.

        Returns
        -------
        dict
            ``detections``: label, confidence, polygon, box, plus where it
            lies (see :func:`locate`), ``instance``: the key of its part
            (see :func:`part_instances`), and ``type_share``: the share of
            its part that all damage of its type on that part covers, in the
            piece it covers most.
        """
        parts = parts or []
        detections = []
        for detection in self._segmenter.predict(frame.image):
            if not frame.keeps(detection.polygon):
                continue
            polygon = frame.to_stored(detection.polygon)
            box = frame.box_to_stored(detection.box)
            detections.append(
                {
                    "label": detection.label,
                    "confidence": detection.confidence,
                    "polygon": polygon,
                    "box": box,
                    "area": pixels(polygon),
                    **locate(polygon, box, parts, self._kinds.get(detection.label, frozenset())),
                }
            )
        key_of, pieces, several = part_instances(parts, orientation)
        groups: dict[tuple[Any, str], list[dict[str, Any]]] = {}
        for detection in detections:
            if detection["part_index"] is not None:
                detection["instance"] = key_of[detection["part_index"]]
                if detection["instance"] in several:
                    detection["several"] = True
                key = (detection["instance"], detection["label"])
                groups.setdefault(key, []).append(detection)
        for (instance, _), group in groups.items():
            polygons = [d["polygon"] for d in group]
            share = max(covered(cluster, polygons) for cluster in pieces[instance])
            for detection in group:
                detection["type_share"] = share
        return {"detections": detections}


def summarise(photos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge the damage found on every photo into one entry per part.

    - In one photo, damage of one type on one part covers the union of its
      outlines: three separate dents covering 10% each cover 30%, and two
      overlapping outlines of one dent count once.
    - Across photos, each damage type keeps its largest share and its highest
      confidence. Photos where the part runs out of the frame are used only
      when no photo shows it whole, since a share of a partly seen part is
      too large.
    - A part whose side or end a photo could not tell ("door") is folded into
      the one named part it can be ("rear left door"), but never into a part
      seen apart from it in the same photo. When it could be several, it stays
      apart and is marked ``ambiguous``.
    - Parts one photo shows twice under the same partial name (both
      headlights, side unknown) are kept apart and never folded; they are
      marked ``ambiguous`` when a fully named part elsewhere could be either.
      Same-named parts from several photos may be the same ones seen again:
      they are marked ``alike``, with ``alike_firm`` the most of them one
      photo shows, and the cost estimate counts that many of them firmly.
    - A part the part model found in several pieces is one part (see
      :func:`part_instances`). Other parts a photo names like the one the
      name stands for (a far-side part named like the near one) are one
      entry across all photos, marked ``ambiguous``.
    - A light or window that may be more than one part (two lights joined
      by a light bar) counts once in its own entry and once more in an
      ``ambiguous`` one.

    Parameters
    ----------
    photos : list[dict]
        Per-photo damage output (``photo_id``, ``detections``).

    Returns
    -------
    list[dict]
        ``part`` (``None`` for damage not on a detected part), ``kind``,
        ``side``, ``end``, ``damage`` (type, confidence and ``share`` of the
        part, most confident first), ``photos`` (how many photos show it)
        and ``photo_ids``,
        ``part_share`` (the largest share of any type), ``merged`` (names
        folded in), ``ambiguous``, ``alike`` and ``alike_firm``; most
        confident part first.
    """
    seen: dict[Any, dict[str, Any]] = {}
    for photo in photos:
        photo_id = photo["photo_id"]
        instances = _instances(photo["detections"])
        names = Counter(instance["part"] for instance in instances.values())
        for key, instance in instances.items():
            part = instance["part"]
            named = part is not None and not _missing(instance)
            twin = not named and part is not None and names[part] > 1
            # A fully named part apart from the one the name stands for: other
            # parts of that name, most likely the same far-side ones in every
            # photo, are one unsure entry
            extra = named and key != part
            if twin:
                entry_key = (part, photo_id, key)
            elif extra:
                entry_key = (part, "extra")
            else:
                entry_key = part
            keys = [(entry_key, extra)]
            if instance["several"]:
                # The second part it may be: for a full name, one of the
                # other parts of that name
                keys.append(((part, "extra") if named else (part, "several"), True))
            for entry_key, unsure in keys:
                entry = seen.setdefault(
                    entry_key,
                    {
                        **{f: instance[f] for f in ("part", "kind", "side", "end")},
                        "views": {},
                        "photos": set(),
                        "twin": twin,
                        "extra": unsure,
                    },
                )
                entry["photos"].add(photo_id)
                for label, view in instance["views"].items():
                    _add_view(entry, label, photo_id, view)

    entries = list(seen.values())
    for entry in entries:
        entry["merged"] = []
        entry["ambiguous"] = entry["extra"]
    for entry in sorted(entries, key=_specificity, reverse=True):
        if entry["part"] is None or entry["extra"] or not _missing(entry):
            continue
        targets = [
            other
            for other in entries
            if other is not entry
            and not other["extra"]
            and _fits(entry, other)
            and not entry["photos"] & other["photos"]
        ]
        if len(targets) == 1 and not entry["twin"]:
            _fold(entry, targets[0])
            entries.remove(entry)
        elif targets:
            entry["ambiguous"] = True
    _mark_alike(entries)

    summary = []
    for entry in entries:
        damage = []
        for label, by_photo in entry["views"].items():
            views = list(by_photo.values())
            whole = [view for view in views if not view["cut"]] or views
            damage.append(
                {
                    "type": label,
                    "confidence": max(view["confidence"] for view in views),
                    "share": round(max(view["share"] for view in whole), 4),
                }
            )
        damage.sort(key=lambda d: -d["confidence"])
        summary.append(
            {
                "part": entry["part"],
                "kind": entry["kind"],
                "side": entry["side"],
                "end": entry["end"],
                "damage": damage,
                "photos": len(entry["photos"]),
                "photo_ids": sorted(entry["photos"]),
                "part_share": max(d["share"] for d in damage),
                "merged": sorted(entry["merged"]),
                "ambiguous": entry["ambiguous"],
                "alike": entry.get("alike"),
                "alike_firm": entry.get("alike_firm"),
            }
        )
    summary.sort(key=lambda e: (e["part"] is None, -e["damage"][0]["confidence"]))
    return summary


def _instances(detections: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    """The parts one photo shows damaged, each with its share and confidence per type.

    A part is told apart by its ``instance`` key (see :func:`part_instances`).
    """
    instances: dict[Any, dict[str, Any]] = {}
    for detection in detections:
        where = {f: detection.get(f) for f in ("part", "kind", "side", "end")}
        key = (
            detection["instance"]
            if "instance" in detection
            else _instance(detection.get("part_index"), where)
        )
        instance = instances.setdefault(key, {**where, "views": {}, "several": False})
        instance["several"] = instance["several"] or bool(detection.get("several"))
        view = instance["views"].setdefault(
            detection["label"], {"share": 0.0, "confidence": 0.0, "cut": False}
        )
        if "type_share" in detection:
            view["share"] = detection["type_share"]
        else:
            view["share"] = min(1.0, view["share"] + detection.get("part_share", 0.0))
        view["confidence"] = max(view["confidence"], detection["confidence"])
        view["cut"] = view["cut"] or bool(detection.get("part_cut"))
    return instances


def _add_view(entry: dict[str, Any], label: str, photo_id: str, view: dict[str, Any]) -> None:
    """Add one photo's view of a damage type.

    Two parts of one entry in a photo keep the worse view of those the frame
    does not cut, since a share of a part partly seen is too large.
    """
    views = entry["views"].setdefault(label, {})
    seen = views.get(photo_id)
    if seen is not None:
        whole = [v for v in (seen, view) if not v["cut"]] or [seen, view]
        worse = max(whole, key=lambda v: v["share"])
        view = {**worse, "confidence": max(seen["confidence"], view["confidence"])}
    views[photo_id] = view


def _mark_alike(entries: list[dict[str, Any]]) -> None:
    """Mark partly named parts that other photos may show again.

    Two front photos that each show the headlights, side unknown, show the
    same two headlights. Same-named entries get ``alike`` (the name) and
    ``alike_firm``: the most of them any one photo shows, so how many are
    surely different parts.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        if entry["part"] is not None and _missing(entry) and not entry["ambiguous"]:
            groups.setdefault(entry["part"], []).append(entry)
    for name, group in groups.items():
        firm = max(Counter(photo for entry in group for photo in entry["photos"]).values())
        if len(group) > firm:
            for entry in group:
                entry["alike"], entry["alike_firm"] = name, firm


def _missing(entry: dict[str, Any]) -> list[str]:
    """What the part's name would say that this entry does not: "side", "end"."""
    return [f for f in PLACED_BY.get(entry.get("kind"), ()) if entry.get(f) is None]


def _specificity(entry: dict[str, Any]) -> int:
    return sum(entry[f] is not None for f in ("side", "end"))


def _fits(entry: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether ``other`` is a more fully named part ``entry`` can be."""
    return (
        other["part"] is not None
        and other["kind"] == entry["kind"]
        and all(entry[f] is None or entry[f] == other[f] for f in ("side", "end"))
        and _specificity(other) > _specificity(entry)
    )


def _fold(entry: dict[str, Any], into: dict[str, Any]) -> None:
    for label, views in entry["views"].items():
        into["views"].setdefault(label, {}).update(views)
    into["photos"] |= entry["photos"]
    into["merged"] += [entry["part"], *entry["merged"]]
