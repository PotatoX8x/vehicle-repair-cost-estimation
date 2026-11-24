"""Datasets in COCO format (CarDD and most academic datasets).

Each split is an image folder plus an ``instances`` JSON file, listed under
``splits`` in training.yaml::

    splits:
      train: {images: train2017, annotations: annotations/instances_train2017.json}

Masks may be polygons or RLE (compressed or not); an object drawn in several
pieces becomes one polygon joined by zero-width bridges, which is how YOLO
stores one instance. Crowd regions are skipped unless ``options.keep_crowd``.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.training.classes import ClassMap
from src.training.config import DatasetSpec
from src.training.dataset import DatasetWriter, format_box, format_polygon
from src.training.errors import TrainingError

logger = logging.getLogger(__name__)

# Pieces smaller than this (in pixels) are annotation noise, not object parts
MIN_PIECE_AREA = 4.0


def decode_rle_counts(counts: str) -> list[int]:
    """Run lengths from COCO's compressed RLE string (as in ``rleFrString``)."""
    runs: list[int] = []
    position = 0
    while position < len(counts):
        value, shift, more = 0, 0, True
        while more:
            chunk = ord(counts[position]) - 48
            value |= (chunk & 0x1F) << (5 * shift)
            more = bool(chunk & 0x20)
            position += 1
            shift += 1
            if not more and chunk & 0x10:
                value |= -1 << (5 * shift)
        if len(runs) > 2:
            value += runs[-2]
        runs.append(value)
    return runs


def decode_rle(rle: dict, height: int, width: int) -> np.ndarray:
    """Binary mask ``(height, width)`` from a COCO RLE dict."""
    counts = rle.get("counts")
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    runs = decode_rle_counts(counts) if isinstance(counts, str) else [int(c) for c in counts]
    h, w = rle.get("size", (height, width))
    flat = np.zeros(int(h) * int(w), dtype=np.uint8)
    position, value = 0, 0
    for run in runs:
        if value:
            flat[position : position + run] = 1
        position += run
        value ^= 1
    # COCO masks are stored column by column
    return flat.reshape((int(h), int(w)), order="F")


def mask_to_pieces(mask: np.ndarray) -> list[np.ndarray]:
    import cv2

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [c.reshape(-1, 2).astype(float) for c in contours if len(c) >= 3]


def polygon_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def merge_pieces(pieces: list[np.ndarray]) -> np.ndarray:
    """Join pieces into one outline by walking to each next piece and back.

    Every piece is entered at its point nearest to the outline built so far,
    traced all the way round, and left the way it came in. The bridges have no
    width, so the filled area is exactly the union of the pieces.
    """
    merged = pieces[0]
    for piece in pieces[1:]:
        distances = ((merged[:, None, :] - piece[None, :, :]) ** 2).sum(axis=2)
        i, j = np.unravel_index(int(np.argmin(distances)), distances.shape)
        loop = np.roll(piece, -j, axis=0)
        merged = np.concatenate([merged[: i + 1], loop, loop[:1], merged[i:]])
    return merged


def segmentation_to_polygon(segmentation, height: int, width: int) -> np.ndarray | None:
    """One outline in pixels from a COCO ``segmentation``, or ``None`` when it is empty."""
    if isinstance(segmentation, dict):
        pieces = mask_to_pieces(decode_rle(segmentation, height, width))
    elif isinstance(segmentation, list):
        pieces = [
            np.asarray(flat, dtype=float).reshape(-1, 2)
            for flat in segmentation
            if isinstance(flat, list) and len(flat) >= 6 and len(flat) % 2 == 0
        ]
    else:
        return None
    pieces = [p for p in pieces if polygon_area(p) >= MIN_PIECE_AREA]
    if not pieces:
        return None
    # Largest first, so the outline starts on the main body of the object
    pieces.sort(key=polygon_area, reverse=True)
    return merge_pieces(pieces)


def _split_files(root: Path, spec: DatasetSpec) -> dict[str, tuple[Path, Path]]:
    if not spec.splits:
        raise TrainingError(
            f"Dataset '{spec.name}' is COCO: list each split's 'images' folder and "
            "'annotations' file under 'splits' in training.yaml."
        )
    found = {}
    for split, entry in spec.splits.items():
        if not isinstance(entry, dict) or not entry.get("images") or not entry.get("annotations"):
            raise TrainingError(
                f"'datasets.{spec.name}.splits.{split}' needs 'images' and 'annotations'."
            )
        images, annotations = root / entry["images"], root / entry["annotations"]
        for path, kind in ((images, "image folder"), (annotations, "annotation file")):
            if not path.exists():
                listing = (
                    ", ".join(sorted(p.name for p in root.iterdir())) if root.is_dir() else "-"
                )
                raise TrainingError(
                    f"Split '{split}' of '{spec.name}': {kind} {path} not found "
                    f"(source root {root} holds: {listing})."
                )
        found[split] = (images, annotations)
    return found


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TrainingError(f"{path} is not valid JSON: {exc}") from exc


def _categories(data: dict, path: Path) -> list[tuple[int, str]]:
    categories = data.get("categories")
    if not categories:
        raise TrainingError(f"{path} has no 'categories'.")
    return sorted((int(c["id"]), str(c["name"])) for c in categories)


class CocoFormat:
    name = "coco"

    def source_names(self, root: Path, spec: DatasetSpec) -> tuple[str, ...]:
        reference = None
        for split, (_, annotation_file) in _split_files(root, spec).items():
            categories = _categories(_load(annotation_file), annotation_file)
            if reference is None:
                reference = categories
            elif categories != reference:
                raise TrainingError(
                    f"Split '{split}' of '{spec.name}' has different categories from the others."
                )
        return tuple(name for _, name in reference)

    def convert(
        self, root: Path, spec: DatasetSpec, class_map: ClassMap, writer: DatasetWriter
    ) -> list[str]:
        keep_crowd = bool(spec.options.get("keep_crowd", False))
        splits = _split_files(root, spec)
        for split, (images_dir, annotations_path) in splits.items():
            data = _load(annotations_path)
            # Category ids need not start at 0 or be contiguous; source class
            # ids are positions in id order, matching source_names()
            position = {
                cat_id: i for i, (cat_id, _) in enumerate(_categories(data, annotations_path))
            }
            by_image = defaultdict(list)
            for annotation in data.get("annotations", []):
                by_image[annotation["image_id"]].append(annotation)

            images = sorted(data.get("images", []), key=lambda item: str(item["file_name"]))
            missing = 0
            for info in images:
                path = images_dir / info["file_name"]
                if not path.is_file():
                    path = images_dir / Path(info["file_name"]).name
                if not path.is_file():
                    missing += 1
                    continue
                lines, dropped, invalid = self._lines(
                    by_image.get(info["id"], []), info, position, class_map, spec.task, keep_crowd
                )
                writer.add(split, path, lines, dropped=dropped, invalid=invalid)

            logger.info("Split %-5s %5d images from %s", split, len(images) - missing, images_dir)
            if missing:
                logger.warning(
                    "Split %s: %d image(s) listed in %s are missing.",
                    split,
                    missing,
                    annotations_path.name,
                )
        return list(splits)

    @staticmethod
    def _lines(annotations, info, position, class_map, task, keep_crowd):
        width, height = float(info["width"]), float(info["height"])
        lines, dropped, invalid = [], 0, 0
        for annotation in annotations:
            if annotation.get("iscrowd") and not keep_crowd:
                dropped += 1
                continue
            source_id = position.get(annotation.get("category_id"))
            target = class_map.map(source_id) if source_id is not None else None
            if target is None:
                dropped += 1
                continue

            if task == "segment":
                polygon = segmentation_to_polygon(
                    annotation.get("segmentation"), int(height), int(width)
                )
                if polygon is None:
                    invalid += 1
                    continue
                lines.append(format_polygon(target, polygon / [width, height]))
            else:
                bbox = annotation.get("bbox")
                if not bbox or len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                    invalid += 1
                    continue
                x, y, w, h = (float(v) for v in bbox)
                lines.append(
                    format_box(
                        target, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height
                    )
                )
        return lines, dropped, invalid
