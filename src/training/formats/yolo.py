"""Datasets already in YOLO format (Ultralytics assets, Roboflow exports).

Both common layouts are found without configuration::

    images/<split>/*.jpg + labels/<split>/*.txt       (Ultralytics)
    <split>/images/*.jpg + <split>/labels/*.txt       (Roboflow)

with ``valid`` or ``validation`` accepted for ``val``. A dataset in another
layout lists its image folders under ``splits``; the label folder is the image
folder with its last ``images`` component replaced by ``labels``, as in YOLO.
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

from src.training.classes import ClassMap
from src.training.config import SPLITS, DatasetSpec, parse_names
from src.training.dataset import DatasetWriter, format_box, format_polygon, image_files
from src.training.errors import TrainingError

logger = logging.getLogger(__name__)

SPLIT_ALIASES: dict[str, tuple[str, ...]] = {
    "train": ("train",),
    "val": ("val", "valid", "validation"),
    "test": ("test",),
}


def labels_dir_for(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts)
    raise TrainingError(
        f"Cannot find the labels for {images_dir}: the path has no 'images' folder to "
        "swap for 'labels'."
    )


def find_splits(root: Path, spec: DatasetSpec) -> dict[str, Path]:
    if spec.splits:
        found = {}
        for split, relative in spec.splits.items():
            images_dir = root / str(relative)
            if not images_dir.is_dir():
                raise TrainingError(
                    f"Split '{split}' of '{spec.name}': {images_dir} does not exist."
                )
            found[split] = images_dir
        return found

    found = {}
    for split in SPLITS:
        for alias in SPLIT_ALIASES[split]:
            for candidate in (root / "images" / alias, root / alias / "images"):
                if image_files(candidate):
                    found[split] = candidate
                    break
            if split in found:
                break
    if not found:
        listing = ", ".join(sorted(p.name for p in root.iterdir())) if root.is_dir() else "nothing"
        raise TrainingError(
            f"No images/<split> or <split>/images folders in {root} (it holds: {listing}). "
            f"Set 'source.root' or 'splits' for dataset '{spec.name}'."
        )
    return found


class YoloFormat:
    name = "yolo"

    def source_names(self, root: Path, spec: DatasetSpec) -> tuple[str, ...]:
        if spec.names:
            return spec.names
        found: dict[Path, tuple[str, ...]] = {}
        for path in sorted([*root.glob("*.yaml"), *root.glob("*.yml")]):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError:
                continue
            if isinstance(data, dict) and data.get("names"):
                found[path] = parse_names(data["names"], path.name)
        if not found:
            raise TrainingError(
                f"No class names for '{spec.name}': no YAML file with 'names' in {root}. "
                "List them under 'names' in training.yaml."
            )
        if len(set(found.values())) > 1:
            raise TrainingError(
                f"YAML files in {root} disagree on the class names "
                f"({', '.join(p.name for p in found)}). List them under 'names' in training.yaml."
            )
        return next(iter(found.values()))

    def convert(
        self, root: Path, spec: DatasetSpec, class_map: ClassMap, writer: DatasetWriter
    ) -> list[str]:
        splits = find_splits(root, spec)
        for split, images_dir in splits.items():
            labels_dir = labels_dir_for(images_dir)
            images = image_files(images_dir)
            logger.info("Split %-5s %5d images from %s", split, len(images), images_dir)
            for image in images:
                lines, dropped, invalid = self._read_labels(
                    labels_dir / f"{image.stem}.txt", spec.task, class_map
                )
                writer.add(split, image, lines, dropped=dropped, invalid=invalid)
        return list(splits)

    @staticmethod
    def _read_labels(path: Path, task: str, class_map: ClassMap) -> tuple[list[str], int, int]:
        if not path.is_file():
            return [], 0, 0
        lines, dropped, invalid = [], 0, 0
        for raw in path.read_text(encoding="utf-8").splitlines():
            tokens = raw.split()
            if not tokens:
                continue
            try:
                source_id = int(float(tokens[0]))
                values = [float(v) for v in tokens[1:]]
            except ValueError:
                invalid += 1
                continue

            target = class_map.map(source_id)
            if target is None:
                dropped += 1
                continue

            is_box = len(values) == 4
            is_polygon = len(values) >= 6 and len(values) % 2 == 0
            if task == "segment":
                if not is_polygon:
                    invalid += 1  # a box carries no mask
                    continue
                points = list(zip(values[0::2], values[1::2]))
                lines.append(format_polygon(target, points))
            else:
                if is_box:
                    lines.append(format_box(target, *values))
                elif is_polygon:
                    xs, ys = values[0::2], values[1::2]
                    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                    lines.append(format_box(target, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
                else:
                    invalid += 1
        return lines, dropped, invalid
