"""The prepared dataset: YOLO layout, its ``data.yaml`` and the record of how it was made.

Every format adapter writes the same layout, so training and validation never
care where a dataset came from::

    <datasets>/<name>/
        images/{train,val,test}/...
        labels/{train,val,test}/...      one .txt per image, YOLO format
        data.yaml                        path, splits and target class names
        prepare.json                     source, class mapping, counts, fingerprint
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.training.config import REQUIRED_SPLITS, SPLITS
from src.training.errors import TrainingError

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)


def image_files(directory: Path) -> list[Path]:
    """Images directly inside ``directory``, sorted by name."""
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def link_or_copy(source: Path, target: Path) -> None:
    """Hard-link when the file system allows it (no extra disk), copy otherwise."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        # copyfile, not copy2: copying metadata fails on some bind mounts
        shutil.copyfile(source, target)


def format_polygon(class_id: int, points) -> str:
    """One YOLO segmentation line from normalized ``(x, y)`` points."""
    coords = " ".join(f"{min(max(float(v), 0.0), 1.0):.6f}" for point in points for v in point)
    return f"{class_id} {coords}"


def format_box(class_id: int, cx: float, cy: float, w: float, h: float) -> str:
    """One YOLO detection line from a normalized center box."""
    values = (min(max(v, 0.0), 1.0) for v in (cx, cy, w, h))
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in values)


@dataclass
class SplitStats:
    images: int = 0
    empty_images: int = 0
    instances: Counter = field(default_factory=Counter)
    dropped_instances: int = 0
    invalid_instances: int = 0

    def as_dict(self, names: tuple[str, ...]) -> dict:
        return {
            "images": self.images,
            "empty_images": self.empty_images,
            "instances": sum(self.instances.values()),
            "per_class": {names[i]: self.instances.get(i, 0) for i in range(len(names))},
            "dropped_instances": self.dropped_instances,
            "invalid_instances": self.invalid_instances,
        }


class DatasetWriter:
    """Writes images and labels into the prepared layout and counts what went in."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.stats: dict[str, SplitStats] = {}
        self._names_seen: dict[str, set[str]] = {}

    def add(self, split: str, image: Path, lines: list[str], *, dropped: int = 0, invalid: int = 0):
        if split not in SPLITS:
            raise TrainingError(f"Unknown split '{split}'.")
        stats = self.stats.setdefault(split, SplitStats())
        seen = self._names_seen.setdefault(split, set())

        # Two source folders may hold files with the same name; keep both
        stem, suffix = image.stem, image.suffix.lower()
        name = f"{stem}{suffix}"
        counter = 1
        while name in seen:
            counter += 1
            name = f"{stem}_{counter}{suffix}"
        seen.add(name)

        link_or_copy(image, self.out_dir / "images" / split / name)
        label = self.out_dir / "labels" / split / f"{Path(name).stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

        stats.images += 1
        stats.empty_images += not lines
        stats.dropped_instances += dropped
        stats.invalid_instances += invalid
        for line in lines:
            stats.instances[int(line.split(maxsplit=1)[0])] += 1


def write_data_yaml(out_dir: Path, names: tuple[str, ...], splits: list[str]) -> Path:
    """``data.yaml`` with an absolute ``path``, so training works from any directory."""
    data = {"path": str(out_dir.resolve())}
    for split in SPLITS:
        if split in splits:
            data[split] = f"images/{split}"
    data["names"] = dict(enumerate(names))
    target = out_dir / "data.yaml"
    target.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def read_data_yaml(dataset_dir: Path) -> dict:
    path = dataset_dir / "data.yaml"
    if not path.is_file():
        raise TrainingError(f"{path} not found. Run the 'prepare' stage first.")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def dataset_names(dataset_dir: Path) -> tuple[str, ...]:
    names = read_data_yaml(dataset_dir).get("names") or {}
    if isinstance(names, dict):
        return tuple(str(names[key]) for key in sorted(names, key=int))
    return tuple(str(name) for name in names)


def dataset_splits(dataset_dir: Path) -> list[str]:
    data = read_data_yaml(dataset_dir)
    return [split for split in SPLITS if data.get(split)]


def verify_prepared(dataset_dir: Path) -> dict[str, int]:
    """Image count per split; fails when a required split is missing or empty."""
    splits = dataset_splits(dataset_dir)
    counts = {split: len(image_files(dataset_dir / "images" / split)) for split in splits}
    for split in REQUIRED_SPLITS:
        if not counts.get(split):
            raise TrainingError(
                f"Split '{split}' is missing or empty in {dataset_dir}. "
                "Check the dataset's 'splits' in training.yaml."
            )
    return counts


def fingerprint(dataset_dir: Path) -> str:
    """Hash of every label file and of the image names and sizes.

    Two runs with the same fingerprint trained on the same data; images are
    identified by name and size to keep this fast on large datasets.
    """
    digest = hashlib.sha256()
    names = dataset_names(dataset_dir)
    digest.update(json.dumps(names).encode())
    for split in SPLITS:
        for image in image_files(dataset_dir / "images" / split):
            digest.update(f"{split}/{image.name}:{image.stat().st_size}\n".encode())
        labels = dataset_dir / "labels" / split
        if labels.is_dir():
            for label in sorted(labels.glob("*.txt")):
                digest.update(f"{split}/{label.name}\n".encode())
                digest.update(label.read_bytes())
    return digest.hexdigest()


def write_record(dataset_dir: Path, record: dict) -> Path:
    path = dataset_dir / "prepare.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def read_record(dataset_dir: Path) -> dict:
    path = dataset_dir / "prepare.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
