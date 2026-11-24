"""Readers that turn a source dataset into the prepared YOLO layout.

A format adapter has two methods:

- ``source_names(root, spec)``: the source's class names in id order;
- ``convert(root, spec, class_map, writer)``: write every split through the
  writer, applying the class map, and return the names of the splits written.

Supporting a new format is one more adapter in ``FORMATS``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from src.training.classes import ClassMap
from src.training.config import DatasetSpec
from src.training.dataset import DatasetWriter
from src.training.errors import TrainingError
from src.training.formats.coco import CocoFormat
from src.training.formats.yolo import YoloFormat


class FormatAdapter(Protocol):
    name: str

    def source_names(self, root: Path, spec: DatasetSpec) -> tuple[str, ...]: ...

    def convert(
        self, root: Path, spec: DatasetSpec, class_map: ClassMap, writer: DatasetWriter
    ) -> list[str]: ...


FORMATS: dict[str, FormatAdapter] = {
    adapter.name: adapter for adapter in (YoloFormat(), CocoFormat())
}


def get_format(name: str) -> FormatAdapter:
    if name not in FORMATS:
        raise TrainingError(
            f"Unknown dataset format '{name}'. Known: {', '.join(sorted(FORMATS))}."
        )
    return FORMATS[name]
