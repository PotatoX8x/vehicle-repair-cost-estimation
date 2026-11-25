"""The training pipeline's configuration, read from ``training.yaml``.

Datasets say where the data comes from and how to read it; experiments say
which model to fine-tune on which dataset with which arguments. Nothing about a
particular model (parts, damage) lives in code, so a new dataset or model is a
new block in the YAML file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.training.errors import TrainingError

SPLITS: tuple[str, ...] = ("train", "val", "test")
REQUIRED_SPLITS: tuple[str, ...] = ("train", "val")

STAGES: tuple[str, ...] = ("prepare", "train", "validate", "promote")
# Promoting replaces the weights the service loads, so it is never implicit
DEFAULT_STAGES: tuple[str, ...] = ("prepare", "train", "validate")

TASKS: tuple[str, ...] = ("segment", "detect")

# The pipeline sets these itself; an experiment that sets them would break the
# run layout (data, project, name) or silently resume another run
# Source kind -> the key in training.yaml that says where the data is
SOURCE_LOCATION = {"url": "url", "path": "path", "roboflow": "project"}

RESERVED_TRAIN_ARGS: frozenset[str] = frozenset({"data", "project", "name", "exist_ok", "resume"})


def _block(raw: dict, key: str, where: str) -> dict:
    value = raw.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TrainingError(f"'{where}.{key}' must be a mapping.")
    return value


def _require(raw: dict, key: str, where: str) -> Any:
    if raw.get(key) in (None, ""):
        raise TrainingError(f"'{where}.{key}' is required in training.yaml.")
    return raw[key]


def _resolve(path: str | Path, root: Path) -> Path:
    path = Path(path)
    return (path if path.is_absolute() else root / path).resolve()


def drop_unset(args: dict) -> dict:
    """Leave out ``None`` values so Ultralytics falls back to its own defaults."""
    return {key: value for key, value in args.items() if value is not None}


@dataclass(frozen=True)
class Paths:
    """Where the pipeline reads and writes."""

    datasets: Path
    downloads: Path
    runs: Path
    models: Path
    pretrained: Path

    @classmethod
    def from_config(cls, raw: dict, root: Path) -> Paths:
        block = _block(raw, "paths", "")
        defaults = {
            "datasets": "data/datasets",
            "downloads": "data/downloads",
            "runs": "runs/train",
            "models": "models",
            "pretrained": "models/pretrained",
        }
        return cls(
            **{key: _resolve(block.get(key) or value, root) for key, value in defaults.items()}
        )

    def raw_dir(self, dataset: str) -> Path:
        """Extracted source archive of a dataset."""
        return self.datasets / "_raw" / dataset

    def dataset_dir(self, dataset: str) -> Path:
        """Prepared dataset in YOLO layout."""
        return self.datasets / dataset

    def run_dir(self, experiment: str) -> Path:
        return self.runs / experiment


@dataclass(frozen=True)
class SourceSpec:
    """Where a dataset's files come from.

    ``kind`` is ``url`` (an archive to download), ``path`` (a local directory
    or archive) or ``roboflow`` (a dataset version exported by Roboflow, located
    as ``workspace/project/version``). ``root`` is the directory inside it that
    holds the data.
    """

    kind: str
    location: str
    root: str = ""
    sha256: str | None = None
    # Roboflow only: export format, and the API key
    export: str = ""
    api_key: str | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    source: SourceSpec
    format: str
    task: str = "segment"
    # Source class name -> target name, or None to drop the class
    classes: dict[str, str | None] = field(default_factory=dict)
    keep_unlisted: bool = True
    # Source class names in id order, for sources that do not ship them
    names: tuple[str, ...] | None = None
    # Format-specific: where each split lives inside the source root
    splits: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    @classmethod
    def from_config(cls, name: str, raw: dict, root: Path) -> DatasetSpec:
        where = f"datasets.{name}"
        if not isinstance(raw, dict):
            raise TrainingError(f"'{where}' must be a mapping.")
        source_raw = _block(raw, "source", where)
        kind = str(_require(source_raw, "kind", f"{where}.source"))
        if kind not in SOURCE_LOCATION:
            raise TrainingError(
                f"'{where}.source.kind' must be one of {', '.join(SOURCE_LOCATION)}, not '{kind}'."
            )
        location = str(_require(source_raw, SOURCE_LOCATION[kind], f"{where}.source"))
        if kind == "path":
            location = str(_resolve(location, root))
        if kind == "roboflow":
            version = _require(source_raw, "version", f"{where}.source")
            location = f"{location.strip('/')}/{version}"

        task = str(raw.get("task") or "segment")
        if task not in TASKS:
            raise TrainingError(f"'{where}.task' must be one of {', '.join(TASKS)}, not '{task}'.")

        classes = _block(raw, "classes", where)
        names = raw.get("names")
        if names is not None:
            names = parse_names(names, f"{where}.names")

        splits = _block(raw, "splits", where)
        unknown = set(splits) - set(SPLITS)
        if unknown:
            raise TrainingError(
                f"'{where}.splits' has unknown split(s) {sorted(unknown)}; use {', '.join(SPLITS)}."
            )

        return cls(
            name=name,
            source=SourceSpec(
                kind=kind,
                location=location,
                root=str(source_raw.get("root") or ""),
                sha256=source_raw.get("sha256"),
                export=str(source_raw.get("export") or ("yolov8" if kind == "roboflow" else "")),
                api_key=source_raw.get("api_key") or None,
            ),
            format=str(_require(raw, "format", where)),
            task=task,
            classes={
                str(key): (None if value is None else str(value)) for key, value in classes.items()
            },
            keep_unlisted=bool(raw.get("keep_unlisted", True)),
            names=names,
            splits=splits,
            options=_block(raw, "options", where),
            description=str(raw.get("description") or ""),
        )


def parse_names(names: Any, where: str) -> tuple[str, ...]:
    """Class names from a YOLO-style ``names`` entry: a list, or a mapping of id to name."""
    if isinstance(names, dict):
        try:
            ordered = sorted(names.items(), key=lambda item: int(item[0]))
        except (TypeError, ValueError) as exc:
            raise TrainingError(f"'{where}' keys must be class ids.") from exc
        if [int(key) for key, _ in ordered] != list(range(len(ordered))):
            raise TrainingError(f"'{where}' ids must run 0..n-1 without gaps.")
        return tuple(str(value) for _, value in ordered)
    if isinstance(names, list | tuple):
        return tuple(str(value) for value in names)
    raise TrainingError(f"'{where}' must be a list or a mapping of id to name.")


def apply_template(name: str, raw: dict, templates: dict) -> dict:
    """The experiment with its ``template`` filled in underneath it.

    Nested blocks (``train``, ``validate``) are merged key by key, so an
    experiment that changes one train argument keeps the template's others,
    unlike a YAML ``<<:`` merge, which would replace the whole block.
    """
    if not isinstance(raw, dict) or "template" not in raw:
        return raw
    template_name = raw["template"]
    template = templates.get(template_name)
    if not isinstance(template, dict):
        raise TrainingError(
            f"Experiment '{name}' uses template '{template_name}', which is not defined. "
            f"Templates: {', '.join(sorted(templates)) or 'none'}."
        )
    merged = {key: value for key, value in template.items() if key != "template"}
    for key, value in raw.items():
        if key == "template":
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    dataset: str
    # Pretrained checkpoint: an Ultralytics asset name (``yolo26s-seg.pt``) or a path
    model: str
    # Name the promoted weights get in the models directory (``parts`` -> parts.pt)
    output: str | None = None
    # Ultralytics train arguments on top of the shared defaults
    train: dict[str, Any] = field(default_factory=dict)
    # Ultralytics val arguments on top of those taken from training
    validate: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    @classmethod
    def from_config(cls, name: str, raw: dict) -> ExperimentSpec:
        where = f"experiments.{name}"
        if not isinstance(raw, dict):
            raise TrainingError(f"'{where}' must be a mapping.")
        train = _block(raw, "train", where)
        reserved = RESERVED_TRAIN_ARGS & set(train)
        if reserved:
            raise TrainingError(
                f"'{where}.train' sets {sorted(reserved)}, which the pipeline controls."
            )
        return cls(
            name=name,
            dataset=str(_require(raw, "dataset", where)),
            model=str(_require(raw, "model", where)),
            output=raw.get("output"),
            train=train,
            validate=_block(raw, "validate", where),
            description=str(raw.get("description") or ""),
        )


@dataclass(frozen=True)
class TrainingConfig:
    root: Path
    paths: Paths
    defaults: dict[str, Any]
    evaluation_split: str
    datasets: dict[str, DatasetSpec]
    experiments: dict[str, ExperimentSpec]

    @classmethod
    def from_dict(cls, raw: dict, root: Path) -> TrainingConfig:
        if not isinstance(raw, dict):
            raise TrainingError("training.yaml must be a mapping.")
        root = root.resolve()
        datasets = {
            name: DatasetSpec.from_config(name, spec, root)
            for name, spec in _block(raw, "datasets", "").items()
        }
        templates = _block(raw, "templates", "")
        experiments = {
            name: ExperimentSpec.from_config(name, apply_template(name, spec, templates))
            for name, spec in _block(raw, "experiments", "").items()
        }
        for experiment in experiments.values():
            if experiment.dataset not in datasets:
                raise TrainingError(
                    f"Experiment '{experiment.name}' uses dataset '{experiment.dataset}', "
                    f"which is not defined. Datasets: {', '.join(sorted(datasets)) or 'none'}."
                )

        defaults = _block(raw, "defaults", "")
        reserved = RESERVED_TRAIN_ARGS & set(defaults)
        if reserved:
            raise TrainingError(f"'defaults' sets {sorted(reserved)}, which the pipeline controls.")

        split = str(_block(raw, "evaluation", "").get("split") or "test")
        if split not in SPLITS:
            raise TrainingError(f"'evaluation.split' must be one of {', '.join(SPLITS)}.")

        return cls(
            root=root,
            paths=Paths.from_config(raw, root),
            defaults=defaults,
            evaluation_split=split,
            datasets=datasets,
            experiments=experiments,
        )

    def dataset(self, name: str) -> DatasetSpec:
        if name not in self.datasets:
            raise TrainingError(
                f"Unknown dataset '{name}'. Defined: {', '.join(sorted(self.datasets)) or 'none'}."
            )
        return self.datasets[name]

    def experiment(self, name: str) -> ExperimentSpec:
        if name not in self.experiments:
            raise TrainingError(
                f"Unknown experiment '{name}'. "
                f"Defined: {', '.join(sorted(self.experiments)) or 'none'}."
            )
        return self.experiments[name]

    def train_args(self, experiment: ExperimentSpec, overrides: dict | None = None) -> dict:
        """Shared defaults, then the experiment's own arguments, then command-line overrides."""
        overrides = overrides or {}
        reserved = RESERVED_TRAIN_ARGS & set(overrides)
        if reserved:
            raise TrainingError(f"Cannot override {sorted(reserved)}; the pipeline controls them.")
        return drop_unset({**self.defaults, **experiment.train, **overrides})


def load_training_config(filename: str = "training.yaml") -> TrainingConfig:
    """Read ``training.yaml`` from the project root, resolving ``${VAR}`` placeholders."""
    from src.core.config import load_config
    from src.core.paths import detect_project_root

    try:
        raw = load_config(filename)
    except FileNotFoundError as exc:
        raise TrainingError(f"{filename} not found in the project root.") from exc
    return TrainingConfig.from_dict(raw, detect_project_root())
