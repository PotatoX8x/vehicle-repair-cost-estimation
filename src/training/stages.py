"""Pipeline stages: prepare -> train -> validate -> promote.

Each stage is idempotent: it is skipped when its output exists, unless
``force``. Everything a stage needs comes from :class:`TrainingConfig`, so the
same code trains the part model and the damage model.

Run folder of an experiment (``<runs>/<experiment>/``)::

    run.json        arguments, dataset fingerprint, library versions, best weights
    weights/        Ultralytics checkpoints (best.pt, last.pt) and its plots
    eval/           validation plots on the evaluation split
    metrics.json    scores, per-class scores, speed, recommended confidence
"""

from __future__ import annotations

import json
import logging
import platform
import shutil
from collections.abc import Callable, Collection, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from src.training.classes import ClassMap
from src.training.config import STAGES, ExperimentSpec, TrainingConfig, drop_unset
from src.training.dataset import (
    DatasetWriter,
    dataset_names,
    dataset_splits,
    fingerprint,
    read_record,
    verify_prepared,
    write_data_yaml,
    write_record,
)
from src.training.errors import TrainingError
from src.training.formats import get_format
from src.training.sources import fetch

logger = logging.getLogger(__name__)

# Loads a checkpoint into an object with Ultralytics' train/val interface
ModelFactory = Callable[[str], Any]

# Validation arguments carried over from training, so a model is scored the way it was trained
VAL_ARGS_FROM_TRAIN: tuple[str, ...] = ("imgsz", "batch", "device", "workers", "half")


def load_yolo(path: str):
    from ultralytics import YOLO

    return YOLO(path)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("ultralytics", "torch"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare(config: TrainingConfig, dataset: str, *, force: bool = False) -> Path:
    """Fetch a dataset and write it in the prepared YOLO layout with its class mapping."""
    spec = config.dataset(dataset)
    out_dir = config.paths.dataset_dir(dataset)

    if (out_dir / "data.yaml").is_file() and read_record(out_dir) and not force:
        counts = verify_prepared(out_dir)
        logger.info(
            "Dataset '%s' already prepared at %s (%s), skipping (use --force to redo).",
            dataset,
            out_dir,
            ", ".join(f"{k} {v}" for k, v in counts.items()),
        )
        return out_dir

    adapter = get_format(spec.format)
    root = fetch(spec, config.paths, force=force)
    source_names = adapter.source_names(root, spec)
    class_map = ClassMap.build(source_names, spec.classes, spec.keep_unlisted)
    if not class_map.is_identity:
        logger.info(
            "Classes: %d in the source -> %d: %s",
            len(source_names),
            len(class_map.target_names),
            ", ".join(class_map.target_names),
        )

    # Build next to the target and swap at the end, so a failed run never
    # leaves a half-written dataset that looks prepared
    staging = out_dir.with_name(out_dir.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    writer = DatasetWriter(staging)
    splits = adapter.convert(root, spec, class_map, writer)
    if not writer.stats:
        raise TrainingError(f"Dataset '{dataset}': no images were found in {root}.")

    shutil.rmtree(out_dir, ignore_errors=True)
    staging.rename(out_dir)
    write_data_yaml(out_dir, class_map.target_names, splits)
    verify_prepared(out_dir)

    record = {
        "dataset": dataset,
        "description": spec.description,
        "prepared_at": _now(),
        "source": {
            "kind": spec.source.kind,
            "location": spec.source.location,
            "root": spec.source.root,
            "resolved": str(root),
        },
        "format": spec.format,
        "task": spec.task,
        "classes": list(class_map.target_names),
        "class_mapping": class_map.describe(),
        "splits": {
            split: stats.as_dict(class_map.target_names) for split, stats in writer.stats.items()
        },
        "fingerprint": fingerprint(out_dir),
    }
    write_record(out_dir, record)

    for split, stats in record["splits"].items():
        logger.info(
            "Split %-5s %5d images, %6d instances (%d dropped, %d invalid, %d without labels)",
            split,
            stats["images"],
            stats["instances"],
            stats["dropped_instances"],
            stats["invalid_instances"],
            stats["empty_images"],
        )
    logger.info("Prepared '%s' at %s", dataset, out_dir)
    return out_dir


def resolve_model(config: TrainingConfig, model: str) -> Path:
    """A path to a checkpoint as given, or an Ultralytics asset name in the pretrained folder.

    Ultralytics downloads a known asset (``yolo26s-seg.pt``) to that location on
    first use, which keeps it out of the working directory.
    """
    candidate = Path(model)
    if candidate.is_absolute() or len(candidate.parts) > 1:
        path = candidate if candidate.is_absolute() else config.root / candidate
        if not path.is_file():
            raise TrainingError(f"Checkpoint {path} not found.")
        return path
    config.paths.pretrained.mkdir(parents=True, exist_ok=True)
    return config.paths.pretrained / model


def read_run(config: TrainingConfig, experiment: str) -> dict:
    run = _read_json(config.paths.run_dir(experiment) / "run.json")
    weights = run.get("best_weights")
    if not weights or not Path(weights).is_file():
        raise TrainingError(
            f"Experiment '{experiment}' has no trained weights. Run the 'train' stage."
        )
    return run


def train(
    config: TrainingConfig,
    experiment: str,
    *,
    overrides: dict | None = None,
    force: bool = False,
    factory: ModelFactory = load_yolo,
) -> Path:
    """Fine-tune the experiment's checkpoint on its prepared dataset; returns ``best.pt``."""
    spec = config.experiment(experiment)
    run_dir = config.paths.run_dir(experiment)
    record_path = run_dir / "run.json"
    previous = _read_json(record_path)
    if previous.get("best_weights") and Path(previous["best_weights"]).is_file() and not force:
        logger.info(
            "Experiment '%s' is already trained (%s), skipping (use --force to retrain).",
            experiment,
            previous["best_weights"],
        )
        return Path(previous["best_weights"])

    dataset_dir = config.paths.dataset_dir(spec.dataset)
    counts = verify_prepared(dataset_dir)
    args = config.train_args(spec, overrides)
    pretrained = resolve_model(config, spec.model)

    # A forced rerun starts clean, so plots and checkpoints of the old run do not mix in
    shutil.rmtree(run_dir, ignore_errors=True)
    record = {
        "experiment": experiment,
        "description": spec.description,
        "dataset": spec.dataset,
        "dataset_fingerprint": read_record(dataset_dir).get("fingerprint"),
        "dataset_images": counts,
        "classes": list(dataset_names(dataset_dir)),
        "model": spec.model,
        "pretrained": str(pretrained),
        "train_args": args,
        "versions": _versions(),
        "started_at": _now(),
        "status": "running",
    }
    _write_json(record_path, record)

    logger.info(
        "Training '%s': %s on '%s' with %s",
        experiment,
        spec.model,
        spec.dataset,
        ", ".join(f"{k}={v}" for k, v in args.items()),
    )
    model = factory(str(pretrained))
    try:
        model.train(
            data=str(dataset_dir / "data.yaml"),
            project=str(config.paths.runs),
            name=experiment,
            exist_ok=True,
            **args,
        )
    except BaseException:
        record.update(status="failed", finished_at=_now())
        _write_json(record_path, record)
        raise

    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    best = Path(save_dir) / "weights" / "best.pt" if save_dir else None
    if best is None or not best.is_file():
        record.update(status="failed", finished_at=_now())
        _write_json(record_path, record)
        raise TrainingError(f"Training of '{experiment}' finished without a best.pt.")

    record.update(
        status="trained", finished_at=_now(), save_dir=str(save_dir), best_weights=str(best)
    )
    _write_json(record_path, record)
    logger.info("Best weights: %s", best)
    return best


def best_confidence(scored) -> tuple[float, float] | None:
    """Confidence with the highest mean F1 on an Ultralytics validation, and that F1.

    Validation already computes the F1-confidence curve, so this needs no
    threshold sweep. For segmentation the mask curve is preferred.
    """
    curves = list(getattr(scored, "curves_results", None) or [])
    keys = list(getattr(scored, "curves", None) or [])
    candidates = []
    for index, curve in enumerate(curves):
        x, y, x_label, _ = curve
        if "confidence" not in str(x_label).lower():
            continue
        name = keys[index] if index < len(keys) else ""
        if "f1" not in name.lower() and "f1" not in str(curve[3]).lower():
            continue
        candidates.append((name, x, y))
    if not candidates:
        return None
    masks = [c for c in candidates if "(M)" in c[0]]
    _, x, y = (masks or candidates)[0]
    scores = np.asarray(y, dtype=float)
    mean = scores.mean(axis=0) if scores.ndim > 1 else scores
    best = int(np.argmax(mean))
    return round(float(np.asarray(x)[best]), 3), round(float(mean[best]), 4)


def _per_class(scored, names: tuple[str, ...]) -> dict:
    per_class = {}
    for attribute, label in (("box", "box_mAP50-95"), ("seg", "mask_mAP50-95")):
        maps = getattr(getattr(scored, attribute, None), "maps", None)
        if maps is None:
            continue
        per_class[label] = {
            names[i] if i < len(names) else str(i): round(float(value), 4)
            for i, value in enumerate(maps)
        }
    return per_class


def _val_args(run: dict, spec: ExperimentSpec) -> dict:
    train_args = run.get("train_args", {})
    carried = {key: train_args[key] for key in VAL_ARGS_FROM_TRAIN if key in train_args}
    return drop_unset({**carried, **spec.validate})


def validate(
    config: TrainingConfig,
    experiment: str,
    *,
    force: bool = False,
    factory: ModelFactory = load_yolo,
) -> dict:
    """Score the trained model on the evaluation split and write ``metrics.json``.

    The confidence threshold is tuned on ``val`` and the scores are reported
    on the evaluation split (``test`` when the dataset has one), so the
    reported numbers are not measured on the data the threshold was picked on.
    """
    spec = config.experiment(experiment)
    run_dir = config.paths.run_dir(experiment)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file() and not force:
        logger.info(
            "'%s' is already validated (%s), skipping (use --force to redo).",
            experiment,
            metrics_path,
        )
        return _read_json(metrics_path)

    run = read_run(config, experiment)
    dataset_dir = config.paths.dataset_dir(spec.dataset)
    names = dataset_names(dataset_dir)
    split = config.evaluation_split
    if split not in dataset_splits(dataset_dir):
        logger.warning("Dataset '%s' has no '%s' split; reporting on 'val'.", spec.dataset, split)
        split = "val"

    model = factory(run["best_weights"])
    model_names = getattr(model, "names", None) or {}
    if model_names and len(model_names) != len(names):
        raise TrainingError(
            f"{run['best_weights']} has {len(model_names)} classes but dataset '{spec.dataset}' "
            f"has {len(names)}. The dataset was re-prepared with other classes; retrain."
        )

    args = _val_args(run, spec)
    data = str(dataset_dir / "data.yaml")
    common = {"data": data, "project": str(run_dir), "exist_ok": True, "verbose": False, **args}

    logger.info("Validating '%s' on the '%s' split", experiment, split)
    scored = model.val(split=split, name="eval", plots=True, **common)
    tuned_on = (
        scored if split == "val" else model.val(split="val", name="eval_val", plots=False, **common)
    )
    tuned = best_confidence(tuned_on)

    metrics = {
        "experiment": experiment,
        "dataset": spec.dataset,
        "dataset_fingerprint": read_record(dataset_dir).get("fingerprint"),
        "model": spec.model,
        "weights": run["best_weights"],
        "train_args": run.get("train_args", {}),
        "split": split,
        "classes": list(names),
        "metrics": {
            key.replace("metrics/", ""): round(float(value), 4)
            for key, value in (getattr(scored, "results_dict", None) or {}).items()
            if isinstance(value, int | float)
        },
        "per_class": _per_class(scored, names),
        "speed_ms": {
            k: round(float(v), 2) for k, v in (getattr(scored, "speed", None) or {}).items()
        },
        "recommended_conf": {"conf": tuned[0], "f1": tuned[1], "split": "val"} if tuned else None,
        "versions": _versions(),
        "evaluated_at": _now(),
    }
    _write_json(metrics_path, metrics)
    for key, value in metrics["metrics"].items():
        if key.startswith(("mAP", "precision", "recall")):
            logger.info("  %-22s %.4f", key, value)
    return metrics


def promote(config: TrainingConfig, experiment: str) -> Path:
    """Copy the experiment's best weights to ``<models>/<output>.pt`` with a model card."""
    spec = config.experiment(experiment)
    if not spec.output:
        raise TrainingError(f"Experiment '{experiment}' has no 'output' name to promote to.")
    run = read_run(config, experiment)
    metrics = _read_json(config.paths.run_dir(experiment) / "metrics.json")
    if not metrics:
        raise TrainingError(f"'{experiment}' is not validated yet. Run the 'validate' stage first.")

    config.paths.models.mkdir(parents=True, exist_ok=True)
    target = config.paths.models / f"{spec.output}.pt"
    if target.is_file():
        logger.warning("Replacing %s", target)
    shutil.copyfile(run["best_weights"], target)

    card = {
        "name": spec.output,
        "experiment": experiment,
        "description": spec.description,
        "base_model": spec.model,
        "dataset": spec.dataset,
        "dataset_fingerprint": metrics.get("dataset_fingerprint"),
        "classes": metrics.get("classes"),
        "imgsz": run.get("train_args", {}).get("imgsz"),
        "recommended_conf": (metrics.get("recommended_conf") or {}).get("conf"),
        "evaluation": {"split": metrics.get("split"), "metrics": metrics.get("metrics")},
        "versions": run.get("versions"),
        "promoted_at": _now(),
    }
    _write_json(target.with_suffix(".json"), card)
    logger.info("Promoted '%s' -> %s", experiment, target)
    return target


def run_pipeline(
    config: TrainingConfig,
    experiment: str,
    stages: Sequence[str],
    *,
    overrides: dict | None = None,
    force: bool | Collection[str] = False,
    factory: ModelFactory = load_yolo,
) -> None:
    """Run ``stages`` of an experiment in order.

    ``force`` is ``True`` to redo every stage, or the names of the stages to
    redo, so retraining does not also re-prepare the dataset.
    """
    spec = config.experiment(experiment)
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise TrainingError(f"Unknown stage(s) {unknown}. Stages: {', '.join(STAGES)}.")

    def forced(stage: str) -> bool:
        return force is True or (not isinstance(force, bool) and stage in force)

    handlers: dict[str, Callable[[], object]] = {
        "prepare": lambda: prepare(config, spec.dataset, force=forced("prepare")),
        "train": lambda: train(
            config, experiment, overrides=overrides, force=forced("train"), factory=factory
        ),
        "validate": lambda: validate(config, experiment, force=forced("validate"), factory=factory),
        "promote": lambda: promote(config, experiment),
    }
    for index, stage in enumerate(stages, start=1):
        logger.info("=== %s: stage %d/%d, %s ===", experiment, index, len(stages), stage)
        handlers[stage]()
