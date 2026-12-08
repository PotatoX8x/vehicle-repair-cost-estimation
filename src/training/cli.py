"""Command line of the training pipeline.

    python -m src.training list                         datasets and experiments
    python -m src.training prepare carpanels            fetch and convert one dataset
    python -m src.training run panels-yolo26s           prepare, train, validate
    python -m src.training run panels-yolo26s --stages validate promote
    python -m src.training run panels-yolo26s --epochs 5 --set fraction=0.1   quick smoke run
    python -m src.training run panels-yolo26s --force train     retrain, keep the dataset
    python -m src.training report                       compare validated experiments

Everything else comes from training.yaml.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import yaml

from src.training.config import DEFAULT_STAGES, STAGES, TrainingConfig, load_training_config
from src.training.errors import TrainingError

logger = logging.getLogger(__name__)

# Shortcuts for the Ultralytics train arguments changed most often
SHORTCUTS: tuple[tuple[str, type], ...] = (
    ("epochs", int),
    ("batch", int),
    ("imgsz", int),
    ("device", str),
    ("workers", int),
    ("patience", int),
    ("seed", int),
)


def parse_set(values: Sequence[str]) -> dict:
    """``key=value`` pairs; values are read as YAML, so ``0.1``, ``false`` and ``[1, 2]`` work."""
    result = {}
    for item in values:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise TrainingError(f"--set expects key=value, got '{item}'.")
        result[key.strip()] = yaml.safe_load(raw) if raw.strip() else None
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.training",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", default="training.yaml", help="Config file in the project root."
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR")
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="Show the datasets and experiments in the config.")

    prepare = commands.add_parser("prepare", help="Fetch and convert a dataset.")
    prepare.add_argument("dataset")
    prepare.add_argument("--force", action="store_true", help="Re-extract and re-convert.")

    run = commands.add_parser("run", help="Run stages of an experiment.")
    run.add_argument("experiment")
    run.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        default=list(DEFAULT_STAGES),
        help=f"Default: {' '.join(DEFAULT_STAGES)}. 'promote' is never implicit.",
    )
    run.add_argument(
        "--force",
        nargs="*",
        choices=STAGES,
        metavar="STAGE",
        help="Redo stages whose output exists: all selected ones, or those named.",
    )
    for name, kind in SHORTCUTS:
        run.add_argument(f"--{name}", type=kind, help=f"Override the '{name}' train argument.")
    run.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any Ultralytics train argument; repeatable.",
    )

    commands.add_parser("report", help="Write runs/train/report.md comparing validated runs.")
    return parser


def _list(config: TrainingConfig) -> None:
    print("Datasets:")
    for spec in config.datasets.values():
        print(f"  {spec.name:<14} {spec.format:<5} {spec.task:<8} {spec.description}")
    print("Experiments:")
    for spec in config.experiments.values():
        output = f"-> {spec.output}.pt" if spec.output else ""
        print(f"  {spec.name:<18} {spec.dataset:<12} {spec.model:<18} {output}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from src.core.logging import setup_logging
    from src.settings import LoggingSettings

    setup_logging(LoggingSettings(level=args.log_level))

    try:
        config = load_training_config(args.config)
        if args.command == "list":
            _list(config)
        elif args.command == "prepare":
            from src.training.stages import prepare

            prepare(config, args.dataset, force=args.force)
        elif args.command == "run":
            from src.training.stages import run_pipeline

            overrides = {name: getattr(args, name) for name, _ in SHORTCUTS}
            overrides = {k: v for k, v in overrides.items() if v is not None}
            overrides.update(parse_set(args.set))
            # --force alone redoes every selected stage; --force train redoes only training
            force = False if args.force is None else (set(args.force) if args.force else True)
            run_pipeline(config, args.experiment, args.stages, overrides=overrides, force=force)
        elif args.command == "report":
            from src.training.report import write_report

            path, table = write_report(config)
            print(table)
            print(f"Written to {path}")
    except TrainingError as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("Interrupted.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
