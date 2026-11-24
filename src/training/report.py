"""One table comparing every validated experiment, for choosing a model and for the thesis."""

from __future__ import annotations

import json
from pathlib import Path

from src.training.config import TrainingConfig

# (column title, key in metrics.json "metrics"), in display order. Mask columns
# stay empty for detection models
METRIC_COLUMNS: tuple[tuple[str, str], ...] = (
    ("mask mAP50-95", "mAP50-95(M)"),
    ("mask mAP50", "mAP50(M)"),
    ("box mAP50-95", "mAP50-95(B)"),
    ("precision", "precision(B)"),
    ("recall", "recall(B)"),
)


def collect(config: TrainingConfig) -> list[dict]:
    rows = []
    if not config.paths.runs.is_dir():
        return rows
    for path in sorted(config.paths.runs.glob("*/metrics.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return rows


def _cell(value) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def to_markdown(rows: list[dict]) -> str:
    headers = [
        "experiment",
        "dataset",
        "model",
        "imgsz",
        "epochs",
        "split",
        *(title for title, _ in METRIC_COLUMNS),
        "inference, ms",
        "conf",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]

    # Grouped by dataset, best mask (or box) score first within a dataset
    def score(row):
        metrics = row.get("metrics", {})
        return metrics.get("mAP50-95(M)", metrics.get("mAP50-95(B)", 0.0))

    for row in sorted(rows, key=lambda r: (r.get("dataset", ""), -score(r))):
        metrics = row.get("metrics", {})
        args = row.get("train_args", {})
        conf = (row.get("recommended_conf") or {}).get("conf")
        cells = [
            row.get("experiment"),
            row.get("dataset"),
            row.get("model"),
            args.get("imgsz"),
            args.get("epochs"),
            row.get("split"),
            *(metrics.get(key) for _, key in METRIC_COLUMNS),
            (row.get("speed_ms") or {}).get("inference"),
            conf,
        ]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(config: TrainingConfig) -> tuple[Path, str]:
    table = to_markdown(collect(config))
    path = config.paths.runs / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Experiments\n\n" + table, encoding="utf-8")
    return path, table
