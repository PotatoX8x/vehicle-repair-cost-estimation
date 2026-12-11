"""Repair-cost error that computer vision causes, on the CarDD test split.

Each photo's predicted and reference damaged parts (from
:mod:`src.evaluation.binding`) are priced by the same engine, catalog and lot,
so the difference between the two estimates is the vision's alone.

Run after the binding evaluation, with the catalog in PostgreSQL:
``python -m src.evaluation.cost_error``. Results go to ``cost.json`` next to
the binding results.
"""

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from statistics import mean, median
from typing import Any

from src.evaluation.binding import ROOT, bootstrap

logger = logging.getLogger(__name__)


def relative_error(predicted: float, reference: float) -> float | None:
    """``(predicted - reference) / reference``; ``None`` for a zero reference."""
    return (predicted - reference) / reference if reference else None


def summarize(photos: Sequence[dict[str, Any]], resamples: int, seed: int) -> dict[str, Any]:
    """Cost error over photos; intervals by resampling photos.

    Each photo holds ``reference`` and ``predicted`` estimates with ``low``,
    ``expected`` and ``high`` in dollars.
    """
    priced = [p for p in photos if p["reference"]["expected"] > 0]
    errors = [
        relative_error(p["predicted"]["expected"], p["reference"]["expected"]) for p in priced
    ]

    def mean_error(sample: Sequence[float]) -> float | None:
        return mean(sample) if sample else None

    def median_absolute(sample: Sequence[float]) -> float | None:
        return median(abs(e) for e in sample) if sample else None

    def within(limit: float) -> float | None:
        return sum(abs(e) <= limit for e in errors) / len(errors) if errors else None

    def total(sample: Sequence[dict[str, Any]], side: str) -> float:
        return sum(p[side]["expected"] for p in sample)

    def overall(sample: Sequence[dict[str, Any]]) -> float | None:
        return relative_error(total(sample, "predicted"), total(sample, "reference"))

    return {
        "photos": len(photos),
        "photos_with_reference_cost": len(priced),
        "photos_with_cost_but_no_reference": sum(
            1 for p in photos if p["reference"]["expected"] == 0 and p["predicted"]["expected"] > 0
        ),
        "photos_with_reference_but_no_cost": sum(
            1 for p in priced if p["predicted"]["expected"] == 0
        ),
        "mean_error": mean_error(errors),
        "mean_error_ci": bootstrap(errors, mean_error, resamples, seed),
        "median_error": median(errors) if errors else None,
        "median_absolute_error": median_absolute(errors),
        "median_absolute_error_ci": bootstrap(errors, median_absolute, resamples, seed),
        "within_10_percent": within(0.10),
        "within_25_percent": within(0.25),
        "within_50_percent": within(0.50),
        "expected_within_reference_range": (
            sum(
                p["reference"]["low"] <= p["predicted"]["expected"] <= p["reference"]["high"]
                for p in priced
            )
            / len(priced)
            if priced
            else None
        ),
        "total_reference": total(photos, "reference"),
        "total_predicted": total(photos, "predicted"),
        "total_error": overall(photos),
        "total_error_ci": bootstrap(photos, overall, resamples, seed),
    }


def run(args: argparse.Namespace) -> None:
    from src.cost.engine import estimate
    from src.cost.snapshot import load_catalogue
    from src.db.session import make_engine, make_session_factory
    from src.domain.lot import LotInput
    from src.settings import load_settings

    settings = load_settings()
    sessions = make_session_factory(make_engine(settings.database.url))
    lot = LotInput()
    with sessions() as session:
        catalogue = load_catalogue(session, args.day)

    def price(summary: list[dict[str, Any]]) -> dict[str, float]:
        result = estimate(summary, lot, catalogue, settings.cost)
        return {
            "low": float(result.low),
            "expected": float(result.expected),
            "high": float(result.high),
        }

    photos = []
    with (args.binding / "images.jsonl").open(encoding="utf-8") as file:
        for line in file:
            image = json.loads(line)
            summaries = image["summaries"]
            photos.append(
                {
                    "image": image["image"],
                    "reference": price(summaries["reference"]),
                    "predicted": price(summaries["predicted"]),
                }
            )
    result = summarize(photos, args.resamples, args.seed)
    result["priced_on"] = args.day.isoformat()
    (args.binding / "cost.json").write_text(
        json.dumps({**result, "per_photo": photos}, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--binding", type=Path, default=ROOT / "data" / "evaluation" / "cardd-binding"
    )
    parser.add_argument("--day", type=date.fromisoformat, default=date.today())
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
