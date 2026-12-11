"""Damage-to-part binding measured on the CarDD test split.

The reference is the same pipeline with the true CarDD outlines in place of
the damage model: both sides bind damage to the parts the parts model found,
so their difference is the error of the damage model and the binding alone.

Run: ``python -m src.evaluation.binding``. Results go to
``data/evaluation/cardd-binding/``: ``results.json`` with the metrics and
``images.jsonl`` with each photo's pairs and damaged-parts summaries, which
:mod:`src.evaluation.cost_error` prices.
"""

import argparse
import csv
import json
import logging
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.cost.engine import match_rule
from src.cost.snapshot import Rule
from src.domain.repair import ACTIONS
from src.vision.damage import summarise
from src.vision.frame import Frame
from src.vision.schemas import Detection

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
CARDD = ROOT / "data" / "downloads" / "CarDD_release" / "CarDD_COCO"
NO_ACTION = "none"
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class ReferenceSegmenter:
    """Hands the analyzer the true outlines of the photo being analyzed."""

    def __init__(self) -> None:
        self._detections: list[Detection] = []

    def show(self, outlines: Iterable[tuple[str, Sequence[float]]], frame: Frame) -> None:
        """Set the outlines ``predict`` returns next.

        ``outlines`` are ``(damage type, flat COCO polygon)`` in stored-photo
        pixels; the analyzer gets them in the frame's pixels, as a model would.
        """
        ox, oy = frame.origin
        self._detections = []
        for label, flat in outlines:
            points = [
                (x * frame.scale - ox, y * frame.scale - oy)
                for x, y in zip(flat[0::2], flat[1::2])
            ]
            if len(points) < 3:
                continue
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            self._detections.append(
                Detection(label, 1.0, points, (min(xs), min(ys), max(xs), max(ys)))
            )

    def predict(self, image) -> list[Detection]:
        return list(self._detections)


class ThresholdSegmenter:
    """One photo's model detections, cut at a confidence threshold.

    The model runs once at the lowest threshold; a higher one keeps the
    detections at or above it.
    """

    def __init__(self) -> None:
        self.detections: list[Detection] = []
        self.threshold = 0.0

    def predict(self, image) -> list[Detection]:
        return [d for d in self.detections if d.confidence >= self.threshold]


def pair_key(entry: Mapping[str, Any], damage_type: str, placed: bool) -> tuple:
    """A damaged-part pair: with side and end when ``placed``, else kind only."""
    if placed:
        return (entry["kind"], entry["side"], entry["end"], damage_type)
    return (entry["kind"], damage_type)


def pairs(summary: Iterable[Mapping[str, Any]], placed: bool) -> Counter:
    """Pairs "part, damage type" of a damaged-parts summary; damage off parts is left out."""
    found: Counter = Counter()
    for entry in summary:
        if entry["part"] is None:
            continue
        for damage in entry["damage"]:
            found[pair_key(entry, damage["type"], placed)] += 1
    return found


def shares(summary: Iterable[Mapping[str, Any]]) -> dict[tuple, float]:
    """Largest damaged share of each placed pair."""
    found: dict[tuple, float] = {}
    for entry in summary:
        if entry["part"] is None:
            continue
        for damage in entry["damage"]:
            key = pair_key(entry, damage["type"], placed=True)
            found[key] = max(found.get(key, 0.0), damage["share"])
    return found


def counts(predicted: Counter, reference: Counter) -> tuple[int, int, int]:
    """True positives, false positives and false negatives of two pair multisets."""
    tp = sum((predicted & reference).values())
    return tp, sum(predicted.values()) - tp, sum(reference.values()) - tp


def prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    """Precision, recall and F1; ``None`` where the denominator is zero."""
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {"precision": precision, "recall": recall, "f1": f1}


def bootstrap(
    rows: Sequence[Any],
    statistic: Callable[[Sequence[Any]], float | None],
    resamples: int,
    seed: int,
    level: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile interval of ``statistic`` over ``rows`` resampled with replacement."""
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        value = statistic([rows[rng.randrange(len(rows))] for _ in rows])
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    tail = (1 - level) / 2
    return values[int(tail * (len(values) - 1))], values[int((1 - tail) * (len(values) - 1))]


def load_rules(path: Path) -> list[Rule]:
    """Damage rules from the catalog's seed CSV."""
    with path.open(encoding="utf-8") as file:
        return [
            Rule(
                id=None,
                damage=row["damage"],
                part_kind=row["part_kind"] or None,
                min_share=Decimal(row["min_share"]),
                max_share=Decimal(row["max_share"]) if row["max_share"] else None,
                action=row["action"],
            )
            for row in csv.DictReader(file)
        ]


def action(damage_type: str, kind: str, share: float, rules: list[Rule]) -> str:
    rule = match_rule(damage_type, kind, share, rules)
    return NO_ACTION if rule is None else rule.action


def micro(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    """Micro-averaged F1 of per-photo counts stored under ``field``."""
    tp = sum(row[field][0] for row in rows)
    fp = sum(row[field][1] for row in rows)
    fn = sum(row[field][2] for row in rows)
    return prf(tp, fp, fn)["f1"]


def summarize(
    images: list[dict[str, Any]], rules: list[Rule], operating: float, resamples: int, seed: int
) -> dict[str, Any]:
    """Metrics over every photo; intervals by resampling photos."""
    result: dict[str, Any] = {"photos": len(images), "operating_threshold": operating}
    result["photos_with_parts"] = sum(1 for image in images if image["parts"])
    result["photos_with_orientation"] = sum(1 for image in images if image["orientation"])
    result["photos_framed"] = sum(1 for image in images if image["framed"])
    reference_damage = sum(image["reference_damage"] for image in images)
    result["reference_damage"] = reference_damage
    result["reference_damage_on_parts"] = sum(image["reference_on_parts"] for image in images)

    rows = []
    for image in images:
        reference = image["reference"]
        predicted = image["predicted"][str(operating)]
        row = {}
        for field in ("placed", "kind"):
            row[field] = counts(
                Counter({tuple(k): v for k, v in predicted["pairs"][field]}),
                Counter({tuple(k): v for k, v in reference["pairs"][field]}),
            )
        ref_shares = {tuple(k): v for k, v in reference["shares"]}
        pred_shares = {tuple(k): v for k, v in predicted["shares"]}
        common = ref_shares.keys() & pred_shares.keys()
        row["share_errors"] = [abs(pred_shares[key] - ref_shares[key]) for key in common]
        row["actions"] = [
            (
                action(key[3], key[0], ref_shares[key], rules),
                action(key[3], key[0], pred_shares[key], rules),
            )
            for key in common
        ]
        rows.append(row)

    for field in ("placed", "kind"):
        tp = sum(row[field][0] for row in rows)
        fp = sum(row[field][1] for row in rows)
        fn = sum(row[field][2] for row in rows)
        metrics: dict[str, Any] = {"tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}
        for name in ("precision", "recall", "f1"):
            def statistic(sample, name=name, field=field):
                return prf(
                    sum(r[field][0] for r in sample),
                    sum(r[field][1] for r in sample),
                    sum(r[field][2] for r in sample),
                )[name]

            metrics[f"{name}_ci"] = bootstrap(rows, statistic, resamples, seed)
        result[field] = metrics

    errors = [e for row in rows for e in row["share_errors"]]

    def mean_error(sample):
        values = [e for row in sample for e in row["share_errors"]]
        return sum(values) / len(values) if values else None

    result["share_error"] = {
        "pairs": len(errors),
        "mean": mean_error(rows),
        "mean_ci": bootstrap(rows, mean_error, resamples, seed),
        "median": sorted(errors)[len(errors) // 2] if errors else None,
    }

    labels = [*ACTIONS, NO_ACTION]
    matrix = Counter(pair for row in rows for pair in row["actions"])
    result["actions"] = {
        "labels": labels,
        "rows_reference_columns_predicted": [
            [matrix[(ref, pred)] for pred in labels] for ref in labels
        ],
        "agreement": (
            sum(matrix[(a, a)] for a in labels) / sum(matrix.values()) if matrix else None
        ),
    }

    curve = []
    for threshold in sorted(images[0]["predicted"], key=float):
        totals = {"placed": [0, 0, 0], "kind": [0, 0, 0]}
        for image in images:
            predicted = image["predicted"][threshold]
            for field in totals:
                found = counts(
                    Counter({tuple(k): v for k, v in predicted["pairs"][field]}),
                    Counter({tuple(k): v for k, v in image["reference"]["pairs"][field]}),
                )
                totals[field] = [a + b for a, b in zip(totals[field], found)]
        curve.append(
            {"threshold": float(threshold), **{f: prf(*totals[f]) for f in totals}}
        )
    result["threshold_curve"] = curve
    return result


def _as_lists(found: Counter) -> list:
    return [[list(key), value] for key, value in sorted(found.items(), key=str)]


def _outcome(summary: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pairs": {
            "placed": _as_lists(pairs(summary, True)),
            "kind": _as_lists(pairs(summary, False)),
        },
        "shares": [[list(k), v] for k, v in sorted(shares(summary).items(), key=str)],
    }


def run(args: argparse.Namespace) -> None:
    import cv2

    from src.container import build_part_analyzer, build_segmenter, build_vehicle_finder
    from src.pipeline.stages import shrink
    from src.settings import load_settings
    from src.vision.damage import DamageAnalyzer
    from src.vision.schemas import ModelClass

    settings = load_settings()
    vision = settings.vision
    tuning = vision.tuning
    finder = build_vehicle_finder(vision.vehicle, tuning)
    part_analyzer = build_part_analyzer(vision)
    damage_classes = {entry.model: ModelClass(name=entry.type) for entry in vision.damage.classes}
    kinds = {entry.type: entry.parts for entry in vision.damage.classes if entry.parts}
    type_of = {entry.model.replace("_", " "): entry.type for entry in vision.damage.classes}
    model = build_segmenter(vision.damage, damage_classes, tuning)
    operating = model.conf
    thresholds = sorted({*args.thresholds, operating})

    cached = ThresholdSegmenter()
    reference_segmenter = ReferenceSegmenter()
    predicted_analyzer = DamageAnalyzer(cached, kinds, tuning.damage)
    reference_analyzer = DamageAnalyzer(reference_segmenter, kinds, tuning.damage)

    coco = json.loads(args.annotations.read_text(encoding="utf-8"))
    categories = {c["id"]: type_of[c["name"]] for c in coco["categories"]}
    outlines: dict[int, list] = {}
    for annotation in coco["annotations"]:
        for flat in annotation["segmentation"]:
            outlines.setdefault(annotation["image_id"], []).append(
                (categories[annotation["category_id"]], flat)
            )

    args.out.mkdir(parents=True, exist_ok=True)
    images = []
    for number, info in enumerate(sorted(coco["images"], key=lambda i: i["id"]), start=1):
        image = cv2.imread(str(args.images / info["file_name"]))
        image, scale = shrink(image, tuning.max_side)
        frame, vehicle = finder.frame(image, scale)
        parts = part_analyzer.analyze(frame)

        reference_segmenter.show(outlines.get(info["id"], []), frame)
        reference = reference_analyzer.analyze(frame, parts["detections"], parts["orientation"])
        cached.detections = model.predict(frame.image, conf=min(thresholds))
        predicted = {}
        for threshold in thresholds:
            cached.threshold = threshold
            analysis = predicted_analyzer.analyze(frame, parts["detections"], parts["orientation"])
            photo = {"photo_id": info["file_name"], **analysis}
            summary = summarise([photo])
            predicted[str(threshold)] = _outcome(summary)
            if threshold == operating:
                predicted_summary = summary

        reference_summary = summarise([{"photo_id": info["file_name"], **reference}])
        images.append(
            {
                "image": info["file_name"],
                "framed": vehicle is not None,
                "parts": len(parts["detections"]),
                "orientation": parts["orientation"] is not None,
                "reference_damage": len(reference["detections"]),
                "reference_on_parts": sum(
                    1 for d in reference["detections"] if d["part_index"] is not None
                ),
                "reference": _outcome(reference_summary),
                "predicted": predicted,
                # Damaged-parts summaries at the operating threshold, for the cost error
                "summaries": {"reference": reference_summary, "predicted": predicted_summary},
            }
        )
        if number % 25 == 0:
            logger.info("%d of %d photos", number, len(coco["images"]))

    with (args.out / "images.jsonl").open("w", encoding="utf-8") as file:
        for image in images:
            file.write(json.dumps(image, ensure_ascii=False) + "\n")
    rules = load_rules(ROOT / "costs" / "seed" / "damage_rules.csv")
    result = summarize(images, rules, operating, args.resamples, args.seed)
    (args.out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "threshold_curve"}, indent=2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--annotations", type=Path, default=CARDD / "annotations" / "instances_test2017.json"
    )
    parser.add_argument("--images", type=Path, default=CARDD / "test2017")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data" / "evaluation" / "cardd-binding"
    )
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS))
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
