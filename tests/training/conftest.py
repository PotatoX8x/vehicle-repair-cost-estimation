"""Small on-disk datasets and a stand-in for Ultralytics, so the pipeline is
tested end to end without torch, a GPU or a download."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from src.training.config import TrainingConfig


def make_image(path: Path, size=(64, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (90, 30, 30)).save(path)
    return path


def make_config(
    root: Path, datasets: dict, experiments: dict | None = None, **extra
) -> TrainingConfig:
    raw = {
        "paths": {
            "datasets": "data/datasets",
            "downloads": "data/downloads",
            "runs": "runs/train",
            "models": "models",
            "pretrained": "models/pretrained",
        },
        "defaults": {"epochs": 3, "imgsz": 64, "batch": 2, "device": None},
        "datasets": datasets,
        "experiments": experiments or {},
        **extra,
    }
    return TrainingConfig.from_dict(raw, root)


@pytest.fixture
def roboflow_yolo(tmp_path) -> Path:
    """YOLO dataset in Roboflow layout: <split>/images, 'valid' for val, names in data.yaml."""
    root = tmp_path / "src_yolo"
    (root / "data.yaml").parent.mkdir(parents=True)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": ["door", "junk", "wheel"]}))
    labels = {
        ("train", "a"): "0 0.1 0.1 0.5 0.1 0.5 0.5\n1 0.2 0.2 0.3 0.2 0.3 0.3\n",
        ("train", "b"): "2 0.6 0.6 0.9 0.6 0.9 0.9\n2 0.5 0.5 0.2 0.2\n",  # second line is a box
        ("valid", "c"): "0 0.1 0.1 0.5 0.1 0.5 0.5\n",
        ("valid", "d"): "",
    }
    for (split, stem), text in labels.items():
        make_image(root / split / "images" / f"{stem}.jpg")
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "labels" / f"{stem}.txt").write_text(text)
    return root


class FakeModel:
    """Records calls and produces the files Ultralytics would."""

    def __init__(self, path: str, calls: list, names: dict | None = None):
        self.path = path
        self.calls = calls
        self.names = names if names is not None else {0: "door", 1: "wheel"}
        self.trainer = None

    def train(self, **kwargs):
        self.calls.append(("train", self.path, kwargs))
        save_dir = Path(kwargs["project"]) / kwargs["name"]
        (save_dir / "weights").mkdir(parents=True, exist_ok=True)
        (save_dir / "weights" / "best.pt").write_bytes(b"weights")
        self.trainer = SimpleNamespace(save_dir=save_dir)

    def val(self, **kwargs):
        self.calls.append(("val", self.path, kwargs))
        x = np.linspace(0, 1, 11)
        box_f1 = np.vstack([np.sin(x * np.pi)] * 2)  # peaks at 0.5
        mask_f1 = np.vstack([np.clip(1 - abs(x - 0.3), 0, 1)] * 2)  # peaks at 0.3
        return SimpleNamespace(
            results_dict={
                "metrics/mAP50-95(B)": 0.61234,
                "metrics/mAP50-95(M)": 0.51234,
                "metrics/mAP50(M)": 0.8,
                "fitness": 0.55,
            },
            box=SimpleNamespace(maps=np.array([0.6, 0.7])),
            seg=SimpleNamespace(maps=np.array([0.5, 0.4])),
            speed={"preprocess": 0.5, "inference": 3.219, "postprocess": 1.0},
            curves=["F1-Confidence(B)", "F1-Confidence(M)"],
            curves_results=[[x, box_f1, "Confidence", "F1"], [x, mask_f1, "Confidence", "F1"]],
        )


@pytest.fixture
def fake_factory():
    calls: list = []

    def factory(path: str, names=None):
        return FakeModel(path, calls, names)

    factory.calls = calls
    return factory
