import pytest

from src.training.classes import ClassMap
from src.training.config import load_training_config
from src.training.errors import TrainingError
from tests.training.conftest import make_config

YOLO_SOURCE = {"source": {"kind": "path", "path": "x"}, "format": "yolo"}


def test_the_repository_config_loads():
    config = load_training_config()

    assert {"carparts", "cardd"} <= set(config.datasets)
    parts = config.experiment("parts-yolo26s")
    assert parts.dataset == "carparts" and parts.output == "parts_sided"
    assert config.experiment("panels-yolo26s").output == "parts"
    # Left/right classes must never be trained with mirrored images
    for name, experiment in config.experiments.items():
        if experiment.dataset == "carparts":
            assert config.train_args(experiment)["fliplr"] == 0.0, name
    damage = config.train_args(config.experiment("damage-yolo26s"))
    assert damage["imgsz"] == 1024 and damage["epochs"] == 100


def test_template_merges_nested_blocks(tmp_path):
    config = make_config(
        tmp_path,
        {"d": YOLO_SOURCE},
        {"e": {"template": "t", "model": "m.pt", "train": {"epochs": 7}}},
        templates={"t": {"dataset": "d", "output": "o", "train": {"fliplr": 0.0, "epochs": 50}}},
    )
    experiment = config.experiment("e")

    assert experiment.output == "o"
    assert experiment.train == {"fliplr": 0.0, "epochs": 7}


def test_train_args_precedence_and_unset_values(tmp_path):
    config = make_config(
        tmp_path,
        {"d": YOLO_SOURCE},
        {"e": {"dataset": "d", "model": "m.pt", "train": {"imgsz": 128}}},
    )
    args = config.train_args(config.experiment("e"), {"epochs": 1})

    assert args == {"epochs": 1, "imgsz": 128, "batch": 2}  # device: None is left out


@pytest.mark.parametrize(
    ("datasets", "experiments", "extra", "message"),
    [
        ({"d": YOLO_SOURCE}, {"e": {"dataset": "nope", "model": "m.pt"}}, {}, "not defined"),
        ({"d": YOLO_SOURCE}, {"e": {"template": "nope", "model": "m.pt"}}, {}, "template"),
        (
            {"d": YOLO_SOURCE},
            {"e": {"dataset": "d", "model": "m.pt", "train": {"data": "x"}}},
            {},
            "pipeline controls",
        ),
        ({"d": {**YOLO_SOURCE, "task": "classify"}}, {}, {}, "task"),
        ({"d": {**YOLO_SOURCE, "splits": {"holdout": "x"}}}, {}, {}, "unknown split"),
        ({"d": {"format": "yolo"}}, {}, {}, "source.kind"),
        ({"d": YOLO_SOURCE}, {}, {"evaluation": {"split": "dev"}}, "evaluation.split"),
    ],
)
def test_config_errors_say_what_to_fix(tmp_path, datasets, experiments, extra, message):
    with pytest.raises(TrainingError, match=message):
        make_config(tmp_path, datasets, experiments, **extra)


def test_class_map_merges_drops_and_keeps():
    class_map = ClassMap.build(
        ["front_door", "object", "back_door", "wheel"],
        {"front_door": "door", "back_door": "door", "object": None},
    )

    assert class_map.target_names == ("door", "wheel")
    assert [class_map.map(i) for i in range(4)] == [0, None, 0, 1]
    assert class_map.map(99) is None
    assert class_map.describe()["object"] is None


def test_class_map_can_drop_unlisted_classes():
    class_map = ClassMap.build(["a", "b", "c"], {"c": "c"}, keep_unlisted=False)
    assert class_map.target_names == ("c",)
    assert class_map.id_map == (None, None, 0)


@pytest.mark.parametrize(
    ("mapping", "message"),
    [({"typo": "x"}, "does not have"), ({"a": None, "b": None}, "drops every class")],
)
def test_class_map_errors(mapping, message):
    with pytest.raises(TrainingError, match=message):
        ClassMap.build(["a", "b"], mapping)
