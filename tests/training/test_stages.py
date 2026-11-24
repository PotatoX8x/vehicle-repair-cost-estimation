import json

import pytest

from src.training.cli import parse_set
from src.training.dataset import read_record
from src.training.errors import TrainingError
from src.training.report import write_report
from src.training.stages import promote, run_pipeline, train, validate
from tests.training.conftest import FakeModel, make_config


@pytest.fixture
def config(tmp_path, roboflow_yolo):
    return make_config(
        tmp_path,
        {
            "parts": {
                "source": {"kind": "path", "path": str(roboflow_yolo)},
                "format": "yolo",
                "classes": {"junk": None},
            }
        },
        {
            "parts-a": {"template": "parts", "model": "yolo26n-seg.pt"},
            "parts-b": {"template": "parts", "model": "yolo11n-seg.pt", "train": {"epochs": 9}},
            "no-output": {"dataset": "parts", "model": "yolo11n-seg.pt"},
        },
        templates={"parts": {"dataset": "parts", "output": "parts", "train": {"fliplr": 0.0}}},
    )


def test_full_pipeline_with_a_stand_in_model(config, fake_factory):
    run_pipeline(
        config,
        "parts-a",
        ["prepare", "train", "validate", "promote"],
        overrides={"batch": 1},
        factory=fake_factory,
    )

    (kind, path, args), *vals = fake_factory.calls
    assert kind == "train"
    assert path == str(config.paths.pretrained / "yolo26n-seg.pt")
    assert args["data"] == str(config.paths.dataset_dir("parts") / "data.yaml")
    assert args["project"] == str(config.paths.runs) and args["name"] == "parts-a"
    assert args["fliplr"] == 0.0 and args["batch"] == 1 and args["epochs"] == 3
    assert "device" not in args

    # No test split: scores and threshold both come from val, in one pass
    assert [(call[0], call[2]["split"]) for call in vals] == [("val", "val")]
    assert vals[0][2]["imgsz"] == 64 and vals[0][2]["batch"] == 1

    run_dir = config.paths.run_dir("parts-a")
    run = json.loads((run_dir / "run.json").read_text())
    assert run["status"] == "trained"
    assert (
        run["dataset_fingerprint"] == read_record(config.paths.dataset_dir("parts"))["fingerprint"]
    )
    assert run["classes"] == ["door", "wheel"]

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["metrics"]["mAP50-95(M)"] == 0.5123
    assert metrics["per_class"]["mask_mAP50-95"] == {"door": 0.5, "wheel": 0.4}
    assert metrics["recommended_conf"]["conf"] == 0.3  # the mask curve, not the box one
    assert metrics["speed_ms"]["inference"] == 3.22

    weights = config.paths.models / "parts.pt"
    card = json.loads(weights.with_suffix(".json").read_text())
    assert weights.read_bytes() == b"weights"
    assert card["experiment"] == "parts-a" and card["recommended_conf"] == 0.3
    assert card["classes"] == ["door", "wheel"] and card["imgsz"] == 64


def test_scores_on_test_split_and_tunes_threshold_on_val(config, fake_factory, roboflow_yolo):
    from tests.training.conftest import make_image

    make_image(roboflow_yolo / "test" / "images" / "t.jpg")
    (roboflow_yolo / "test" / "labels").mkdir()
    (roboflow_yolo / "test" / "labels" / "t.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n")

    run_pipeline(config, "parts-a", ["prepare", "train", "validate"], factory=fake_factory)

    splits = [call[2]["split"] for call in fake_factory.calls if call[0] == "val"]
    assert splits == ["test", "val"]
    metrics = json.loads((config.paths.run_dir("parts-a") / "metrics.json").read_text())
    assert metrics["split"] == "test" and metrics["recommended_conf"]["split"] == "val"


def test_stages_skip_finished_work_and_force_redoes_only_what_is_named(config, fake_factory):
    run_pipeline(config, "parts-a", ["prepare", "train", "validate"], factory=fake_factory)
    prepared_at = read_record(config.paths.dataset_dir("parts"))["prepared_at"]
    fake_factory.calls.clear()

    run_pipeline(config, "parts-a", ["prepare", "train", "validate"], factory=fake_factory)
    assert fake_factory.calls == []

    run_pipeline(
        config, "parts-a", ["prepare", "train", "validate"], force={"train"}, factory=fake_factory
    )
    assert [call[0] for call in fake_factory.calls] == ["train", "val"]  # metrics went with the run
    assert read_record(config.paths.dataset_dir("parts"))["prepared_at"] == prepared_at


def test_experiments_keep_separate_runs(config, fake_factory):
    run_pipeline(config, "parts-a", ["prepare", "train"], factory=fake_factory)
    run_pipeline(config, "parts-b", ["train"], factory=fake_factory)

    assert fake_factory.calls[1][2]["epochs"] == 9 and fake_factory.calls[1][2]["fliplr"] == 0.0
    assert (config.paths.run_dir("parts-a") / "weights" / "best.pt").is_file()
    assert (config.paths.run_dir("parts-b") / "weights" / "best.pt").is_file()


def test_train_needs_a_prepared_dataset(config, fake_factory):
    with pytest.raises(TrainingError, match="prepare"):
        train(config, "parts-a", factory=fake_factory)


def test_failed_training_is_recorded(config, fake_factory):
    run_pipeline(config, "parts-a", ["prepare"], factory=fake_factory)

    def broken(path):
        model = FakeModel(path, [])
        model.train = lambda **kwargs: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
        return model

    with pytest.raises(RuntimeError):
        train(config, "parts-a", factory=broken)
    run = json.loads((config.paths.run_dir("parts-a") / "run.json").read_text())
    assert run["status"] == "failed"
    with pytest.raises(TrainingError, match="no trained weights"):
        validate(config, "parts-a", factory=fake_factory)


def test_validate_refuses_weights_with_other_classes(config, fake_factory):
    run_pipeline(config, "parts-a", ["prepare", "train"], factory=fake_factory)
    with pytest.raises(TrainingError, match="3 classes"):
        validate(
            config, "parts-a", factory=lambda path: FakeModel(path, [], {0: "a", 1: "b", 2: "c"})
        )


def test_promote_needs_an_output_and_a_validation(config, fake_factory):
    run_pipeline(config, "no-output", ["prepare", "train", "validate"], factory=fake_factory)
    with pytest.raises(TrainingError, match="no 'output'"):
        promote(config, "no-output")

    run_pipeline(config, "parts-a", ["train"], factory=fake_factory)
    with pytest.raises(TrainingError, match="not validated"):
        promote(config, "parts-a")


def test_promote_is_never_a_default_stage():
    from src.training.config import DEFAULT_STAGES

    assert "promote" not in DEFAULT_STAGES


def test_report_compares_experiments(config, fake_factory):
    for name in ("parts-a", "parts-b"):
        run_pipeline(config, name, ["prepare", "train", "validate"], factory=fake_factory)

    path, table = write_report(config)

    assert path.is_file()
    lines = table.splitlines()
    assert lines[0].startswith("| experiment | dataset | model |")
    assert len(lines) == 4
    assert "| parts-a | parts | yolo26n-seg.pt | 64 | 3 | val | 0.512 |" in table


def test_parse_set_reads_yaml_values():
    assert parse_set(["fraction=0.1", "cache=false", "classes=[0, 2]", "optimizer=AdamW"]) == {
        "fraction": 0.1,
        "cache": False,
        "classes": [0, 2],
        "optimizer": "AdamW",
    }
    with pytest.raises(TrainingError):
        parse_set(["novalue"])
