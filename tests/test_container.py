import json

from src.container import segmenter_classes, segmenter_options
from src.settings import DetectorSettings, PartClass
from src.vision.schemas import VehicleClass


def test_classes_are_keyed_by_their_name_in_the_weights():
    table = segmenter_classes([
        PartClass(model="front_left_light", name="Front left headlight", color=(1, 2, 3),
                  kind="headlight", side="left", end="front"),
        PartClass(model="hood", name="Hood", color=(4, 5, 6), kind="hood"),
    ])

    assert table == {
        "front_left_light": VehicleClass("Front left headlight", kind="headlight",
                                         side="left", end="front"),
        "hood": VehicleClass("Hood", kind="hood"),
    }


def write_card(tmp_path, card):
    weights = tmp_path / "parts.pt"
    weights.write_bytes(b"x")
    weights.with_suffix(".json").write_text(json.dumps(card), encoding="utf-8")
    return str(weights)


def test_threshold_and_size_come_from_the_model_card(tmp_path):
    weights = write_card(tmp_path, {"recommended_conf": 0.494, "imgsz": 1024})

    assert segmenter_options(DetectorSettings(weights=weights)) == {"conf": 0.494, "imgsz": 1024}


def test_the_settings_override_the_model_card(tmp_path):
    weights = write_card(tmp_path, {"recommended_conf": 0.494, "imgsz": 1024})

    options = segmenter_options(DetectorSettings(weights=weights, conf=0.3))

    assert options == {"conf": 0.3, "imgsz": 1024}


def test_without_a_card_or_settings_the_segmenter_defaults_apply(tmp_path):
    weights = tmp_path / "yolo26s-seg.pt"
    weights.write_bytes(b"x")

    assert segmenter_options(DetectorSettings(weights=str(weights))) == {}
