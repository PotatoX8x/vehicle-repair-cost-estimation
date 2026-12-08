import numpy as np
import pytest

from src.vision.schemas import VehicleClass
from src.vision.segmenter import VehicleSegmenter

NAMES = {0: "ambulance", 2: "car", 7: "truck"}
CLASSES = {"ambulance": VehicleClass("Ambulance"), "car": VehicleClass("Car")}


class _Tensor:
    """Mimics the ``.cpu().numpy()`` chain of a torch tensor."""

    def __init__(self, values):
        self._values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class _Boxes:
    def __init__(self, cls, conf, xyxy):
        self.cls = _Tensor(cls)
        self.conf = _Tensor(conf)
        self.xyxy = _Tensor(xyxy)


class _Masks:
    def __init__(self, xy):
        self.xy = xy

    def __len__(self):
        return len(self.xy)


class _Result:
    def __init__(self, boxes=None, masks=None):
        self.boxes = boxes
        self.masks = masks


class _Model:
    """Callable stub with the surface VehicleSegmenter uses."""

    def __init__(self, result, names=None):
        self.result = result
        self.names = names if names is not None else NAMES
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


def make_segmenter(tmp_path, result, names=None, classes=CLASSES, **kwargs):
    weights = tmp_path / "yolo_seg.pt"
    weights.write_bytes(b"not a real checkpoint")

    model = _Model(result, names)
    segmenter = VehicleSegmenter(weights, classes, loader=lambda path: model, **kwargs)
    return segmenter, model


def one_detection_result():
    polygon = np.array([[1, 1], [4, 1], [4, 4], [1, 4]], dtype=np.float32)
    return _Result(
        boxes=_Boxes(cls=[2.0], conf=[0.9123], xyxy=[[1.0, 1.0, 4.0, 4.0]]),
        masks=_Masks(xy=[polygon]),
    )


def test_missing_weights_raise_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="weights not found"):
        VehicleSegmenter(tmp_path / "absent.pt", CLASSES)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_out_of_range_conf_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="conf"):
        make_segmenter(tmp_path, one_detection_result(), conf=bad)


def test_class_name_prefers_the_configured_label(tmp_path):
    segmenter, _ = make_segmenter(tmp_path, one_detection_result())

    assert segmenter.class_name(2) == "Car"


def test_class_name_falls_back_to_the_model_then_unknown(tmp_path):
    segmenter, _ = make_segmenter(tmp_path, one_detection_result())

    assert segmenter.class_name(7) == "truck"
    assert segmenter.class_name(99) == "Unknown"


def test_predict_without_masks_finds_nothing(tmp_path):
    segmenter, _ = make_segmenter(tmp_path, _Result(masks=None))

    assert segmenter.predict(np.full((6, 6, 3), 7, dtype=np.uint8)) == []


def test_predict_builds_detections(tmp_path):
    segmenter, _ = make_segmenter(tmp_path, one_detection_result())

    (detection,) = segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert detection.label == "Car"
    assert detection.confidence == pytest.approx(0.9123)
    assert detection.box == (1.0, 1.0, 4.0, 4.0)
    assert len(detection.polygon) >= 3


def test_predict_requests_retina_masks_and_passes_the_threshold(tmp_path):
    segmenter, model = make_segmenter(tmp_path, one_detection_result(), conf=0.42)

    segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert model.calls[0]["retina_masks"] is True
    assert model.calls[0]["conf"] == 0.42


def test_predict_allows_a_per_call_confidence(tmp_path):
    segmenter, model = make_segmenter(tmp_path, one_detection_result(), conf=0.6)

    segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8), conf=0.1)

    assert model.calls[0]["conf"] == 0.1


def test_imgsz_is_passed_to_the_model(tmp_path):
    segmenter, model = make_segmenter(tmp_path, one_detection_result(), imgsz=960)

    segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert model.calls[0]["imgsz"] == 960


def test_imgsz_defaults_to_640(tmp_path):
    segmenter, model = make_segmenter(tmp_path, one_detection_result())

    segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert segmenter.imgsz == 640
    assert model.calls[0]["imgsz"] == 640


@pytest.mark.parametrize("bad", [0, -320])
def test_non_positive_imgsz_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="imgsz"):
        make_segmenter(tmp_path, one_detection_result(), imgsz=bad)


def test_mismatch_between_config_and_checkpoint_is_warned(tmp_path, caplog):
    segmenter, model = make_segmenter(tmp_path, one_detection_result(), imgsz=640)
    # Stand in for a checkpoint that records its training resolution
    model.model = type("_Net", (), {"args": {"imgsz": 960}})()

    with caplog.at_level("WARNING"):
        segmenter._warn_on_imgsz_mismatch()

    assert "trained at 960" in caplog.text


def test_a_class_the_weights_lack_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="bus"):
        make_segmenter(tmp_path, one_detection_result(), classes={"bus": VehicleClass("Bus")})


def test_detections_carry_the_position_the_class_implies(tmp_path):
    classes = {"front_left_light": VehicleClass(
        "Front left headlight", kind="headlight", side="left", end="front")}
    segmenter, _ = make_segmenter(
        tmp_path, one_detection_result(), names={2: "front_left_light"}, classes=classes
    )

    det = segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8))[0]

    assert (det.label, det.kind, det.side, det.end) == (
        "Front left headlight", "headlight", "left", "front")
