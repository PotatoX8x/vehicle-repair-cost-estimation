import numpy as np
import pytest

from src.vision.schemas import VehicleClass
from src.vision.segmenter import VehicleSegmenter

CLASSES = {
    0: VehicleClass("Ambulance", (89, 161, 197)),
    2: VehicleClass("Car", (19, 222, 24)),
}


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
    def __init__(self, data, xy):
        self.data = _Tensor(data)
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
        self.names = names if names is not None else {0: "ambulance", 2: "car", 7: "truck"}
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


def make_segmenter(monkeypatch, tmp_path, result, names=None, **kwargs):
    weights = tmp_path / "yolo_seg.pt"
    weights.write_bytes(b"not a real checkpoint")

    model = _Model(result, names)
    segmenter = VehicleSegmenter(weights, CLASSES, loader=lambda path: model, **kwargs)
    return segmenter, model


def one_detection_result(size=8):
    mask = np.zeros((1, size, size), dtype=float)
    mask[0, 1:4, 1:4] = 1.0
    polygon = np.array([[1, 1], [4, 1], [4, 4], [1, 4]], dtype=np.float32)
    return _Result(
        boxes=_Boxes(cls=[2.0], conf=[0.9123], xyxy=[[1.0, 1.0, 4.0, 4.0]]),
        masks=_Masks(data=mask, xy=[polygon]),
    )


def test_missing_weights_raise_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="weights not found"):
        VehicleSegmenter(tmp_path / "absent.pt", CLASSES)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_out_of_range_conf_is_rejected(monkeypatch, tmp_path, bad):
    with pytest.raises(ValueError, match="conf"):
        make_segmenter(monkeypatch, tmp_path, one_detection_result(), conf=bad)


@pytest.mark.parametrize("bad", [-1.0, 2.0])
def test_out_of_range_alpha_is_rejected(monkeypatch, tmp_path, bad):
    with pytest.raises(ValueError, match="alpha"):
        make_segmenter(monkeypatch, tmp_path, one_detection_result(), alpha=bad)


def test_class_name_prefers_the_configured_label(monkeypatch, tmp_path):
    segmenter, _ = make_segmenter(monkeypatch, tmp_path, one_detection_result())

    assert segmenter.class_name(2) == "Car"


def test_class_name_falls_back_to_the_model_then_unknown(monkeypatch, tmp_path):
    segmenter, _ = make_segmenter(monkeypatch, tmp_path, one_detection_result())

    assert segmenter.class_name(7) == "truck"
    assert segmenter.class_name(99) == "Unknown"


def test_class_color_falls_back_to_the_default(monkeypatch, tmp_path):
    segmenter, _ = make_segmenter(monkeypatch, tmp_path, one_detection_result())

    assert segmenter.class_color(2) == (19, 222, 24)
    assert segmenter.class_color(7) == (255, 255, 255)


def test_predict_without_masks_returns_the_original_image(monkeypatch, tmp_path):
    segmenter, _ = make_segmenter(monkeypatch, tmp_path, _Result(masks=None))
    image = np.full((6, 6, 3), 7, dtype=np.uint8)

    result = segmenter.predict(image)

    assert result.counts == {}
    assert result.colors == {}
    assert result.detections == []
    assert np.array_equal(result.image, image)


def test_predict_counts_labels_and_builds_detections(monkeypatch, tmp_path):
    segmenter, _ = make_segmenter(monkeypatch, tmp_path, one_detection_result())
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    result = segmenter.predict(image)

    assert result.counts == {"Car": 1}
    assert result.colors == {"Car": (19, 222, 24)}
    assert result.total == 1

    (detection,) = result.detections
    assert detection.label == "Car"
    assert detection.confidence == pytest.approx(0.9123)
    assert detection.color == (19, 222, 24)
    assert detection.box == (1.0, 1.0, 4.0, 4.0)
    assert len(detection.polygon) >= 3


def test_predict_draws_the_overlay_without_mutating_the_input(monkeypatch, tmp_path):
    segmenter, _ = make_segmenter(monkeypatch, tmp_path, one_detection_result(), alpha=1.0)
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    result = segmenter.predict(image)

    assert (image == 0).all(), "predict must not modify the caller's array"
    assert result.image[2, 2].tolist() == [24, 222, 19]  # class colour, in BGR
    assert result.image[7, 7].tolist() == [0, 0, 0]


def test_predict_requests_retina_masks_and_passes_the_threshold(monkeypatch, tmp_path):
    segmenter, model = make_segmenter(monkeypatch, tmp_path, one_detection_result(), conf=0.42)

    segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert model.calls[0]["retina_masks"] is True
    assert model.calls[0]["conf"] == 0.42


def test_predict_allows_a_per_call_confidence(monkeypatch, tmp_path):
    segmenter, model = make_segmenter(monkeypatch, tmp_path, one_detection_result(), conf=0.6)

    segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8), conf=0.1)

    assert model.calls[0]["conf"] == 0.1


def test_masks_smaller_than_the_image_are_resized(monkeypatch, tmp_path):
    # Masks come back at 8x8 while the image is 16x16
    segmenter, _ = make_segmenter(monkeypatch, tmp_path, one_detection_result(size=8), alpha=1.0)
    image = np.zeros((16, 16, 3), dtype=np.uint8)

    result = segmenter.predict(image)

    assert result.image.shape == image.shape
    assert result.image.any(), "overlay should have been drawn after resizing"


def test_imgsz_is_passed_to_the_model(monkeypatch, tmp_path):
    segmenter, model = make_segmenter(monkeypatch, tmp_path, one_detection_result(), imgsz=960)

    segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert model.calls[0]["imgsz"] == 960


def test_imgsz_defaults_to_640(monkeypatch, tmp_path):
    segmenter, model = make_segmenter(monkeypatch, tmp_path, one_detection_result())

    segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8))

    assert segmenter.imgsz == 640
    assert model.calls[0]["imgsz"] == 640


@pytest.mark.parametrize("bad", [0, -320])
def test_non_positive_imgsz_is_rejected(monkeypatch, tmp_path, bad):
    with pytest.raises(ValueError, match="imgsz"):
        make_segmenter(monkeypatch, tmp_path, one_detection_result(), imgsz=bad)


def test_mismatch_between_config_and_checkpoint_is_warned(monkeypatch, tmp_path, caplog):
    segmenter, model = make_segmenter(monkeypatch, tmp_path, one_detection_result(), imgsz=640)
    # Stand in for a checkpoint that records its training resolution
    model.model = type("_Net", (), {"args": {"imgsz": 960}})()

    with caplog.at_level("WARNING"):
        segmenter._warn_on_imgsz_mismatch()

    assert "trained at 960" in caplog.text


def test_classes_can_be_named_as_the_weights_name_them(monkeypatch, tmp_path):
    weights = tmp_path / "parts.pt"
    weights.write_bytes(b"x")
    model = _Model(one_detection_result(), names={0: "ambulance", 2: "car"})
    segmenter = VehicleSegmenter(
        weights, {"car": VehicleClass("Car", (1, 2, 3))}, loader=lambda path: model
    )

    assert segmenter.class_name(2) == "Car"
    assert segmenter.class_color(2) == (1, 2, 3)


def test_a_class_the_weights_lack_is_rejected(monkeypatch, tmp_path):
    weights = tmp_path / "parts.pt"
    weights.write_bytes(b"x")
    model = _Model(one_detection_result(), names={0: "ambulance", 2: "car"})

    with pytest.raises(ValueError, match="bus"):
        VehicleSegmenter(weights, {"bus": VehicleClass("Bus")}, loader=lambda path: model)


def test_detections_carry_the_position_the_class_implies(monkeypatch, tmp_path):
    weights = tmp_path / "parts.pt"
    weights.write_bytes(b"x")
    model = _Model(one_detection_result(), names={2: "front_left_light"})
    classes = {"front_left_light": VehicleClass(
        "Front left headlight", kind="Headlight", side="left", end="front")}
    segmenter = VehicleSegmenter(weights, classes, loader=lambda path: model)

    det = segmenter.predict(np.zeros((8, 8, 3), dtype=np.uint8)).detections[0]

    assert (det.label, det.kind, det.side, det.end) == (
        "Front left headlight", "Headlight", "left", "front")
