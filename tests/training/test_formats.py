import json
import zipfile

import cv2
import numpy as np
import pytest
import yaml

from src.training.dataset import read_record
from src.training.errors import TrainingError
from src.training.formats.coco import (
    decode_rle,
    decode_rle_counts,
    merge_pieces,
    segmentation_to_polygon,
)
from src.training.stages import prepare
from tests.training.conftest import make_config, make_image


def labels(path):
    return path.read_text().splitlines()


def test_prepare_yolo_roboflow_layout_with_class_mapping(tmp_path, roboflow_yolo):
    config = make_config(
        tmp_path,
        {
            "d": {
                "source": {"kind": "path", "path": str(roboflow_yolo)},
                "format": "yolo",
                "classes": {"junk": None},
            }
        },
    )
    out = prepare(config, "d")

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == {0: "door", 1: "wheel"}
    assert data["train"] == "images/train" and data["val"] == "images/val" and "test" not in data
    assert sorted(p.name for p in (out / "images" / "val").iterdir()) == ["c.jpg", "d.jpg"]

    assert labels(out / "labels" / "train" / "a.txt") == [
        "0 0.100000 0.100000 0.500000 0.100000 0.500000 0.500000"
    ]
    # The box line of b.txt carries no mask, so it is counted as invalid
    assert labels(out / "labels" / "train" / "b.txt")[0].startswith("1 0.600000")

    record = read_record(out)
    assert record["splits"]["train"]["dropped_instances"] == 1
    assert record["splits"]["train"]["invalid_instances"] == 1
    assert record["splits"]["val"]["empty_images"] == 1
    assert record["splits"]["train"]["per_class"] == {"door": 1, "wheel": 1}
    assert len(record["fingerprint"]) == 64


def test_prepare_yolo_detect_task_turns_polygons_into_boxes(tmp_path, roboflow_yolo):
    config = make_config(
        tmp_path,
        {
            "d": {
                "source": {"kind": "path", "path": str(roboflow_yolo)},
                "format": "yolo",
                "task": "detect",
            }
        },
    )
    out = prepare(config, "d")

    assert labels(out / "labels" / "train" / "a.txt")[0] == "0 0.300000 0.300000 0.400000 0.400000"
    assert len(labels(out / "labels" / "train" / "b.txt")) == 2  # polygon and box both kept


def test_prepare_yolo_from_a_zip_in_ultralytics_layout(tmp_path):
    archive = tmp_path / "parts.zip"
    image = make_image(tmp_path / "img.jpg")
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("pkg/parts.yaml", yaml.safe_dump({"names": {0: "hood", 1: "trunk"}}))
        for split in ("train", "val", "test"):
            bundle.write(image, f"pkg/images/{split}/x.jpg")
            bundle.writestr(f"pkg/labels/{split}/x.txt", "1 0.1 0.1 0.2 0.1 0.2 0.2\n")
    config = make_config(
        tmp_path,
        {
            "d": {
                "source": {"kind": "path", "path": str(archive), "root": "pkg"},
                "format": "yolo",
            }
        },
    )

    out = prepare(config, "d")

    assert yaml.safe_load((out / "data.yaml").read_text())["test"] == "images/test"
    assert labels(out / "labels" / "test" / "x.txt")[0].startswith("1 ")


def test_prepare_is_skipped_when_done_and_redone_with_force(tmp_path, roboflow_yolo):
    config = make_config(
        tmp_path, {"d": {"source": {"kind": "path", "path": str(roboflow_yolo)}, "format": "yolo"}}
    )
    out = prepare(config, "d")
    stamp = read_record(out)["prepared_at"]
    (out / "prepare.json").write_text(json.dumps({**read_record(out), "prepared_at": "old"}))

    prepare(config, "d")
    assert read_record(out)["prepared_at"] == "old"
    prepare(config, "d", force=True)
    assert read_record(out)["prepared_at"] >= stamp


def test_prepare_yolo_without_class_names_asks_for_them(tmp_path, roboflow_yolo):
    (roboflow_yolo / "data.yaml").unlink()
    config = make_config(
        tmp_path, {"d": {"source": {"kind": "path", "path": str(roboflow_yolo)}, "format": "yolo"}}
    )
    with pytest.raises(TrainingError, match="List them under 'names'"):
        prepare(config, "d")


def test_wrong_source_root_lists_what_is_there(tmp_path, roboflow_yolo):
    config = make_config(
        tmp_path,
        {
            "d": {
                "source": {"kind": "path", "path": str(roboflow_yolo), "root": "nope"},
                "format": "yolo",
            }
        },
    )
    with pytest.raises(TrainingError, match="holds: .*train"):
        prepare(config, "d")


def encode_rle_counts(counts):
    """COCO's rleToString, to produce test input for the decoder."""
    out = []
    for index, value in enumerate(counts):
        if index > 2:
            value -= counts[index - 2]
        more = True
        while more:
            chunk = value & 0x1F
            value >>= 5
            more = value != -1 if chunk & 0x10 else value != 0
            if more:
                chunk |= 0x20
            out.append(chr(chunk + 48))
    return "".join(out)


@pytest.mark.parametrize("counts", [[0, 5, 3], [10, 1, 2, 300, 7, 0, 4096], [2, 40, 1, 39, 1000]])
def test_compressed_rle_round_trips(counts):
    assert decode_rle_counts(encode_rle_counts(counts)) == counts


def test_rle_is_column_major():
    # 3 x 2 mask; runs over columns: 1 zero, 2 ones, 3 zeros
    mask = decode_rle({"size": [3, 2], "counts": [1, 2, 3]}, 3, 2)
    assert mask.tolist() == [[0, 0], [1, 0], [1, 0]]
    compressed = decode_rle({"size": [3, 2], "counts": encode_rle_counts([1, 2, 3])}, 3, 2)
    assert (compressed == mask).all()


def rasterise(polygon, shape=(60, 60)):
    canvas = np.zeros(shape, np.uint8)
    cv2.fillPoly(canvas, [np.round(polygon).astype(np.int32)], 1)
    return canvas


def test_merged_pieces_cover_exactly_their_union():
    a = np.array([[5, 5], [20, 5], [20, 20], [5, 20]], float)
    b = np.array([[35, 30], [50, 30], [50, 50], [35, 50]], float)
    merged = merge_pieces([a, b])

    union = rasterise(a) | rasterise(b)
    assert (rasterise(merged) == union).mean() > 0.995  # only the zero-width bridge differs


def test_segmentation_to_polygon_handles_polygons_rle_and_noise():
    square = [10, 10, 30, 10, 30, 30, 10, 30]
    speck = [0, 0, 1, 0, 1, 1]  # area 0.5, dropped as noise
    polygon = segmentation_to_polygon([square, speck], 60, 60)
    assert polygon.shape == (4, 2)

    mask = np.zeros((40, 40), np.uint8)
    mask[5:15, 5:15] = 1
    mask[25:35, 20:30] = 1
    runs, value, current = [], 0, 0
    for pixel in mask.flatten(order="F"):
        if pixel != value:
            runs.append(current)
            value, current = pixel, 0
        current += 1
    runs.append(current)
    polygon = segmentation_to_polygon({"size": [40, 40], "counts": runs}, 40, 40)
    assert polygon is not None and len(polygon) > 8  # two outlines joined

    assert segmentation_to_polygon([], 10, 10) is None


def coco_split(root, split, images, annotations, categories):
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    for info in images:
        if not info.get("missing"):
            make_image(root / f"{split}2017" / info["file_name"], (100, 50))
    data = {
        "images": [{k: v for k, v in i.items() if k != "missing"} for i in images],
        "annotations": annotations,
        "categories": categories,
    }
    (root / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(data))


def coco_spec(root, **extra):
    return {
        "source": {"kind": "path", "path": str(root)},
        "format": "coco",
        "splits": {
            s: {"images": f"{s}2017", "annotations": f"annotations/instances_{s}2017.json"}
            for s in ("train", "val")
        },
        **extra,
    }


@pytest.fixture
def coco_root(tmp_path):
    root = tmp_path / "coco"
    categories = [{"id": 7, "name": "scratch"}, {"id": 3, "name": "dent"}]  # ids out of order
    images = [
        {"id": 1, "file_name": "a.jpg", "width": 100, "height": 50},
        {"id": 2, "file_name": "b.jpg", "width": 100, "height": 50},
        {"id": 3, "file_name": "gone.jpg", "width": 100, "height": 50, "missing": True},
    ]
    annotations = [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 3,
            "iscrowd": 0,
            "bbox": [10, 10, 40, 20],
            "segmentation": [[10, 10, 50, 10, 50, 30, 10, 30]],
        },
        {
            "id": 2,
            "image_id": 1,
            "category_id": 7,
            "iscrowd": 1,
            "bbox": [0, 0, 5, 5],
            "segmentation": [[0, 0, 5, 0, 5, 5]],
        },
        {
            "id": 3,
            "image_id": 2,
            "category_id": 7,
            "iscrowd": 0,
            "bbox": [60, 5, 30, 30],
            "segmentation": [[60, 5, 70, 5, 70, 15, 60, 15], [80, 25, 90, 25, 90, 35, 80, 35]],
        },
        {
            "id": 4,
            "image_id": 2,
            "category_id": 3,
            "iscrowd": 0,
            "bbox": [1, 1, 1, 1],
            "segmentation": [],
        },
    ]
    coco_split(root, "train", images, annotations, categories)
    coco_split(root, "val", images[:1], annotations[:1], categories)
    return root


def test_prepare_coco_converts_masks_and_maps_category_ids(tmp_path, coco_root):
    config = make_config(tmp_path, {"d": coco_spec(coco_root, classes={"scratch": "scratch_mark"})})
    out = prepare(config, "d")

    names = yaml.safe_load((out / "data.yaml").read_text())["names"]
    assert names == {0: "dent", 1: "scratch_mark"}  # source ids follow category id order
    a = labels(out / "labels" / "train" / "a.txt")
    assert a == ["0 0.100000 0.200000 0.500000 0.200000 0.500000 0.600000 0.100000 0.600000"]
    b = labels(out / "labels" / "train" / "b.txt")
    assert len(b) == 1 and b[0].startswith("1 ") and len(b[0].split()) > 9  # two pieces joined

    record = read_record(out)["splits"]["train"]
    assert record["images"] == 2  # gone.jpg is missing on disk
    assert record["dropped_instances"] == 1  # the crowd region
    assert record["invalid_instances"] == 1  # the empty segmentation


def test_prepare_coco_detect_task_uses_boxes(tmp_path, coco_root):
    config = make_config(tmp_path, {"d": coco_spec(coco_root, task="detect")})
    out = prepare(config, "d")
    assert labels(out / "labels" / "train" / "a.txt") == ["0 0.300000 0.400000 0.400000 0.400000"]


def test_coco_needs_its_splits_listed(tmp_path, coco_root):
    spec = coco_spec(coco_root)
    spec.pop("splits")
    config = make_config(tmp_path, {"d": spec})
    with pytest.raises(TrainingError, match="list each split"):
        prepare(config, "d")
