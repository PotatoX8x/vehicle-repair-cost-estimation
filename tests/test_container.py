from src.container import segmenter_classes
from src.vision.schemas import VehicleClass


def test_classes_are_keyed_by_model_name_or_id():
    table = segmenter_classes([
        {"model": "front_left_light", "name": "Front left headlight", "color": [1, 2, 3],
         "pose": "Headlight", "side": "left", "end": "front"},
        {"id": 4, "name": "Hood", "color": [4, 5, 6]},
    ])

    assert table == {
        "front_left_light": VehicleClass("Front left headlight", (1, 2, 3),
                                         pose="Headlight", side="left", end="front"),
        4: VehicleClass("Hood", (4, 5, 6)),
    }
