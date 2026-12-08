import logging
from collections.abc import Callable, Mapping
from pathlib import Path

import cv2
import numpy as np

from src.settings import DEFAULT_TUNING
from src.vision.schemas import Detection, ModelClass

logger = logging.getLogger(__name__)

UNKNOWN_LABEL = "Unknown"


def simplify_polygon(
    points: np.ndarray, tolerance: float = DEFAULT_TUNING.polygon_tolerance
) -> list[tuple[float, float]]:
    """Douglas-Peucker simplification of a contour, rounded to a tenth of a pixel.

    ``tolerance`` is a share of the contour's perimeter.

    Contours that would collapse below three vertices are kept as they are.
    """
    contour = np.asarray(points, dtype=np.float32)
    if len(contour) < 3:
        return [(round(float(x), 1), round(float(y), 1)) for x, y in contour]

    epsilon = tolerance * cv2.arcLength(contour, True)
    simplified = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(simplified) < 3:
        simplified = contour

    return [(round(float(x), 1), round(float(y), 1)) for x, y in simplified]


def _load_yolo(path: str):
    """Load YOLO weights, importing ultralytics only when a model is needed.

    Keeps torch out of every process that never runs inference: the API, the
    test suite, and CI.
    """
    from ultralytics import YOLO

    return YOLO(path)


class YoloSegmenter:
    """A YOLO segmentation model whose detections carry the configured labels.

    Parameters
    ----------
    model_path : str or Path
        Path to the YOLO segmentation weights.
    classes : Mapping[str, ModelClass]
        Class name stored in the weights, mapped to how it is reported.
        Classes the model emits but this mapping omits keep the model's own
        name.
    conf : float, optional
        Confidence threshold below which detections are discarded.
    imgsz : int, optional
        Resolution images are resized to for inference. Should match what the
        model was trained at; a mismatch is logged as a warning.
    polygon_tolerance : float, optional
        Outline simplification tolerance, as a share of the outline's perimeter.
    loader : callable, optional
        Loads the weights; tests pass a stub.

    Raises
    ------
    FileNotFoundError
        When ``model_path`` does not exist.
    ValueError
        When ``conf`` falls outside the 0-1 range, ``imgsz`` is not positive,
        or a class is named that the weights do not have.
    """

    def __init__(
        self,
        model_path: str | Path,
        classes: Mapping[str, ModelClass],
        *,
        conf: float = 0.6,
        imgsz: int = 640,
        polygon_tolerance: float = DEFAULT_TUNING.polygon_tolerance,
        loader: Callable[[str], object] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Segmentation weights not found at {path}. Train and promote the model "
                "(python -m src.training) or download the pretrained weights."
            )
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"conf must be between 0 and 1, got {conf}.")
        if imgsz <= 0:
            raise ValueError(f"imgsz must be positive, got {imgsz}.")

        logger.info("Loading segmentation model from %s", path)
        self.model = (loader or _load_yolo)(str(path))
        self.classes = self._resolve_classes(classes)
        self.conf = conf
        self.imgsz = imgsz
        self.polygon_tolerance = polygon_tolerance

        self._warn_on_imgsz_mismatch()

    def _resolve_classes(self, classes: Mapping[str, ModelClass]) -> dict[int, ModelClass]:
        """Key every class by model id, looking names up in the weights.

        Naming classes rather than numbering them keeps the configuration
        right when a retrained model orders its classes differently.
        """
        model_names = getattr(self.model, "names", {}) or {}
        ids = {name: class_id for class_id, name in model_names.items()}
        unknown = sorted(name for name in classes if name not in ids)
        if unknown:
            raise ValueError(
                f"Classes {unknown} are not in the model; it has {sorted(model_names.values())}."
            )
        return {ids[name]: entry for name, entry in classes.items()}

    def _warn_on_imgsz_mismatch(self) -> None:
        """Warn when serving at a different resolution than the model was trained at.

        Ultralytics defaults inference to 640 regardless of the checkpoint, so a
        model trained at another size is quietly served at the wrong one.
        """
        trained = getattr(getattr(self.model, "model", None), "args", {}) or {}
        trained_imgsz = trained.get("imgsz") if isinstance(trained, dict) else None

        if trained_imgsz and int(trained_imgsz) != self.imgsz:
            logger.warning(
                "Serving at imgsz=%d but the model was trained at %d; accuracy will suffer. "
                "Set imgsz to %d in the model's vision block of settings.yaml, or retrain.",
                self.imgsz,
                int(trained_imgsz),
                int(trained_imgsz),
            )
        else:
            logger.info("Inference image size: %d", self.imgsz)

    def class_name(self, class_id: int) -> str:
        """The configured label, else the name in the weights, else ``"Unknown"``."""
        configured = self.classes.get(class_id)
        if configured is not None:
            return configured.name
        return self.model.names.get(class_id, UNKNOWN_LABEL)

    def predict(self, image: np.ndarray, conf: float | None = None) -> list[Detection]:
        """Every instance in a BGR ``image``, in the model's order.

        ``conf`` overrides the threshold for this call only.
        """
        # retina_masks: outlines traced at the input's resolution, not the model's
        result = self.model(
            image,
            conf=conf if conf is not None else self.conf,
            imgsz=self.imgsz,
            retina_masks=True,
            verbose=False,
        )[0]
        if result.masks is None or len(result.masks) == 0:
            return []

        class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
        confidences = result.boxes.conf.cpu().numpy().tolist()
        boxes = result.boxes.xyxy.cpu().numpy().tolist()

        detections = []
        for class_id, confidence, polygon, box in zip(
            class_ids, confidences, result.masks.xy, boxes
        ):
            entry = self.classes.get(class_id)
            detections.append(
                Detection(
                    label=self.class_name(class_id),
                    confidence=round(float(confidence), 4),
                    polygon=simplify_polygon(polygon, self.polygon_tolerance),
                    box=tuple(round(float(edge), 1) for edge in box),
                    kind=entry.kind if entry else None,
                    side=entry.side if entry else None,
                    end=entry.end if entry else None,
                )
            )
        logger.debug("Detected %d instance(s)", len(detections))
        return detections
