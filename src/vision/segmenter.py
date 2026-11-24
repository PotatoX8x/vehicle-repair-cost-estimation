import logging
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from src.vision.constants import (
    DEFAULT_COLOR,
    MASK_THRESHOLD,
    RGB,
    UNKNOWN_LABEL,
)
from src.vision.schemas import Detection, SegmentationResult, VehicleClass
from src.vision.utils import render_masks, resize_masks, simplify_polygon, tally

logger = logging.getLogger(__name__)


def _load_yolo(path: str):
    """Load YOLO weights, importing ultralytics only when a model is needed.

    Keeps torch out of every process that never runs inference: the API, the
    test suite, and CI.
    """
    from ultralytics import YOLO

    return YOLO(path)


class VehicleSegmenter:
    """Segments vehicle parts in an image and counts them per class.

    Wraps a fine-tuned YOLO segmentation model, translating its raw output into
    a rendered overlay image and a per-class tally.

    Reports what each part is, and where on the vehicle only as far as the
    class says so: a model trained on ``front_left_door`` knows the side, one
    trained on ``Door`` does not. Placing the part on the whole vehicle is a
    geometric question, answered by fitting a 3D template in
    :mod:`src.vision.pose` as a separate pass.

    Parameters
    ----------
    model_path : str or Path
        Path to the YOLO segmentation weights.
    classes : Mapping[int | str, VehicleClass]
        Model class, by id or by the name stored in the weights, mapped to its
        display name and overlay colour. Classes the model emits but this
        mapping omits fall back to the model's own name and a neutral colour.
    conf : float, optional
        Confidence threshold below which detections are discarded. Default 0.6.
    alpha : float, optional
        Overlay opacity, where 0 leaves the image untouched and 1 paints the
        mask solid. Default 0.5.
    imgsz : int, optional
        Resolution images are resized to for inference. Should match what the
        model was trained at; a mismatch is logged as a warning. Default 640.

    Raises
    ------
    FileNotFoundError
        When ``model_path`` does not exist.
    ValueError
        When ``conf`` or ``alpha`` fall outside the 0-1 range, ``imgsz`` is
        not positive, or a class is named that the weights do not have.
    """

    def __init__(
        self,
        model_path: str | Path,
        classes: Mapping[int | str, VehicleClass],
        *,
        conf: float = 0.6,
        alpha: float = 0.5,
        imgsz: int = 640,
        loader: Callable[[str], object] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Segmentation weights not found at {path}. Train the model first, "
                "or copy the weights from the vehicle-segmentation project."
            )
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"conf must be between 0 and 1, got {conf}.")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
        if imgsz <= 0:
            raise ValueError(f"imgsz must be positive, got {imgsz}.")

        logger.info("Loading segmentation model from %s", path)
        self.model = (loader or _load_yolo)(str(path))
        self.classes = self._resolve_classes(classes)
        self.conf = conf
        self.alpha = alpha
        self.imgsz = imgsz

        self._warn_on_imgsz_mismatch()

    def _resolve_classes(
        self, classes: Mapping[int | str, VehicleClass]
    ) -> dict[int, VehicleClass]:
        """Key every class by model id, looking names up in the weights.

        Naming classes rather than numbering them keeps the configuration
        right when a retrained model orders its classes differently.
        """
        model_names = getattr(self.model, "names", {}) or {}
        ids = {name: class_id for class_id, name in model_names.items()}
        resolved: dict[int, VehicleClass] = {}
        unknown = []
        for key, entry in classes.items():
            if isinstance(key, str):
                if key not in ids:
                    unknown.append(key)
                    continue
                key = ids[key]
            resolved[int(key)] = entry
        if unknown:
            raise ValueError(
                f"Classes {sorted(unknown)} are not in the model; it has "
                f"{sorted(model_names.values())}."
            )
        return resolved

    def _warn_on_imgsz_mismatch(self) -> None:
        """Warn when serving at a different resolution than the model was trained at.

        Ultralytics defaults inference to 640 regardless of the checkpoint, so a
        model trained at another size is quietly served at the wrong one.
        """
        trained = getattr(getattr(self.model, "model", None), "args", {}) or {}
        trained_imgsz = trained.get("imgsz") if isinstance(trained, dict) else None

        if trained_imgsz and int(trained_imgsz) != self.imgsz:
            logger.warning(
                "Serving at imgsz=%d but the model was trained at %d; "
                "accuracy will suffer. Set inference.imgsz to %d or retrain.",
                self.imgsz,
                int(trained_imgsz),
                int(trained_imgsz),
            )
        else:
            logger.info("Inference image size: %d", self.imgsz)

    def class_name(self, class_id: int) -> str:
        """Resolve the display name of a model class id.

        Falls back to the name baked into the model weights, then to
        ``"Unknown"``, so an id outside the configured mapping is still
        reported rather than dropped.

        Parameters
        ----------
        class_id : int
            Class id as emitted by the model.

        Returns
        -------
        str
            Human-readable class name.
        """
        configured = self.classes.get(class_id)
        if configured is not None:
            return configured.name
        return self.model.names.get(class_id, UNKNOWN_LABEL)

    def class_color(self, class_id: int) -> RGB:
        """Resolve the overlay colour of a model class id.

        Parameters
        ----------
        class_id : int
            Class id as emitted by the model.

        Returns
        -------
        RGB
            Configured colour, or a neutral default for unmapped ids.
        """
        configured = self.classes.get(class_id)
        return configured.color if configured is not None else DEFAULT_COLOR

    def predict(self, image: np.ndarray, conf: float | None = None) -> SegmentationResult:
        """Segment every vehicle part in ``image`` and count them per class.

        Parameters
        ----------
        image : np.ndarray
            Input image in OpenCV BGR layout; left unmodified.
        conf : float or None, optional
            Confidence threshold for this call only. Defaults to the value
            given at construction.

        Returns
        -------
        SegmentationResult
            Rendered overlay image and the per-class counts. When nothing is
            detected the image is returned unmodified and the counts are empty.
        """
        result = self._infer(image, conf if conf is not None else self.conf)

        if result is None:
            logger.debug("No parts detected")
            return SegmentationResult(image=image, counts={}, colors={}, detections=[])

        class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
        confidences = result.boxes.conf.cpu().numpy().tolist()
        boxes = result.boxes.xyxy.cpu().numpy().tolist()

        names = [self.class_name(class_id) for class_id in class_ids]
        colors = [self.class_color(class_id) for class_id in class_ids]
        configured = [self.classes.get(class_id) for class_id in class_ids]
        masks = self._binary_masks(result, image.shape[:2])

        detections = [
            Detection(
                label=name,
                confidence=round(float(confidence), 4),
                color=color,
                polygon=simplify_polygon(polygon),
                box=tuple(round(float(edge), 1) for edge in box),
                pose=entry.pose if entry else None,
                side=entry.side if entry else None,
                end=entry.end if entry else None,
            )
            for name, color, entry, confidence, polygon, box in zip(
                names, colors, configured, confidences, result.masks.xy, boxes
            )
        ]

        counts = tally(names)
        logger.debug("Detected %d instance(s): %s", len(names), counts)

        return SegmentationResult(
            image=render_masks(image, masks, colors, self.alpha),
            counts=counts,
            colors=dict(zip(names, colors)),
            detections=detections,
        )

    def _infer(self, image: np.ndarray, conf: float):
        """Run the model and return its raw result.

        ``retina_masks`` makes Ultralytics return masks at the resolution of the
        input image, which avoids rescaling them here.

        Parameters
        ----------
        image : np.ndarray
            Input image in OpenCV BGR layout.
        conf : float
            Confidence threshold for this inference.

        Returns
        -------
        ultralytics.engine.results.Results or None
            The result for this image, or ``None`` when nothing was detected.
        """
        result = self.model(
            image, conf=conf, imgsz=self.imgsz, retina_masks=True, verbose=False
        )[0]

        if result.masks is None or len(result.masks) == 0:
            return None

        return result

    def _binary_masks(self, result, shape: tuple[int, int]) -> np.ndarray:
        """Extract boolean instance masks at the size of the source image.

        Parameters
        ----------
        result : ultralytics.engine.results.Results
            Result carrying the raw masks.
        shape : tuple[int, int]
            Target ``(height, width)``.

        Returns
        -------
        np.ndarray
            Boolean masks of shape ``(N, height, width)``.
        """
        masks = result.masks.data.cpu().numpy() > MASK_THRESHOLD

        height, width = shape
        if masks.shape[1:] != (height, width):
            logger.debug("Resizing masks from %s to %s", masks.shape[1:], (height, width))
            masks = resize_masks(masks, height, width)

        return masks
