"""Which way the car faces, and the parts' sides and ends that follow from it.

The angle comes from Orient Anything (Wang et al., ICML 2025; weights CC BY 4.0),
a DINOv2 model trained on rendered objects that predicts an object's orientation
from one image. In ``notebooks/orientation_comparison.ipynb`` it put 98% of
turntable frames within 30° of the truth, against 52% for the 3D template fit it
replaces. It runs on the subject vehicle with the background painted out.

Angles: ``azimuth`` 0° means the car faces the camera and 90° that the camera
stands at the car's left; ``elevation`` is the camera's height above the ground
plane, in degrees. The car's own frame has x to the nose, y to its left, z up.

Download the weights once: ``python -m src.vision.orientation download``.
"""

import argparse
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.vision.frame import Frame

# Within this many degrees of a straight front, rear or side view, both sides
# (or both ends) of the car are in view and a part's position decides
BOTH_VISIBLE = 15.0

# Lamps of one end with a gap across the car wider than this share of the
# narrower one are on two sides; closer, they are units of one lamp
LAMPS_APART = 0.5

# More than this many degrees off a straight front or rear view, a lone lamp of
# the near end is the near one: the far one is behind the corner
LONE_LAMP_NEAR = 45.0

# Which of side and end each part kind is named by. Kinds not listed are unique
# parts (hood, windscreen, ...) named by their label alone
PLACED_BY: dict[str, tuple[str, ...]] = {
    "Wheel": ("side", "end"),
    "Door": ("side", "end"),
    "Mirror": ("side",),
    "Headlight": ("side",),
    "Rear light": ("side",),
    "Bumper": ("end",),
    "Fender": ("side",),
    "Quarter panel": ("side",),
    "Rocker panel": ("side",),
    "Window": ("side", "end"),
    "License plate": ("end",),
}

# Which face of the car a part kind sits on: a flank (left or right side) or an
# end (front or rear face)
FACE: dict[str, str] = {
    "Wheel": "flank",
    "Door": "flank",
    "Mirror": "flank",
    "Headlight": "end",
    "Rear light": "end",
    "Bumper": "end",
    "Fender": "flank",
    "Quarter panel": "flank",
    "Rocker panel": "flank",
    "Window": "flank",
    "License plate": "end",
}

# Kinds whose end is fixed by what they are, used as front and rear references
KIND_END: dict[str, str] = {
    "Hood": "front",
    "Windscreen": "front",
    "Headlight": "front",
    "Rear glass": "rear",
    "Trunk": "rear",
    "Rear light": "rear",
    "Grille": "front",
    "Fender": "front",
    "Quarter panel": "rear",
}

NAMES: dict[str, str] = {
    "Wheel": "{end} {side} wheel",
    "Door": "{end} {side} door",
    "Mirror": "{side} mirror",
    "Headlight": "front {side} headlight",
    "Rear light": "rear {side} light",
    "Bumper": "{end} bumper",
    "Fender": "front {side} fender",
    "Quarter panel": "rear {side} quarter panel",
    "Rocker panel": "{side} rocker panel",
    "Window": "{end} {side} window",
    "License plate": "{end} license plate",
}

CHECKPOINTS = {
    "small": "cropsmallEx03/dino_weight.pt",
    "base": "cropbaseEx03/dino_weight.pt",
    "large": "croplargeEX2/dino_weight.pt",
}
BACKBONES = {
    "small": "facebook/dinov2-small",
    "base": "facebook/dinov2-base",
    "large": "facebook/dinov2-large",
}
REPOSITORY = "Viglong/Orient-Anything"

# The checkpoints were saved with an older transformers, whose DINOv2 attention
# layers had other names
RENAMES = {
    ".attention.attention.query.": ".attention.q_proj.",
    ".attention.attention.key.": ".attention.k_proj.",
    ".attention.attention.value.": ".attention.v_proj.",
    ".attention.output.dense.": ".attention.o_proj.",
}


@dataclass(frozen=True)
class Orientation:
    azimuth: float
    elevation: float
    confidence: float


def image_axes(azimuth: float, elevation: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Which way the car's nose (+x) and its left (+y) point in the image.

    Returns two 2D vectors in image coordinates (x right, y down). Their length
    is the foreshortening: a nose pointing at the camera projects to almost
    nothing.
    """
    a, e = np.radians(azimuth), np.radians(elevation)
    to_camera = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    right = np.cross(-to_camera, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right) or 1.0
    up = np.cross(right, -to_camera)

    def project(v):
        return np.array([v @ right, -(v @ up)])

    return project(np.array([1.0, 0.0, 0.0])), project(np.array([0.0, 1.0, 0.0]))


def visible(azimuth: float) -> tuple[set[str], set[str]]:
    """Sides and ends of the car the camera can see."""
    s, c = np.sin(np.radians(azimuth)), np.cos(np.radians(azimuth))
    limit = np.sin(np.radians(BOTH_VISIBLE))
    sides = {"left"} if s > limit else {"right"} if s < -limit else {"left", "right"}
    ends = {"front"} if c > limit else {"rear"} if c < -limit else {"front", "rear"}
    return sides, ends


@dataclass(frozen=True)
class Silhouette:
    """Pixels of the subject vehicle's mask, the reference for a part's position."""

    points: np.ndarray  # (n, 2) image coordinates, subsampled

    @classmethod
    def of(cls, frame: Frame, limit: int = 5000) -> "Silhouette | None":
        if frame.mask is None or not frame.mask.any():
            return None
        ys, xs = np.nonzero(frame.mask)
        step = max(1, len(xs) // limit)
        return cls(np.column_stack([xs[::step], ys[::step]]).astype(float))


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-6 else None


def _side_by_position(centre, silhouette, nose, left, near_end, on_end_face):
    """Left or right from where the part lies across the car.

    The reference is the middle of the face the part is on: for a lamp, the band
    of the silhouette nearest the camera-facing end, not the whole car, whose
    visible flank pulls its centre sideways. In a steep view the band takes in
    part of the flank as well, so :func:`place_parts` first settles lamps
    among themselves, leaving the band to decide only what that cannot.
    """
    across = _unit(left)
    if across is None:
        return None
    points = silhouette.points
    along = _unit(nose)
    # Nearly head-on (nose shorter than 0.3, within ~17° of the front or rear at
    # eye level) the end face is most of the silhouette, so all of it is the
    # reference
    if on_end_face and along is not None and np.linalg.norm(nose) > 0.3:
        position = points @ along
        if near_end == "front":
            points = points[position >= np.quantile(position, 0.8)]
        else:
            points = points[position <= np.quantile(position, 0.2)]
    return "left" if np.asarray(centre) @ across > np.median(points @ across) else "right"


def _end_by_position(centre, silhouette, nose):
    """Front or rear from where the part lies along the car: against the midpoint
    between nose and tail, which the near end face does not drag towards itself
    the way it drags the silhouette's centre."""
    along = _unit(nose)
    if along is None:
        return None
    position = silhouette.points @ along
    middle = (np.quantile(position, 0.02) + np.quantile(position, 0.98)) / 2
    return "front" if np.asarray(centre) @ along > middle else "rear"


def place(
    centre,
    silhouette: Silhouette | None,
    orientation: Orientation,
    kind: str,
    side: str | None = None,
    end: str | None = None,
) -> tuple[str | None, str | None, bool]:
    """Side and end of one part; what its label says is kept, the rest filled in.

    Which face of the car a part sits on decides what the orientation alone
    settles. From a front-left view the whole left flank is in view, so a left
    wheel may be the front or the rear one, and the whole front face, so a
    headlight may be the left or the right one. Whatever is left open, the
    part's position against the subject's silhouette decides; without a
    silhouette (a close-up, no vehicle framed) it stays unknown.

    Parameters
    ----------
    centre : sequence of float
        The part's centre, in the silhouette's image pixels.
    silhouette : Silhouette or None
        The subject vehicle's mask.
    orientation : Orientation
        Which way the car faces.
    kind : str
        Kind of part; see ``FACE``.
    side, end : str or None
        What the part's label already says.

    Returns
    -------
    tuple[str or None, str or None, bool]
        Side, end (``None`` where neither label nor orientation settles it),
        and whether the label contradicts the orientation (it names a flank or
        an end turned away from the camera).
    """
    nose, left = image_axes(orientation.azimuth, orientation.elevation)
    a = np.radians(orientation.azimuth)
    limit = np.sin(np.radians(BOTH_VISIBLE))
    near_side = "left" if np.sin(a) > 0 else "right"
    near_end = "front" if np.cos(a) > 0 else "rear"
    flank_view = abs(np.sin(a)) > limit  # one flank clearly turned to the camera
    end_view = abs(np.cos(a)) > limit  # one end clearly turned to the camera

    if FACE.get(kind) == "end":
        # Lights, bumpers: both corners show while their end faces the camera
        known_side = near_side if not end_view else None
        known_end = near_end if end_view else None
    else:
        # Wheels, doors, mirrors: both ends of the flank show while it faces the camera
        known_side = near_side if flank_view else None
        known_end = near_end if not flank_view else None

    conflict = (side is not None and known_side is not None and side != known_side) or (
        end is not None and known_end is not None and end != known_end
    )
    on_end_face = FACE.get(kind) == "end"
    if side is None:
        side = known_side
        if side is None and silhouette is not None:
            side = _side_by_position(centre, silhouette, nose, left, near_end, on_end_face)
    if end is None:
        end = known_end
        if end is None and silhouette is not None:
            end = _end_by_position(centre, silhouette, nose)
    return side, end, conflict


@dataclass(frozen=True)
class Part:
    """One detected part as :func:`place_parts` needs it."""

    centre: tuple[float, float]
    kind: str
    side: str | None = None
    end: str | None = None
    # Width and height of its box, for telling two lamps from two units of one
    size: tuple[float, float] | None = None


def place_parts(
    parts: list[Part], silhouette: Silhouette | None, orientation: Orientation
) -> list[tuple[str | None, str | None, bool]]:
    """:func:`place` for all parts of one photo, settling flank ends among them.

    Front or rear along a flank is where a single part's position is least
    reliable: perspective enlarges the near end of the car and shifts the
    silhouette's midpoint. The photo itself has better references:

    * two parts of a kind on the same flank (two wheels): the one further
      towards the nose is the front one;
    * parts whose labels say front or rear (bumpers, lights, glass, labelled
      doors): a lone part is compared with the midpoint between them.

    Only without either does the silhouette's midpoint decide. Left or right
    across an end face is settled among the photo's lamps the same way (see
    :func:`_settle_lamps`), where a silhouette lets a position decide.
    """
    nose, left = image_axes(orientation.azimuth, orientation.elevation)
    along = _unit(nose)
    results = []
    for part in parts:
        side, end, conflict = place(
            part.centre, silhouette, orientation, part.kind, part.side, part.end
        )
        open_end = part.end is None and place(part.centre, None, orientation, part.kind)[1] is None
        if open_end and FACE.get(part.kind) == "flank":
            end = None  # settled below, among the photo's parts
        results.append([side, end, conflict])
    if silhouette is not None:
        _settle_lamps(parts, results, orientation, left)
    if along is None:
        return [tuple(r) for r in results]

    def position(part: Part) -> float:
        return float(np.asarray(part.centre, dtype=float) @ along)

    fronts = [position(p) for p in parts if p.end == "front"]
    rears = [position(p) for p in parts if p.end == "rear"]
    if fronts and rears:
        reference = (np.mean(fronts) + np.mean(rears)) / 2
    elif silhouette is not None:
        reach = silhouette.points @ along
        reference = (np.quantile(reach, 0.02) + np.quantile(reach, 0.98)) / 2
    else:
        reference = None

    groups: dict[tuple[str, str | None], list[int]] = {}
    for index, (part, result) in enumerate(zip(parts, results)):
        if result[1] is None and FACE.get(part.kind) == "flank":
            groups.setdefault((part.kind, result[0]), []).append(index)
    for members in groups.values():
        ordered = sorted(members, key=lambda i: position(parts[i]))
        if len(ordered) >= 2:
            results[ordered[-1]][1] = "front"
            results[ordered[0]][1] = "rear"
            ordered = ordered[1:-1]
        for index in ordered:
            if reference is not None:
                results[index][1] = "front" if position(parts[index]) > reference else "rear"
    return [tuple(r) for r in results]


def _settle_lamps(
    parts: list[Part], results: list[list], orientation: Orientation, left: np.ndarray
) -> None:
    """Left or right of lamps whose side only their position across an end face tells.

    The silhouette's band at the near end takes in part of the flank in a
    steep view, so the lamps are compared with each other first: where a gap
    across the car separates them, those on either side of it are the left
    and the right lamps. Seen well off the end without such a gap, the lamps
    are the near one, the far one being behind the corner. That takes two
    lamps joined by a light bar for one lamp of three units too, which the
    boxes cannot tell apart; the damage summary then counts the far one as
    unsure, so no lamp is priced twice. Only otherwise does the band decide,
    as it does for a lamp without a box size.
    """
    across = _unit(left)
    if across is None:
        return
    a = np.radians(orientation.azimuth)
    near_side = "left" if np.sin(a) > 0 else "right"
    steep = abs(np.cos(a)) < np.cos(np.radians(LONE_LAMP_NEAR))
    lamps: dict[str, list[int]] = {}
    for index, part in enumerate(parts):
        by_position = (
            FACE.get(part.kind) == "end"
            and "side" in PLACED_BY.get(part.kind, ())
            and part.side is None
            and place(part.centre, None, orientation, part.kind)[0] is None
        )
        if by_position:
            lamps.setdefault(part.kind, []).append(index)
    for members in lamps.values():
        if any(parts[i].size is None for i in members):
            continue
        spans = []
        for i in members:
            middle = float(np.asarray(parts[i].centre, dtype=float) @ across)
            w, h = parts[i].size
            half = (abs(w * across[0]) + abs(h * across[1])) / 2
            spans.append((middle - half, middle + half, i))
        spans.sort()
        # A gap is measured from the furthest any earlier lamp reaches, so a box
        # holding two units does not open a gap between them
        split, widest_gap, reach = None, 0.0, spans[0][1]
        for (low_a, high_a, _), (low_b, high_b, _) in zip(spans, spans[1:]):
            gap = low_b - reach
            narrower = min(high_a - low_a, high_b - low_b)
            if gap > max(1.0, LAMPS_APART * narrower) and gap > widest_gap:
                widest_gap, split = gap, (reach + low_b) / 2
            reach = max(reach, high_b)
        if split is not None:
            for low, high, i in spans:
                results[i][0] = "left" if (low + high) / 2 > split else "right"
        elif steep:
            for _, _, i in spans:
                results[i][0] = near_side


def part_name(kind: str, side: str | None, end: str | None) -> str | None:
    """ "front left wheel" for a kind placed by side and end; ``None`` while either is unknown."""
    needs = PLACED_BY.get(kind)
    if needs is None:
        return None
    values = {"side": side, "end": end}
    if any(values[key] is None for key in needs):
        return None
    return NAMES[kind].format(**values)


def object_image(frame: Frame) -> np.ndarray:
    """The subject vehicle as Orient Anything expects it: alone on white, square, RGB.

    Without a subject mask the whole frame is used as it is.
    """
    rgb = np.ascontiguousarray(frame.image[:, :, ::-1])
    if frame.mask is None or not frame.mask.any():
        return rgb
    ys, xs = np.nonzero(frame.mask)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = rgb[y1:y2, x1:x2].copy()
    crop[~frame.mask[y1:y2, x1:x2]] = 255
    # The subject fills 85% of the square, as in the authors' preprocessing
    side = int(max(crop.shape[:2]) / 0.85)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    top, left = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return canvas


def car_centre(frame: Frame) -> tuple[float, float]:
    """Centre of the subject's mask in frame pixels, or of the frame without one.

    Only the anchor of the drawn orientation arrow; parts are placed against the
    :class:`Silhouette`.
    """
    if frame.mask is None or not frame.mask.any():
        height, width = frame.image.shape[:2]
        return width / 2, height / 2
    ys, xs = np.nonzero(frame.mask)
    return float(xs.mean()), float(ys.mean())


class OrientationModel:
    """Orient Anything, loaded from local files only.

    Parameters
    ----------
    directory : str or Path
        Folder written by :func:`download`: ``<size>.pt`` and the backbone's
        configuration in ``<size>/``.
    size : str
        ``small``, ``base`` or ``large``.
    device : str or None
        Torch device; the GPU when there is one.
    """

    def __init__(
        self, directory: str | Path, size: str = "base", device: str | None = None
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, Dinov2Config, Dinov2Model

        directory = Path(directory)
        weights = directory / f"{size}.pt"
        if not weights.is_file():
            raise FileNotFoundError(
                f"Orientation weights not found at {weights}. "
                "Run: python -m src.vision.orientation download"
            )
        state = torch.load(weights, map_location="cpu", weights_only=True)
        for old, new in RENAMES.items():
            state = {key.replace(old, new): value for key, value in state.items()}

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        backbone = Dinov2Model(Dinov2Config.from_pretrained(directory / size))
        out_dim = state["down_sampler.net2.0.weight"].shape[0]
        self.model = _Network(backbone, out_dim)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(directory / size)

    def estimate(self, image: np.ndarray) -> Orientation:
        """Orientation of the single object in an RGB image."""
        torch = self._torch
        with torch.no_grad():
            pixels = self.processor(images=[image], return_tensors="pt")["pixel_values"].to(
                self.device
            )
            out = self.model(pixels)[0]
        return Orientation(
            azimuth=float(out[:360].argmax()),
            elevation=float(out[360:540].argmax()) - 90.0,
            confidence=float(out[-2:].softmax(-1)[0]),
        )


def _Network(backbone, out_dim: int):
    """DINOv2 plus the two-layer head, with the parameter names of the checkpoints."""
    from torch import nn

    class Head(nn.Module):
        def __init__(self, in_dim: int, out_dim: int) -> None:
            super().__init__()
            self.net1 = nn.Sequential(
                nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim), nn.ReLU()
            )
            self.net2 = nn.Sequential(nn.Linear(out_dim, out_dim), nn.BatchNorm1d(out_dim))

        def forward(self, x):
            return self.net2(self.net1(x))

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dinov2 = backbone
            self.down_sampler = Head(backbone.config.hidden_size, out_dim)

        def forward(self, pixels):
            return self.down_sampler(self.dinov2(pixel_values=pixels).last_hidden_state[:, 0, :])

    return Network()


def download(directory: str | Path, size: str = "base") -> Path:
    """Fetch a checkpoint and its backbone configuration into ``directory``."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, Dinov2Config

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # The download cache stays in the same folder, so a second call is free
    cached = Path(hf_hub_download(REPOSITORY, CHECKPOINTS[size], cache_dir=directory))
    target = directory / f"{size}.pt"
    target.unlink(missing_ok=True)
    try:
        os.link(cached.resolve(), target)  # the same bytes, not a second copy
    except OSError:
        shutil.copyfile(cached, target)
    Dinov2Config.from_pretrained(BACKBONES[size], cache_dir=directory).save_pretrained(
        directory / size
    )
    AutoImageProcessor.from_pretrained(BACKBONES[size], cache_dir=directory).save_pretrained(
        directory / size
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Orient Anything weights")
    parser.add_argument("command", choices=["download"])
    parser.add_argument("--size", choices=sorted(CHECKPOINTS), default="base")
    parser.add_argument("--to", default="models/pretrained/orient-anything")
    arguments = parser.parse_args()
    print(download(arguments.to, arguments.size))
