"""Fitting a 3D vehicle template to detected part positions.

An opt-in second pass over a segmentation result. A coarse parametric car is
rotated and every body style tried until the projected landmarks best explain
where the parts were detected; the winning pose then *names* each detection --
"rear left wheel" rather than "a wheel on the left flank" -- and yields a
wireframe that can be drawn back over the photo.

The naming is the point, and so is being able to check it: the fit comes from a
rigid body with a known layout, so projecting that body back over the photograph
shows immediately whether the pose is right.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.vision.constants import (
    CLASS_WEIGHT,
    COARSE_PITCH,
    COARSE_YAW,
    DEFAULT_CLASS_WEIGHT,
    GOOD_FIT,
    MIN_DETECTIONS,
    MIN_MATCHES,
    MISS_PENALTY,
    PITCH_LIMITS,
    REFINE_ROLL,
    VISIBLE_MARGIN,
)
from src.vision.templates import TEMPLATES, Template

logger = logging.getLogger(__name__)

# Cost marking an assignment the class constraint forbids
_FORBIDDEN = 1e3


@dataclass
class PoseFit:
    """The best pose found for one image.

    Attributes
    ----------
    template : Template
        The body style that won.
    yaw, pitch, roll : float
        Camera position in degrees. Yaw orbits the car -- 0 faces the nose, 90
        stands at the car's left flank, 180 behind it. Pitch is elevation above
        the ground, roll the rotation of the image plane.
    score : float
        Fit cost, lower being better. Charges every detection the pose failed to
        account for, so it cannot be lowered by explaining less.
    assignment : dict[int, int]
        Detection index to landmark index into ``template``.
    per_shape : dict[str, float]
        Best score for each body style tried, so a caller can see how close the
        runners-up came.
    """

    template: Template
    yaw: float
    pitch: float
    roll: float
    score: float
    assignment: dict[int, int]
    per_shape: dict[str, float] = field(default_factory=dict)

    @property
    def shape(self) -> str:
        """Name of the winning body style."""
        return self.template.name

    @property
    def trusted(self) -> bool:
        """Whether the parts lie enough like a car to believe the pose."""
        return self.score <= GOOD_FIT

    @property
    def margin(self) -> float:
        """How much the winner beat the runner-up body style by.

        Near zero means the styles were indistinguishable from these parts, and
        the reported shape should be read as "a car" rather than believed.
        """
        others = sorted(value for name, value in self.per_shape.items()
                        if name != self.shape)
        return (others[0] - self.score) if others else 0.0

    def landmark(self, index: int) -> str | None:
        """Name of the landmark a detection matched, or ``None`` if unmatched."""
        matched = self.assignment.get(index)
        return self.template.names[matched] if matched is not None else None

    def side_of(self, index: int) -> str | None:
        """Vehicle side of the landmark a detection matched."""
        matched = self.assignment.get(index)
        return self.template.sides[matched] if matched is not None else None

    def end_of(self, index: int) -> str | None:
        """Vehicle end of the landmark a detection matched."""
        matched = self.assignment.get(index)
        return self.template.ends[matched] if matched is not None else None


def camera_basis(yaw: float, pitch: float, roll: float = 0.0):
    """Orthonormal image basis for a camera orbiting the origin.

    Parameters
    ----------
    yaw, pitch, roll : float
        Degrees. See :class:`PoseFit` for the conventions.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(to_camera, right, up)`` unit vectors in the car's frame.
    """
    a, e, r = np.radians([yaw, pitch, roll])
    to_camera = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(world_up, to_camera)
    norm = np.linalg.norm(right)
    # Looking straight down leaves "right" undefined; any choice will do
    right = np.array([0.0, 1.0, 0.0]) if norm < 1e-8 else right / norm
    up = np.cross(to_camera, right)

    cos_r, sin_r = np.cos(r), np.sin(r)
    return to_camera, cos_r * right + sin_r * up, cos_r * up - sin_r * right


def project(xyz: np.ndarray, yaw: float, pitch: float, roll: float = 0.0):
    """Project car-frame points orthographically.

    Orthographic is enough because the fit reads the arrangement of parts, not
    lens geometry, and it keeps the pose scan cheap.

    Parameters
    ----------
    xyz : np.ndarray
        Points in the car's frame, shape ``(n, 3)``.
    yaw, pitch, roll : float
        The pose, in degrees.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Image-like coordinates ``(n, 2)`` with u right and v downward, and depth
        increasing towards the camera.
    """
    to_camera, right, up = camera_basis(yaw, pitch, roll)
    points = np.asarray(xyz, dtype=float)
    return np.column_stack([points @ right, -(points @ up)]), points @ to_camera


def visible(template: Template, to_camera: np.ndarray,
            margin: float = VISIBLE_MARGIN) -> np.ndarray:
    """Indices of landmarks whose outward normal faces the camera.

    You cannot see the far-side wheels, and pretending otherwise is what lets a
    fit explain a rear view as a front one.
    """
    return np.flatnonzero(template.normals @ to_camera > margin)


def _normalise(points: np.ndarray) -> np.ndarray:
    """Centre on the mean and scale to unit RMS, so shapes compare free of scale.

    Deliberately *not* solved as free parameters. Letting scale and translation
    float lowers the fit score and makes the answer worse, because the constraint
    that the parts' centroid and spread coincide with the model's carries real
    information -- the detections are of that car and nothing else.
    """
    centred = points - points.mean(axis=0)
    scale = np.sqrt((centred ** 2).sum(axis=1).mean())
    return centred / (scale or 1.0)


def _pose_score(target, weights, allowed, template, yaw, pitch, roll=0.0):
    """Score one pose of one template against the detected part positions.

    Parameters
    ----------
    target : np.ndarray
        Detected centres, already normalised, shape ``(n, 2)``.
    weights : np.ndarray
        Per-detection class weight, shape ``(n,)``.
    allowed : np.ndarray
        Boolean ``(n, len(template))``: may detection *i* match landmark *j*.
    template : Template
        The body style being tried.
    yaw, pitch, roll : float
        The candidate pose, in degrees.

    Returns
    -------
    tuple[float, dict[int, int]]
        The score and the detection-to-landmark assignment.
    """
    to_camera, right, up = camera_basis(yaw, pitch, roll)
    keep = visible(template, to_camera)
    if len(keep) < MIN_MATCHES:
        return np.inf, {}

    model = _normalise(np.column_stack([template.xyz[keep] @ right,
                                        -(template.xyz[keep] @ up)]))
    distance = np.linalg.norm(target[:, None, :] - model[None, :, :], axis=2)
    cost = np.where(allowed[:, keep], distance * weights[:, None], _FORBIDDEN)

    rows, columns = linear_sum_assignment(cost)
    matched = [(r, c) for r, c in zip(rows, columns) if cost[r, c] < _FORBIDDEN]
    if len(matched) < MIN_MATCHES:
        return np.inf, {}

    explained = sum(weights[r] for r, _ in matched)
    total = weights.sum()
    score = (sum(cost[r, c] for r, c in matched)
             + MISS_PENALTY * (total - explained)) / total
    return float(score), {int(r): int(keep[c]) for r, c in matched}


def _allowed(template: Template, classes, sides, ends) -> np.ndarray:
    """Which landmark each detection may be matched to.

    The class must agree. A side or end the detector already knows must agree
    too, except against a landmark that has none: a coupe's only door has no
    end, and a ``front_left_door`` is still that door.
    """
    def fits(known, landmark):
        return known is None or landmark is None or known == landmark

    return np.array([
        [template.classes[j] == cls
         and fits(side, template.sides[j])
         and fits(end, template.ends[j])
         for j in range(len(template))]
        for cls, side, end in zip(classes, sides, ends)
    ], dtype=bool)


def fit(classes, centres, templates=None, refine: bool = True,
        sides=None, ends=None) -> PoseFit | None:
    """Fit every body style to detected part positions, keeping the best.

    Parameters
    ----------
    classes : Sequence[str]
        Template class per detection ("Headlight").
    centres : np.ndarray
        Detected part centres, normalised to 0-1 across the image, shape
        ``(n, 2)``.
    templates : dict[str, Template] or None
        Body styles to try. Defaults to all of them.
    refine : bool
        Whether to run the local refinement pass that recovers roll and
        fractional yaw and pitch.
    sides, ends : Sequence[str | None] or None
        Side (``left``/``right``) and end (``front``/``rear``) per detection
        when the detector already knows them, ``None`` where it does not.
        They restrict which landmarks a detection can match, which rules out
        the mirror-image and back-to-front poses a generic part set allows.

    Returns
    -------
    PoseFit or None
        ``None`` when there are too few detections to constrain a pose, or when
        no pose could match the minimum number of parts.
    """
    centres = np.asarray(centres, dtype=float)
    if len(centres) < MIN_DETECTIONS:
        logger.debug("Too few detections to fit a pose: %d", len(centres))
        return None

    templates = templates or TEMPLATES
    target = _normalise(centres)
    weights = np.array([CLASS_WEIGHT.get(cls, DEFAULT_CLASS_WEIGHT) for cls in classes])

    winner: PoseFit | None = None
    per_shape: dict[str, float] = {}

    sides = list(sides) if sides is not None else [None] * len(classes)
    ends = list(ends) if ends is not None else [None] * len(classes)

    for template in templates.values():
        allowed = _allowed(template, classes, sides, ends)

        best = (np.inf, 0.0, 0.0, 0.0, {})
        for yaw in COARSE_YAW:
            for pitch in COARSE_PITCH:
                score, assignment = _pose_score(target, weights, allowed,
                                                template, yaw, pitch)
                if score < best[0]:
                    best = (score, float(yaw), float(pitch), 0.0, assignment)

        if refine and np.isfinite(best[0]):
            _, yaw0, pitch0, _, _ = best
            pitch_lo = max(pitch0 - 6, PITCH_LIMITS[0])
            pitch_hi = min(pitch0 + 6, PITCH_LIMITS[1])
            for yaw in np.arange(yaw0 - 5, yaw0 + 5.1, 2.5):
                for pitch in np.arange(pitch_lo, pitch_hi + 0.1, 3.0):
                    for roll in REFINE_ROLL:
                        score, assignment = _pose_score(target, weights, allowed,
                                                        template, yaw, pitch, roll)
                        if score < best[0]:
                            best = (score, float(yaw % 360), float(pitch),
                                    float(roll), assignment)

        score, yaw, pitch, roll, assignment = best
        per_shape[template.name] = score
        if winner is None or score < winner.score:
            winner = PoseFit(template, yaw, pitch, roll, score, assignment)

    if winner is None or not np.isfinite(winner.score):
        logger.debug("No pose matched at least %d parts", MIN_MATCHES)
        return None

    winner.per_shape = {name: value for name, value in per_shape.items()
                        if np.isfinite(value)}
    logger.debug("Fitted %s at yaw %.0f pitch %.0f roll %.0f, score %.3f",
                 winner.shape, winner.yaw, winner.pitch, winner.roll, winner.score)
    return winner


def place(fit_result: PoseFit, boxes: np.ndarray):
    """Build a function mapping car-frame points into image pixels.

    Scale comes from the **extent** of the detected boxes against the extent of
    the projected body, and translation from the matched pairs. Taking scale
    from the spread of the matched landmarks instead is ill-conditioned: a
    rear-on view matches rear glass, trunk and rear bumper, all three on the
    centreline and nearly collinear in the image, so their spread is almost zero
    in one direction and the implied scale explodes.

    Parameters
    ----------
    fit_result : PoseFit
        The fitted pose.
    boxes : np.ndarray
        Detection boxes as ``[x1, y1, x2, y2]`` in image pixels, shape
        ``(n, 4)``.

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        Maps ``(m, 3)`` car-frame points to ``(m, 2)`` pixel coordinates.
    """
    boxes = np.asarray(boxes, dtype=float)
    car_span = float(np.linalg.norm(boxes[:, 2:].max(axis=0) - boxes[:, :2].min(axis=0)))

    body, _ = project(fit_result.template.vertices,
                      fit_result.yaw, fit_result.pitch, fit_result.roll)
    body_span = float(np.linalg.norm(body.max(axis=0) - body.min(axis=0))) or 1.0
    scale = car_span / body_span

    model, _ = project(fit_result.template.xyz,
                       fit_result.yaw, fit_result.pitch, fit_result.roll)
    centres = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2,
                               (boxes[:, 1] + boxes[:, 3]) / 2])
    pairs = list(fit_result.assignment.items())
    source_centre = model[[j for _, j in pairs]].mean(axis=0)
    target_centre = centres[[i for i, _ in pairs]].mean(axis=0)
    offset = target_centre - scale * source_centre

    def to_pixels(points_xyz: np.ndarray) -> np.ndarray:
        xy, _ = project(points_xyz, fit_result.yaw, fit_result.pitch, fit_result.roll)
        return xy * scale + offset

    return to_pixels


def wireframe_segments(fit_result: PoseFit, boxes: np.ndarray) -> list[list[list[float]]]:
    """Project the fitted body shell into image-space line segments.

    Parameters
    ----------
    fit_result : PoseFit
        The fitted pose.
    boxes : np.ndarray
        Detection boxes, as for :func:`place`.

    Returns
    -------
    list[list[list[float]]]
        One ``[[x1, y1], [x2, y2]]`` per edge, in pixels, rounded to a tenth.
    """
    to_pixels = place(fit_result, boxes)
    pixels = to_pixels(fit_result.template.vertices)
    return [[[round(float(pixels[i, 0]), 1), round(float(pixels[i, 1]), 1)],
             [round(float(pixels[j, 0]), 1), round(float(pixels[j, 1]), 1)]]
            for i, j in fit_result.template.edges]
