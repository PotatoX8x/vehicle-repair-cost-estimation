RGB = tuple[int, int, int]

# Applied to classes the model emits but the configuration does not describe
DEFAULT_COLOR: RGB = (255, 255, 255)
UNKNOWN_LABEL = "Unknown"

# Mask pixels above this value are treated as belonging to the object
MASK_THRESHOLD = 0.5

# Contour simplification tolerance, as a fraction of the contour perimeter.
# Keeps outline payloads small without visibly changing their shape
POLYGON_TOLERANCE = 0.002

# What closes the back of a body style
TAIL_BOOT = "boot"
TAIL_HATCH = "hatch"
TAIL_BED = "bed"

# Points per wheel in the drawn wireframe
WHEEL_SEGMENTS = 14

# A landmark counts as visible when its outward normal, dotted with the
# direction to the camera, clears this. Zero would mean exactly edge-on
VISIBLE_MARGIN = 0.10

# What it costs to leave a detection unexplained, in units of the normalised
# part spread. Without this the search is actively drawn to poses that cull the
# evidence: hide the rear lights and the trunk, and four generic parts fit
# beautifully at 180 degrees from the truth
MISS_PENALTY = 0.6

# How much each class pins the pose down. Unique centreline parts are worth
# most. A Bumper is worth least: unless the model says front or rear, it is
# free to land at either end of the car
CLASS_WEIGHT: dict[str, float] = {
    "Windscreen": 1.6,
    "Rear glass": 1.6,
    "Hood": 1.4,
    "Trunk": 1.4,
    "Headlight": 1.2,
    "Rear light": 1.2,
    "Mirror": 1.0,
    "Wheel": 0.9,
    "Door": 0.7,
    "Bumper": 0.7,
}
DEFAULT_CLASS_WEIGHT = 1.0

# Pose search. Yaw is unconstrained; pitch is limited to the range photographs
# of cars are actually taken from, because a wider range lets the search explain
# an eye-level quarter view as head-on-and-tilted instead
COARSE_YAW = tuple(range(0, 360, 6))
COARSE_PITCH = (0.0, 7.0, 14.0, 22.0)
PITCH_LIMITS = (-4.0, 24.0)
REFINE_ROLL = (-12.0, -6.0, 0.0, 6.0, 12.0)

# Fewest detections that can constrain a pose, and fewest that must match
MIN_DETECTIONS = 3
MIN_MATCHES = 3

# Above this score the parts do not lie like a car and the pose is reported as
# untrusted. The 90th percentile of scores over the test split
GOOD_FIT = 0.39
