RGB = tuple[int, int, int]

# Applied to classes the model emits but the configuration does not describe
DEFAULT_COLOR: RGB = (255, 255, 255)
UNKNOWN_LABEL = "Unknown"

# Mask pixels above this value are treated as belonging to the object
MASK_THRESHOLD = 0.5

# Contour simplification tolerance, as a fraction of the contour perimeter.
# Keeps outline payloads small without visibly changing their shape
POLYGON_TOLERANCE = 0.002
