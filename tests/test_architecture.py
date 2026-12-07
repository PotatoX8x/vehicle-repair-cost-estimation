import subprocess
import sys

HEAVY = ("numpy", "cv2", "scipy", "torch", "ultralytics")


def test_api_does_not_import_ml_libraries():
    """The API image ships without NumPy, OpenCV or torch; keep it that way."""
    code = (
        "import sys, src.api.app, src.api.routers.assessments; "
        f"print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()

    assert out == "[]"


def test_the_advice_worker_does_not_import_ml_libraries():
    """It shares the worker image but should not pay for the vision models' memory."""
    code = (
        "import sys, src.container, src.pipeline.advice, src.retention; "
        f"print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()

    assert out == "[]"
