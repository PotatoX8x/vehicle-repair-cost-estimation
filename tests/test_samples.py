"""The sample lots in data/samples must stay importable by the UI and accepted
by the API, so a demo never starts with a validation error."""

import json
from pathlib import Path

import pytest

from src.api.uploads import inspect_image
from src.domain.lot import LotInput

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
MANIFESTS = sorted(SAMPLES.glob("*/lot.json"))

# Same limits as settings.yaml (api.max_upload_mb, api.max_photos, api.max_megapixels)
MAX_BYTES = 10 * 1024 * 1024
MAX_PHOTOS = 30
MAX_MEGAPIXELS = 50


def test_there_is_at_least_one_sample():
    assert MANIFESTS, f"no */lot.json under {SAMPLES}"


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda p: p.parent.name)
def test_sample_matches_the_lot_package_format(manifest: Path):
    doc = json.loads(manifest.read_text(encoding="utf-8"))

    assert doc["format"] == "vrce-lot"
    assert doc["version"] == 1
    LotInput.model_validate(doc["lot"])

    photos = doc["photos"]
    assert 1 <= len(photos) <= MAX_PHOTOS
    names = [entry["file"] for entry in photos]
    assert len(set(names)) == len(names), "photo listed twice"
    for name in names:
        path = manifest.parent / name
        assert path.is_file(), f"{name} is listed but missing"
        data = path.read_bytes()
        assert len(data) <= MAX_BYTES
        inspect_image(data, MAX_MEGAPIXELS)
