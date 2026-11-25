"""Roboflow as a dataset source: configuration, the key, and fetching."""

import io
import json
import zipfile

import pytest

from src.training import sources
from src.training.config import DatasetSpec, Paths
from src.training.errors import TrainingError

RAW = {
    "source": {
        "kind": "roboflow",
        "project": "some-workspace/some-project",
        "version": 2,
        "api_key": "secret-key-123",
    },
    "format": "yolo",
}


def spec(tmp_path, **source):
    raw = {**RAW, "source": {**RAW["source"], **source}}
    return DatasetSpec.from_config("panels", raw, tmp_path)


def test_a_roboflow_source_is_located_by_project_and_version(tmp_path):
    source = spec(tmp_path).source

    assert source.location == "some-workspace/some-project/2"
    assert source.export == "yolov8"


def test_the_api_key_never_shows_in_the_spec(tmp_path):
    assert "secret-key-123" not in repr(spec(tmp_path))


def test_a_roboflow_source_needs_a_version(tmp_path):
    raw = {**RAW, "source": {k: v for k, v in RAW["source"].items() if k != "version"}}

    with pytest.raises(TrainingError, match="version"):
        DatasetSpec.from_config("panels", raw, tmp_path)


def test_an_unknown_source_kind_lists_the_known_ones(tmp_path):
    with pytest.raises(TrainingError, match="url, path, roboflow"):
        spec(tmp_path, kind="ftp")


def test_a_missing_key_says_where_to_set_it():
    with pytest.raises(TrainingError, match="ROBOFLOW_API_KEY"):
        sources.roboflow_export_link("w/p/2", "yolov8", None, "panels")


def paths(tmp_path):
    return Paths(
        datasets=tmp_path / "datasets",
        downloads=tmp_path / "downloads",
        runs=tmp_path / "runs",
        models=tmp_path / "models",
        pretrained=tmp_path / "pretrained",
    )


def test_the_export_is_downloaded_once_and_extracted(tmp_path, monkeypatch):
    calls = []

    def fake_link(location, export, api_key, dataset):
        calls.append(("link", location, export, api_key))
        return "https://storage.example/export.zip"

    def fake_download(url, target, label=None):
        calls.append(("download", url, label))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("data.yaml", json.dumps({"names": ["a"]}))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(buffer.getvalue())
        return target

    monkeypatch.setattr(sources, "roboflow_export_link", fake_link)
    monkeypatch.setattr(sources, "download", fake_download)
    where = paths(tmp_path)

    root = sources.fetch(spec(tmp_path), where)
    sources.fetch(spec(tmp_path), where)

    assert (root / "data.yaml").is_file()
    assert [c[0] for c in calls] == ["link", "download"], "the archive is kept"
    assert "secret-key-123" not in calls[1][2], "the log label carries no key"
