"""Getting a dataset's files onto disk: download an archive, or use a local folder or archive.

Supported ``source.kind`` values:

- ``url``: download the archive into the downloads folder (kept, so a rerun
  does not download again) and extract it;
- ``path``: a local directory, used in place, or a local archive, extracted;
- ``roboflow``: a dataset version exported by Roboflow (``project:
  workspace/project``, ``version``, ``export``, default ``yolov8``), fetched
  with the API key from ``api_key`` and kept like a ``url`` archive.

``source.root`` then points at the folder inside that holds the data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import ssl
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from src.training.config import DatasetSpec, Paths
from src.training.errors import TrainingError

logger = logging.getLogger(__name__)

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz")
CHUNK = 1 << 20


def _ssl_context() -> ssl.SSLContext:
    # Python's own CA store is incomplete on some Windows installs; certifi
    # (installed with requests/ultralytics) is the reliable one when present
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_sha256(path: Path, expected: str | None) -> None:
    if expected and sha256_of(path).lower() != expected.lower():
        raise TrainingError(
            f"{path} does not match the sha256 in training.yaml; delete it and retry."
        )


def download(url: str, target: Path, label: str | None = None) -> Path:
    """Download ``url`` to ``target`` through a temporary file, logging progress.

    ``label`` names the download in logs and errors instead of the URL, for
    URLs that carry credentials.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "vrce-training"})
    label = label or url
    logger.info("Downloading %s", label)
    try:
        with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
            total = int(response.headers.get("Content-Length") or 0)
            done, next_report = 0, 0.1
            with partial.open("wb") as handle:
                for chunk in iter(lambda: response.read(CHUNK), b""):
                    handle.write(chunk)
                    done += len(chunk)
                    if total and done / total >= next_report:
                        logger.info(
                            "  %3d%%  %d / %d MB", done * 100 // total, done >> 20, total >> 20
                        )
                        next_report += 0.1
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise TrainingError(f"Download of {label} failed: {exc}") from exc
    partial.replace(target)
    return target


ROBOFLOW_API = "https://api.roboflow.com"


def roboflow_export_link(location: str, export: str, api_key: str | None, dataset: str) -> str:
    """The download link of a Roboflow dataset export.

    Errors never include the request URL, which carries the API key.
    """
    if not api_key:
        raise TrainingError(
            f"Dataset '{dataset}' comes from Roboflow and needs an API key: set "
            "ROBOFLOW_API_KEY in .env (Roboflow > Settings > API keys)."
        )
    url = f"{ROBOFLOW_API}/{location}/{export}?api_key={api_key}"
    try:
        with urllib.request.urlopen(url, timeout=60, context=_ssl_context()) as response:
            reply = json.load(response)
    except OSError as exc:
        reason = getattr(exc, "code", None) or type(exc).__name__
        raise TrainingError(f"Roboflow refused the export of {location} ({reason}).") from None
    link = (reply.get("export") or {}).get("link")
    if not link:
        raise TrainingError(
            f"Roboflow has no {export} export of {location} ready yet; try again in a minute."
        )
    return link


def is_archive(path: Path) -> bool:
    return path.is_file() and path.name.lower().endswith(ARCHIVE_SUFFIXES)


def extract(archive: Path, target: Path) -> None:
    """Extract into ``target``, refusing entries that would land outside it."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    base = target.resolve()
    logger.info("Extracting %s -> %s", archive, target)
    if archive.name.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.namelist():
                if not (base / member).resolve().is_relative_to(base):
                    raise TrainingError(f"{archive} has an entry outside its folder: {member}")
            bundle.extractall(target)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(target, filter="data")


def fetch(spec: DatasetSpec, paths: Paths, *, force: bool = False) -> Path:
    """The folder holding the dataset's files, downloading or extracting as needed."""
    source = spec.source
    raw_dir = paths.raw_dir(spec.name)
    marker = raw_dir / ".complete"

    if source.kind == "url":
        name = Path(urlparse(source.location).path).name or f"{spec.name}.zip"
        archive = paths.downloads / name
        # The archive is kept and never re-downloaded: --force re-extracts and re-converts it
        if not archive.is_file():
            download(source.location, archive)
        _check_sha256(archive, source.sha256)
    elif source.kind == "roboflow":
        name = f"{source.location.replace('/', '-')}-{source.export}.zip"
        archive = paths.downloads / name
        if not archive.is_file():
            link = roboflow_export_link(source.location, source.export, source.api_key, spec.name)
            download(link, archive, label=f"roboflow:{source.location} ({source.export})")
        _check_sha256(archive, source.sha256)
    elif source.kind == "path":
        location = Path(source.location)
        if location.is_dir():
            return _root(location, source.root, spec.name)
        if not is_archive(location):
            raise TrainingError(
                f"Dataset '{spec.name}': {location} is neither a folder nor an archive "
                f"({', '.join(ARCHIVE_SUFFIXES)}). Put the data there or change 'source.path'."
            )
        archive = location
        _check_sha256(archive, source.sha256)
    else:
        raise TrainingError(
            f"Dataset '{spec.name}': unknown source kind '{source.kind}' (url, path, roboflow)."
        )

    if force or not marker.is_file():
        extract(archive, raw_dir)
        marker.write_text(str(archive), encoding="utf-8")
    return _root(raw_dir, source.root, spec.name)


def _root(base: Path, root: str, dataset: str) -> Path:
    path = base / root if root else base
    if not path.is_dir():
        listing = ", ".join(sorted(p.name for p in base.iterdir() if p.name != ".complete"))
        raise TrainingError(
            f"Dataset '{dataset}': {path} does not exist; {base} holds: {listing or 'nothing'}. "
            "Fix 'source.root' in training.yaml."
        )
    return path
