"""Validation of uploaded photos.

The type is taken from the decoded file, never from the client's
``Content-Type`` header or file extension.
"""

import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

# Pillow format name -> (content type, file extension)
ALLOWED_FORMATS = {
    "JPEG": ("image/jpeg", "jpg"),
    "PNG": ("image/png", "png"),
    "WEBP": ("image/webp", "webp"),
}


@dataclass(frozen=True)
class UploadLimits:
    """The ``api`` block's limits on one request, which the UI also enforces."""

    max_photos: int = 30
    max_upload_mb: int = 10
    max_megapixels: float = 50

    @classmethod
    def from_config(cls, config: dict) -> "UploadLimits":
        api = config.get("api", {})
        return cls(
            max_photos=int(api.get("max_photos", cls.max_photos)),
            max_upload_mb=int(api.get("max_upload_mb", cls.max_upload_mb)),
            max_megapixels=float(api.get("max_megapixels", cls.max_megapixels)),
        )

    @property
    def max_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@dataclass(frozen=True)
class InspectedImage:
    content_type: str
    extension: str
    width: int
    height: int


class UnsupportedImage(ValueError):
    """The file is not an image in an allowed format."""


class ImageTooLarge(ValueError):
    """The image has more pixels than allowed."""


def inspect_image(data: bytes, max_megapixels: float) -> InspectedImage:
    """Check that ``data`` is a JPEG, PNG or WebP and return its type and size.

    Raises
    ------
    UnsupportedImage
        Empty, undecodable, corrupt, or another format.
    ImageTooLarge
        More than ``max_megapixels`` million pixels.
    """
    if not data:
        raise UnsupportedImage("The file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format
            width, height = image.size
            if width * height > max_megapixels * 1_000_000:
                raise ImageTooLarge(
                    f"Image is {width}x{height}; the limit is {max_megapixels:g} megapixels."
                )
            image.verify()
    except ImageTooLarge:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise UnsupportedImage("The file is not a readable image.") from exc

    if image_format not in ALLOWED_FORMATS:
        raise UnsupportedImage(f"{image_format} images are not supported; use JPEG, PNG or WebP.")
    content_type, extension = ALLOWED_FORMATS[image_format]
    return InspectedImage(content_type, extension, width, height)
