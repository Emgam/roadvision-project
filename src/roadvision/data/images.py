"""Image inspection: full decode, geometry, colour mode, EXIF orientation and hashes."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

EXIF_ORIENTATION_TAG = 0x0112
JPEG_EOI = b"\xff\xd9"


class ImageReadError(ValueError):
    """The file is not a decodable image."""


@dataclass(frozen=True, slots=True)
class ImageInfo:
    width: int
    height: int
    mode: str
    format: str | None
    exif_orientation: int
    md5: str  # exact-duplicate detection
    dhash: str  # 64-bit difference hash, for near-duplicate detection
    jpeg_eoi: bool | None  # file ends with the JPEG end-of-image marker; None for non-JPEG
    truncated: bool  # decodable only by tolerating missing data

    @property
    def rotated_by_exif(self) -> bool:
        """True when viewers (and Ultralytics) would rotate or flip the stored pixels."""
        return self.exif_orientation not in (0, 1)


def difference_hash(image: Image.Image, hash_size: int = 8) -> str:
    """64-bit dHash as 16 hex characters: robust to resizing and mild compression."""
    factor = max(1, min(image.size) // (8 * (hash_size + 1)))
    small = image.reduce(factor) if factor > 1 else image
    grey = small.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(grey, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    return np.packbits(bits.flatten()).tobytes().hex()


def hamming(a: str, b: str) -> int:
    """Number of differing bits between two hex hashes of equal length."""
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _open_decoded(data: bytes, *, tolerate_truncation: bool) -> Image.Image:
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = tolerate_truncation
    try:
        try:
            image = Image.open(io.BytesIO(data))
        except ImportError as exc:
            # Once Ultralytics is imported, PIL.Image.open is its wrapper: on a file Pillow
            # cannot identify it imports (and, online, installs) pi-heif and tries again.
            # Offline that import fails, but the file is still one Pillow cannot read.
            raise UnidentifiedImageError(f"cannot identify image file ({exc})") from exc
        image.load()  # full decode: corrupt data raises here
        return image
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous


def inspect_image(path: Path) -> ImageInfo:
    """Decode the whole image and describe it. Raises ImageReadError if it is unusable.

    A file that only decodes when missing data is tolerated (for example a JPEG whose
    end-of-image marker is missing) is returned with ``truncated=True``.
    """
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ImageReadError(f"unreadable file: {exc}") from exc
    if not data:
        raise ImageReadError("empty file")

    truncated = False
    try:
        try:
            image = _open_decoded(data, tolerate_truncation=False)
        except OSError as exc:
            if "truncated" not in str(exc).lower():
                raise
            image = _open_decoded(data, tolerate_truncation=True)
            truncated = True
        with image:
            orientation = int(image.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)
            return ImageInfo(
                width=image.width,
                height=image.height,
                mode=image.mode,
                format=image.format,
                exif_orientation=orientation,
                md5=hashlib.md5(data, usedforsecurity=False).hexdigest(),
                dhash=difference_hash(image),
                jpeg_eoi=data[-2:] == JPEG_EOI if image.format == "JPEG" else None,
                truncated=truncated,
            )
    except Image.DecompressionBombError as exc:
        raise ImageReadError(f"image too large: {exc}") from exc
    except UnidentifiedImageError as exc:
        raise ImageReadError("not a recognised image format") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise ImageReadError(f"{type(exc).__name__}: {exc}") from exc
