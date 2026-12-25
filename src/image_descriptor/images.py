"""Turns uploaded bytes into a photo that is safe to process."""

import io
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from image_descriptor.errors import InvalidImageError

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_BYTES = 10 * 1024 * 1024
MAX_JPEG_PIXELS = 50_000_000
# JPEG can be opened at reduced size; the other formats need all pixels in memory.
MAX_OTHER_PIXELS = 20_000_000
# The detector works at 640 pixels, so more detail only costs memory.
WORKING_SIZE = 1280


def load_photo(data: bytes) -> Image.Image:
    """Check the bytes and return an upright RGB photo of moderate size.

    The real content decides the format, never the file name.
    """
    if not data:
        raise InvalidImageError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise InvalidImageError(f"The photo is larger than {MAX_BYTES // 1024**2} MB.")
    try:
        with warnings.catch_warnings():
            # Our own pixel limit below replaces Pillow's warning.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS) as image:
                limit = MAX_JPEG_PIXELS if image.format == "JPEG" else MAX_OTHER_PIXELS
                if image.width * image.height > limit:
                    raise InvalidImageError("The photo has too many pixels.")
                image.draft("RGB", (WORKING_SIZE, WORKING_SIZE))
                image.thumbnail((WORKING_SIZE, WORKING_SIZE))
                return ImageOps.exif_transpose(image).convert("RGB")
    except UnidentifiedImageError as error:
        raise InvalidImageError("The file is not a JPEG, PNG or WebP photo.") from error
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidImageError("The photo is damaged and cannot be opened.") from error
