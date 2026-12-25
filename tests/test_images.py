import io

import pytest
from PIL import Image

from fakes import photo_bytes
from image_descriptor import images
from image_descriptor.errors import InvalidImageError
from image_descriptor.images import load_photo


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
def test_opens_the_allowed_formats(image_format: str) -> None:
    photo = load_photo(photo_bytes(image_format=image_format))
    assert photo.mode == "RGB"
    assert photo.size == (64, 48)


def test_large_photo_is_reduced() -> None:
    assert max(load_photo(photo_bytes((3000, 2000))).size) <= images.WORKING_SIZE


def test_sideways_photo_is_turned_upright() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # the camera was held sideways
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48)).save(buffer, "JPEG", exif=exif)
    assert load_photo(buffer.getvalue()).size == (48, 64)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "empty"),
        (b"not a photo", "not a JPEG"),
        (photo_bytes(image_format="GIF"), "not a JPEG"),
        (photo_bytes((400, 400), "PNG")[:200], "damaged"),
    ],
)
def test_bad_files_are_refused(data: bytes, message: str) -> None:
    with pytest.raises(InvalidImageError, match=message):
        load_photo(data)


def test_too_many_bytes_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images, "MAX_BYTES", 10)
    with pytest.raises(InvalidImageError, match="larger than"):
        load_photo(photo_bytes())


@pytest.mark.parametrize(
    ("limit", "image_format"), [("MAX_JPEG_PIXELS", "JPEG"), ("MAX_OTHER_PIXELS", "PNG")]
)
def test_too_many_pixels_are_refused(
    monkeypatch: pytest.MonkeyPatch, limit: str, image_format: str
) -> None:
    monkeypatch.setattr(images, limit, 100)
    with pytest.raises(InvalidImageError, match="too many pixels"):
        load_photo(photo_bytes(image_format=image_format))
