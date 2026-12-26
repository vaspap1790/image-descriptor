import hashlib
from pathlib import Path

import httpx
import pytest

from image_descriptor.errors import ModelFileError
from image_descriptor.model_files import ModelFile, ensure_model

CONTENT = b"model"
MODEL = ModelFile("m.onnx", "https://hub.test/m", hashlib.sha256(CONTENT).hexdigest())


def client(status: int = 200, content: bytes = CONTENT) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(status, content=content))
    )


def test_downloads_once(tmp_path: Path) -> None:
    folder = tmp_path / "models"
    path = ensure_model(MODEL, folder, client())
    assert path.read_bytes() == CONTENT
    assert ensure_model(MODEL, folder, client(status=500)) == path


@pytest.mark.parametrize("bad", [client(status=404), client(content=b"other")])
def test_failed_download_leaves_no_file(tmp_path: Path, bad: httpx.Client) -> None:
    with pytest.raises(ModelFileError):
        ensure_model(MODEL, tmp_path, bad)
    assert list(tmp_path.iterdir()) == []


def test_damaged_file_is_not_used(tmp_path: Path) -> None:
    (tmp_path / MODEL.name).write_bytes(b"damaged")
    with pytest.raises(ModelFileError, match="damaged"):
        ensure_model(MODEL, tmp_path, client())


def test_folder_that_cannot_be_used_is_explained(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("not a folder")
    with pytest.raises(ModelFileError, match="could not be read or saved"):
        ensure_model(MODEL, tmp_path / "file" / "models", client())
