"""Downloads the detector once and checks that it is the exact file we tested."""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from image_descriptor.errors import ModelFileError

_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ModelFile:
    """A file at a fixed revision, identified by its SHA-256 checksum."""

    name: str
    url: str
    sha256: str


DFINE_SMALL = ModelFile(
    name="dfine_small.onnx",
    url=(
        "https://huggingface.co/onnx-community/dfine_s_coco-ONNX/resolve/"
        "a3cf03147a9b86c78475139115c8ac142577352d/onnx/model.onnx"
    ),
    sha256="cd8a49a945feda6d28c6304ae8ae85c2759ba1d78a5a83a22c5ce8db82ef7238",
)


def ensure_model(model: ModelFile, folder: Path, client: httpx.Client) -> Path:
    """Return the path of the model, downloading it if it is not there yet."""
    path = folder / model.name
    try:
        if not path.exists():
            _download(model, path, client)
        elif _sha256(path) != model.sha256:
            raise ModelFileError(f"{model.name} is damaged. Delete it and try again.")
    except httpx.HTTPError as error:
        raise ModelFileError(f"{model.name} could not be downloaded.") from error
    except OSError as error:
        raise ModelFileError(f"{model.name} could not be read or saved.") from error
    return path


def _download(model: ModelFile, path: Path, client: httpx.Client) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # The final name appears only after the checksum is right.
    handle, partial_name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    partial = Path(partial_name)
    try:
        with os.fdopen(handle, "wb") as file, client.stream("GET", model.url) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes(_CHUNK_BYTES):
                file.write(chunk)
        if _sha256(partial) != model.sha256:
            raise ModelFileError(f"The download of {model.name} is not the expected file.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
