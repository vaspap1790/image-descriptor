"""A fixed sample of COCO photos whose objects were labelled by people."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx

from image_descriptor.detection import Box
from image_descriptor.evaluation.json_files import read_json

DOWNLOADS_AT_ONCE = 8


@dataclass(frozen=True, slots=True)
class LabelledObject:
    label: str
    box: Box
    # COCO marks a whole group with one box, for example an audience.
    is_crowd: bool


@dataclass(frozen=True, slots=True)
class LabelledPhoto:
    name: str
    url: str
    objects: tuple[LabelledObject, ...]


def read_sample(path: Path) -> list[LabelledPhoto]:
    photos = read_json(path)["photos"]
    return [
        LabelledPhoto(
            name=photo["name"],
            url=photo["url"],
            objects=tuple(
                LabelledObject(item["label"], Box(*item["box"]), item["crowd"])
                for item in photo["objects"]
            ),
        )
        for photo in photos
    ]


def download_photos(
    photos: list[LabelledPhoto], folder: Path, client: httpx.Client
) -> dict[str, bytes]:
    """Return the bytes of every photo by name, reusing files that are already there."""
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(photo: LabelledPhoto) -> tuple[str, bytes]:
        path = folder / Path(photo.name).name
        if not path.exists():
            response = client.get(photo.url)
            response.raise_for_status()
            path.write_bytes(response.content)
        return photo.name, path.read_bytes()

    with ThreadPoolExecutor(DOWNLOADS_AT_ONCE) as pool:
        return dict(pool.map(fetch, photos))
