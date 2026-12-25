"""Asks the language model for every prompt style on the same photos.

Every answer is saved at once, so a stopped run continues where it was.
Run it with: uv run python -m image_descriptor.evaluation.run_prompts
"""

import json
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from image_descriptor.config import Settings
from image_descriptor.detection import Box, DetectedObject, ObjectDetector
from image_descriptor.evaluation.coco import LabelledPhoto, download_photos, read_sample
from image_descriptor.factory import LLM_TIMEOUT, build_detector, build_language_model
from image_descriptor.images import load_photo
from image_descriptor.llm import LanguageModel
from image_descriptor.prompts import PROMPT_STYLES, PromptBuilder

SAMPLE = Path("samples/coco_200.json")
PHOTOS = Path("data/coco")
ANSWERS = Path("reports/prompts/answers.json")
PHOTO_COUNT = 20
SEED = 7
# The free plan allows ten requests per minute.
PAUSE_SECONDS = 6.5


def choose_photos(photos: Sequence[LabelledPhoto], count: int, seed: int) -> list[LabelledPhoto]:
    """Pick random photos with 2 to 10 objects of at least two kinds."""
    suitable = [
        photo
        for photo in photos
        if 2 <= len(photo.objects) <= 10
        and len({item.label for item in photo.objects}) >= 2
        and not any(item.is_crowd for item in photo.objects)
    ]
    return sorted(random.Random(seed).sample(suitable, count), key=lambda photo: photo.name)  # noqa: S311


def collect_answers(
    photos: Mapping[str, bytes],
    detector: ObjectDetector,
    language_model: LanguageModel,
    styles: Mapping[str, PromptBuilder],
    path: Path,
    pause: Callable[[], None],
) -> None:
    """Add every missing answer to the file."""
    records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    for name, data in photos.items():
        record = records.setdefault(name, {"objects": None, "answers": {}})
        if record["objects"] is None:
            record["objects"] = [asdict(item) for item in detector.detect(load_photo(data))]
        objects = [_read_object(item) for item in record["objects"]]
        for style, build_prompt in styles.items():
            if style in record["answers"] or not objects:
                continue
            record["answers"][style] = language_model.generate(build_prompt(objects))
            path.write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8")
            print(f"{name} {style}", flush=True)
            pause()


def _read_object(item: dict[str, Any]) -> DetectedObject:
    return DetectedObject(item["label"], item["confidence"], Box(**item["box"]))


def main() -> None:
    load_dotenv(Path(".env"))
    settings = Settings.from_env(os.environ)
    chosen = choose_photos(read_sample(SAMPLE), PHOTO_COUNT, SEED)
    with httpx.Client(timeout=LLM_TIMEOUT) as client:
        collect_answers(
            download_photos(chosen, PHOTOS, client),
            build_detector(settings),
            build_language_model(settings, client),
            PROMPT_STYLES,
            ANSWERS,
            pause=lambda: time.sleep(PAUSE_SECONDS),
        )


if __name__ == "__main__":
    main()
