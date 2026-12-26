"""Asks the language model for every prompt style on the same photos.

Every answer is saved at once, so a stopped run continues where it was.
Run it with: uv run python -m image_descriptor.evaluation.run_prompts design
"""

import argparse
import os
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from image_descriptor.config import Settings
from image_descriptor.detection import Box, DetectedObject, ObjectDetector
from image_descriptor.errors import ImageDescriptorError
from image_descriptor.evaluation.coco import download_photos, read_sample
from image_descriptor.evaluation.experiments import DESIGN, EVALUATION, PHOTOS, SAMPLE
from image_descriptor.evaluation.json_files import read_json, write_json
from image_descriptor.factory import LLM_TIMEOUT, build_detector, build_language_model
from image_descriptor.images import load_photo
from image_descriptor.llm import LanguageModel
from image_descriptor.prompts import PROMPT_STYLES, PromptBuilder

# The free plan allows ten requests per minute.
PAUSE_SECONDS = 6.5


def collect_answers(
    photos: Mapping[str, bytes],
    detector: ObjectDetector,
    language_model: LanguageModel,
    styles: Mapping[str, PromptBuilder],
    path: Path,
    pause: Callable[[], None],
) -> None:
    """Add every missing answer to the file."""
    records = read_json(path) if path.exists() else {}
    for name, data in photos.items():
        record = records.setdefault(name, {"objects": None, "answers": {}})
        if record["objects"] is None:
            record["objects"] = [asdict(item) for item in detector.detect(load_photo(data))]
        objects = [_read_object(item) for item in record["objects"]]
        for style, build_prompt in styles.items():
            if style in record["answers"] or not objects:
                continue
            record["answers"][style] = language_model.generate(build_prompt(objects))
            write_json(path, records, indent=1)
            print(f"{name} {style}", flush=True)
            pause()


def _read_object(item: dict[str, Any]) -> DetectedObject:
    return DetectedObject(item["label"], item["confidence"], Box(**item["box"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", choices=("design", "evaluation"))
    experiment = {"design": DESIGN, "evaluation": EVALUATION}[parser.parse_args().photos]
    load_dotenv(Path(".env"))
    try:
        settings = Settings.from_env(os.environ)
        with httpx.Client(timeout=LLM_TIMEOUT) as client:
            collect_answers(
                download_photos(experiment.choose(read_sample(SAMPLE)), PHOTOS, client),
                build_detector(settings),
                build_language_model(settings, client),
                {style: PROMPT_STYLES[style] for style in experiment.styles},
                experiment.answers,
                pause=lambda: time.sleep(PAUSE_SECONDS),
            )
    except ImageDescriptorError as error:
        sys.exit(f"Stopped: {error} Run the same command later to continue.")


if __name__ == "__main__":
    main()
