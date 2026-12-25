"""Compares the detectors on the COCO sample and writes the results as JSON.

Create the nano model first: uv run scripts/export_nano.py
Then: uv run python -m image_descriptor.evaluation.compare_detectors
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import httpx

from image_descriptor.config import DEFAULT_MODELS_DIR
from image_descriptor.detection import DFineDetector
from image_descriptor.evaluation.coco import LabelledPhoto, download_photos, read_sample
from image_descriptor.evaluation.detection_scores import DetectionScore, score_photo
from image_descriptor.factory import DOWNLOAD_TIMEOUT
from image_descriptor.images import load_photo
from image_descriptor.model_files import DFINE_SMALL, ensure_model

SAMPLE = Path("samples/coco_200.json")
PHOTOS = Path("data/coco")
NANO = DEFAULT_MODELS_DIR / "dfine_nano.onnx"
RESULTS = Path("reports/detectors.json")
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def main() -> None:
    if not NANO.exists():
        sys.exit("Create the nano model first: uv run scripts/export_nano.py")
    photos = read_sample(SAMPLE)
    with httpx.Client(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True) as client:
        images = download_photos(photos, PHOTOS, client)
        small = ensure_model(DFINE_SMALL, DEFAULT_MODELS_DIR, client)
    paths = [NANO, small]
    with ProcessPoolExecutor(len(paths)) as pool:
        rows = pool.map(_measure, paths, [photos] * len(paths), [images] * len(paths))
        results = dict(zip(("nano", "small"), rows, strict=True))
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"photos": len(photos), "detectors": results}, indent=2) + "\n")
    for name, row in results.items():
        print(name, json.dumps(row))


def _measure(
    path: Path, photos: list[LabelledPhoto], images: dict[str, bytes]
) -> dict[str, object]:
    detector = DFineDetector.from_file(path, threshold=min(THRESHOLDS))
    totals = dict.fromkeys(THRESHOLDS, DetectionScore())
    seconds = 0.0
    for photo in photos:
        image = load_photo(images[photo.name])
        start = time.perf_counter()
        found = detector.detect(image)
        seconds += time.perf_counter() - start
        for threshold in THRESHOLDS:
            certain = [item for item in found if item.confidence >= threshold]
            totals[threshold] += score_photo(certain, photo.objects)
    return {
        "seconds_per_photo": round(seconds / len(photos), 3),
        "thresholds": {
            str(threshold): {
                "correct": score.correct,
                "wrong": score.wrong,
                "missed": score.missed,
                "precision": round(score.precision, 3),
                "recall": round(score.recall, 3),
                "f1": round(score.f1, 3),
            }
            for threshold, score in totals.items()
        },
    }


if __name__ == "__main__":
    main()
