from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from image_descriptor.detection import Box, DFineDetector
from image_descriptor.errors import DetectionError
from image_descriptor.labels import LABELS


class FakeSession:
    """Answers with one row per (label, score, centre box)."""

    def __init__(self, *rows: tuple[str, float, tuple[float, float, float, float]]) -> None:
        self.logits = np.full((1, len(rows), len(LABELS)), -10, dtype=np.float32)
        self.boxes = np.zeros((1, len(rows), 4), dtype=np.float32)
        for index, (label, score, box) in enumerate(rows):
            self.logits[0, index, LABELS.index(label)] = np.log(score / (1 - score))
            self.boxes[0, index] = box
        self.pixels: Any = None

    def run(self, output_names: Sequence[str], inputs: dict[str, Any]) -> list[Any]:
        self.pixels = inputs["pixel_values"]
        return [self.logits, self.boxes]


class BrokenSession:
    def run(self, output_names: Sequence[str], inputs: dict[str, Any]) -> list[Any]:
        raise RuntimeError("internal detail")


PHOTO = Image.new("RGB", (100, 50), "white")


def test_returns_certain_objects_with_the_best_first() -> None:
    box = (0.5, 0.5, 0.2, 0.4)
    session = FakeSession(("cat", 0.7, box), ("dog", 0.2, box), ("couch", 0.9, box))
    objects = DFineDetector(session, threshold=0.5).detect(PHOTO)
    assert [item.label for item in objects] == ["couch", "cat"]
    assert objects[0].confidence == pytest.approx(0.9, abs=1e-4)
    assert objects[0].box.left == pytest.approx(0.4)
    assert objects[0].box.bottom == pytest.approx(0.7)


def test_object_found_twice_is_reported_once_with_the_most_certain_box() -> None:
    session = FakeSession(("bed", 0.6, (0.5, 0.5, 0.4, 0.42)), ("bed", 0.9, (0.5, 0.5, 0.4, 0.4)))
    objects = DFineDetector(session).detect(PHOTO)
    assert len(objects) == 1
    assert objects[0].confidence == pytest.approx(0.9, abs=1e-4)


def test_different_kinds_in_the_same_place_are_both_kept() -> None:
    box = (0.5, 0.5, 0.4, 0.4)
    assert len(DFineDetector(FakeSession(("cat", 0.9, box), ("bed", 0.8, box))).detect(PHOTO)) == 2


def test_neighbours_of_the_same_kind_are_both_kept() -> None:
    session = FakeSession(
        ("person", 0.9, (0.4, 0.5, 0.4, 0.4)), ("person", 0.8, (0.5, 0.5, 0.4, 0.4))
    )
    assert len(DFineDetector(session).detect(PHOTO)) == 2


def test_box_stays_inside_the_photo() -> None:
    session = FakeSession(("cat", 0.9, (0.0, 1.0, 0.5, 0.5)))
    assert DFineDetector(session).detect(PHOTO)[0].box == Box(0.0, 0.75, 0.25, 1.0)


def test_photo_is_prepared_as_the_model_expects() -> None:
    session = FakeSession()
    DFineDetector(session).detect(PHOTO)
    assert session.pixels.shape == (1, 3, 640, 640)
    assert session.pixels.dtype == np.float32
    assert session.pixels.max() == 1


def test_failure_is_reported_without_internal_details() -> None:
    with pytest.raises(DetectionError) as caught:
        DFineDetector(BrokenSession()).detect(PHOTO)
    assert "internal detail" not in str(caught.value)


def test_file_that_is_not_a_model_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "bad.onnx"
    path.write_bytes(b"nonsense")
    with pytest.raises(DetectionError):
        DFineDetector.from_file(path)


def test_overlap() -> None:
    left, right = Box(0, 0, 0.5, 1), Box(0.5, 0, 1, 1)
    assert left.overlap(left) == 1
    assert left.overlap(right) == 0
    assert left.overlap(Box(0, 0, 1, 1)) == 0.5
