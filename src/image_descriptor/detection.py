"""Finds everyday objects in a photo with the D-FINE model."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from PIL import Image

from image_descriptor.errors import DetectionError
from image_descriptor.labels import LABELS

INPUT_SIZE = 640
DEFAULT_THRESHOLD = 0.5
# Two boxes of the same kind that share this much are one object, found twice.
DUPLICATE_OVERLAP = 0.75


@dataclass(frozen=True, slots=True)
class Box:
    """A rectangle; every edge is a fraction (0 to 1) of the photo's size."""

    left: float
    top: float
    right: float
    bottom: float

    @property
    def area(self) -> float:
        return max(0.0, self.right - self.left) * max(0.0, self.bottom - self.top)

    def overlap(self, other: "Box") -> float:
        """Return the intersection over union: 0 for no overlap, 1 for the same box."""
        shared = Box(
            max(self.left, other.left),
            max(self.top, other.top),
            min(self.right, other.right),
            min(self.bottom, other.bottom),
        ).area
        union = self.area + other.area - shared
        return shared / union if union > 0 else 0.0


@dataclass(frozen=True, slots=True)
class DetectedObject:
    label: str
    confidence: float
    box: Box


class ObjectDetector(Protocol):
    def detect(self, photo: Image.Image) -> list[DetectedObject]:
        """Return the objects in the photo, the most certain first."""
        ...


class InferenceSession(Protocol):
    """The small part of onnxruntime's session that we use."""

    def run(self, output_names: Sequence[str], inputs: dict[str, Any]) -> list[Any]: ...


class DFineDetector:
    def __init__(self, session: InferenceSession, threshold: float = DEFAULT_THRESHOLD) -> None:
        self._session = session
        self._threshold = threshold

    @classmethod
    def from_file(cls, path: Path, threshold: float = DEFAULT_THRESHOLD) -> "DFineDetector":
        options = ort.SessionOptions()
        # The free server has a tenth of a processor and 512 MB of memory.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        try:
            session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        except Exception as error:  # onnxruntime has no common public error class
            raise DetectionError("The object detector could not be loaded.") from error
        return cls(session, threshold)

    def detect(self, photo: Image.Image) -> list[DetectedObject]:
        try:
            logits, boxes = self._session.run(
                ["logits", "pred_boxes"], {"pixel_values": _to_tensor(photo)}
            )
        except Exception as error:  # see from_file
            raise DetectionError("The object detector failed on this photo.") from error
        return without_duplicates(_to_objects(logits[0], boxes[0], self._threshold))


def without_duplicates(objects: Sequence[DetectedObject]) -> list[DetectedObject]:
    """Keep the most certain of the objects that share a kind and almost the same box."""
    kept: list[DetectedObject] = []
    for item in sorted(objects, key=lambda found: found.confidence, reverse=True):
        if not any(
            item.label == other.label and item.box.overlap(other.box) >= DUPLICATE_OVERLAP
            for other in kept
        ):
            kept.append(item)
    return kept


def _to_tensor(photo: Image.Image) -> npt.NDArray[np.float32]:
    resized = photo.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / np.float32(255)
    return pixels.transpose(2, 0, 1)[np.newaxis]


def _to_objects(
    logits: npt.NDArray[np.float32], boxes: npt.NDArray[np.float32], threshold: float
) -> list[DetectedObject]:
    scores = 1 / (1 + np.exp(-logits))
    best_labels = scores.argmax(axis=-1)
    best_scores = scores.max(axis=-1)
    order = np.argsort(-best_scores)
    return [
        DetectedObject(LABELS[best_labels[i]], float(best_scores[i]), _to_box(boxes[i]))
        for i in order
        if best_scores[i] >= threshold
    ]


def _to_box(center_box: npt.NDArray[np.float32]) -> Box:
    x, y, width, height = (float(value) for value in center_box)
    left, top, right, bottom = (
        min(1.0, max(0.0, edge))
        for edge in (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
    )
    return Box(left, top, right, bottom)
