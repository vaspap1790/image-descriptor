"""Counts how many detected objects are right, wrong or missed."""

from collections.abc import Sequence
from dataclasses import dataclass

from image_descriptor.detection import Box, DetectedObject
from image_descriptor.evaluation.coco import LabelledObject

SAME_OBJECT_OVERLAP = 0.5


@dataclass(frozen=True, slots=True)
class DetectionScore:
    correct: int = 0
    wrong: int = 0
    missed: int = 0

    def __add__(self, other: "DetectionScore") -> "DetectionScore":
        return DetectionScore(
            self.correct + other.correct, self.wrong + other.wrong, self.missed + other.missed
        )

    @property
    def precision(self) -> float:
        """The share of the reported objects that are really there."""
        return _share(self.correct, self.wrong)

    @property
    def recall(self) -> float:
        """The share of the real objects that were found."""
        return _share(self.correct, self.missed)

    @property
    def f1(self) -> float:
        """The balance of precision and recall."""
        return _share(2 * self.correct, self.wrong + self.missed)


def score_photo(
    detected: Sequence[DetectedObject], labelled: Sequence[LabelledObject]
) -> DetectionScore:
    """Match every detection, the most certain first, with one real object of its kind."""
    remaining = [item for item in labelled if not item.is_crowd]
    crowds = [item for item in labelled if item.is_crowd]
    correct = wrong = 0
    for found in sorted(detected, key=lambda item: item.confidence, reverse=True):
        candidates = [item for item in remaining if item.label == found.label]
        best = max(candidates, key=lambda item: item.box.overlap(found.box), default=None)
        if best is not None and best.box.overlap(found.box) >= SAME_OBJECT_OVERLAP:
            remaining.remove(best)
            correct += 1
        elif not any(
            crowd.label == found.label and _share_inside(found.box, crowd.box) >= 0.5
            for crowd in crowds
        ):
            # A member of a crowd is neither right nor wrong: nobody labelled it.
            wrong += 1
    return DetectionScore(correct, wrong, len(remaining))


def _share(part: int, rest: int) -> float:
    return part / (part + rest) if part + rest else 0.0


def _share_inside(inner: Box, outer: Box) -> float:
    shared = Box(
        max(inner.left, outer.left),
        max(inner.top, outer.top),
        min(inner.right, outer.right),
        min(inner.bottom, outer.bottom),
    ).area
    return shared / inner.area if inner.area else 0.0
