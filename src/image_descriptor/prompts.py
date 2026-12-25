"""Turns detected objects into instructions for the language model."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from image_descriptor.detection import DetectedObject
from image_descriptor.labels import count_phrase


@dataclass(frozen=True, slots=True)
class Prompt:
    system: str
    user: str


PromptBuilder = Callable[[Sequence[DetectedObject]], Prompt]


def list_objects(objects: Sequence[DetectedObject]) -> str:
    """Return for example "2 cats, 1 couch", the most common object first."""
    counts = Counter(item.label for item in objects)
    return ", ".join(count_phrase(label, count) for label, count in counts.most_common())


def simple_prompt(objects: Sequence[DetectedObject]) -> Prompt:
    """The plain request, without any rule against inventing details."""
    return Prompt(
        system="You describe photos in one short paragraph of two or three sentences.",
        user=f"Objects detected in the photo: {list_objects(objects)}. Describe the photo.",
    )
