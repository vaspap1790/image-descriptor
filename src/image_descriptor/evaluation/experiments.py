"""The photos and prompt styles of each experiment.

The "design" photos helped to write the prompts, so the final evaluation uses the
"evaluation" photos, which are all different.
"""

import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from image_descriptor.evaluation.coco import LabelledPhoto
from image_descriptor.prompts import PROMPT_STYLES

SAMPLE = Path("samples/coco_200.json")
PHOTOS = Path("data/coco")
PHOTO_COUNT = 20


def choose_photos(
    photos: Sequence[LabelledPhoto],
    count: int,
    seed: int,
    already_used: Collection[LabelledPhoto] = (),
) -> list[LabelledPhoto]:
    """Pick random photos with 2 to 10 objects of at least two kinds."""
    suitable = [
        photo
        for photo in photos
        if photo not in already_used
        and 2 <= len(photo.objects) <= 10
        and len({item.label for item in photo.objects}) >= 2
        and not any(item.is_crowd for item in photo.objects)
    ]
    return sorted(random.Random(seed).sample(suitable, count), key=lambda photo: photo.name)  # noqa: S311


@dataclass(frozen=True, slots=True)
class Experiment:
    """Which photos and styles to use, and where the answers go."""

    seed: int
    styles: tuple[str, ...]
    answers: Path
    not_the_photos_of: "Experiment | None" = None

    def choose(self, photos: Sequence[LabelledPhoto]) -> list[LabelledPhoto]:
        used = self.not_the_photos_of.choose(photos) if self.not_the_photos_of else ()
        return choose_photos(photos, PHOTO_COUNT, self.seed, used)


DESIGN = Experiment(7, tuple(PROMPT_STYLES), Path("reports/prompts/answers.json"))
EVALUATION = Experiment(
    11, ("simple", "strict", "combined"), Path("reports/evaluation/answers.json"), DESIGN
)
