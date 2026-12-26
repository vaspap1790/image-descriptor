import json
from pathlib import Path

import pytest

from fakes import FakeDetector, FakeLanguageModel, found, photo_bytes
from image_descriptor.detection import Box
from image_descriptor.errors import LanguageModelBusyError
from image_descriptor.evaluation.coco import LabelledObject, LabelledPhoto, read_sample
from image_descriptor.evaluation.experiments import DESIGN, EVALUATION, SAMPLE, choose_photos
from image_descriptor.evaluation.run_prompts import collect_answers
from image_descriptor.prompts import PROMPT_STYLES, Prompt


def labelled(name: str, *labels: str, crowd: bool = False) -> LabelledPhoto:
    objects = tuple(LabelledObject(label, Box(0, 0, 1, 1), crowd) for label in labels)
    return LabelledPhoto(name, "", objects)


def test_only_suitable_photos_are_chosen_and_always_the_same() -> None:
    good = [labelled(f"{index}.jpg", "cat", "dog") for index in range(9)]
    bad = [
        labelled("one-kind.jpg", "cat", "cat"),
        labelled("many.jpg", *["cat", "dog"] * 6),
        labelled("crowd.jpg", "cat", "dog", crowd=True),
    ]
    chosen = choose_photos(good + bad, 5, seed=1)
    assert chosen == choose_photos(good + bad, 5, seed=1)
    assert set(chosen) <= set(good)


def test_a_stopped_run_continues_without_repeating_answers(tmp_path: Path) -> None:
    class StopsAfterTwo(FakeLanguageModel):
        def generate(self, prompt: Prompt) -> str:
            if len(self.prompts) == 2:
                raise LanguageModelBusyError("limit")
            return super().generate(prompt)

    path = tmp_path / "reports" / "answers.json"
    photos = {"a.jpg": photo_bytes()}
    detector = FakeDetector(found("dog"))
    with pytest.raises(LanguageModelBusyError):
        collect_answers(photos, detector, StopsAfterTwo(), PROMPT_STYLES, path, lambda: None)
    second = FakeLanguageModel("Later answer.")
    collect_answers(photos, detector, second, PROMPT_STYLES, path, lambda: None)
    record = json.loads(path.read_text())["a.jpg"]
    assert len(second.prompts) == len(PROMPT_STYLES) - 2
    assert list(record["answers"]) == list(PROMPT_STYLES)
    assert record["objects"][0]["label"] == "dog"


def test_photo_without_objects_is_not_sent(tmp_path: Path) -> None:
    language_model = FakeLanguageModel()
    path = tmp_path / "answers.json"
    photos = {"a.jpg": photo_bytes()}
    collect_answers(photos, FakeDetector(), language_model, PROMPT_STYLES, path, lambda: None)
    assert language_model.prompts == []


def test_evaluation_photos_were_not_used_to_design_the_prompts() -> None:
    photos = read_sample(SAMPLE)
    design, evaluation = DESIGN.choose(photos), EVALUATION.choose(photos)
    assert len(design) == len(evaluation) == 20
    assert not {photo.name for photo in design} & {photo.name for photo in evaluation}
    assert "000000579321.jpg" in {photo.name for photo in design}
