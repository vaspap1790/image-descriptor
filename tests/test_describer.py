from pathlib import Path

import pytest

from fakes import FakeDetector, FakeLanguageModel, found, photo_bytes
from image_descriptor.cli import describe_file
from image_descriptor.describer import NOTHING_FOUND, ImageDescriber
from image_descriptor.errors import InvalidImageError
from image_descriptor.prompts import simple_prompt


def test_objects_reach_the_language_model() -> None:
    language_model = FakeLanguageModel("Two cats rest.")
    describer = ImageDescriber(
        FakeDetector(found("cat"), found("cat")), language_model, simple_prompt
    )
    result = describer.describe(photo_bytes())
    assert result.text == "Two cats rest."
    assert len(result.objects) == 2
    assert "2 cats" in language_model.prompts[0].user


def test_language_model_is_not_asked_about_nothing() -> None:
    language_model = FakeLanguageModel()
    result = ImageDescriber(FakeDetector(), language_model, simple_prompt).describe(photo_bytes())
    assert result.text == NOTHING_FOUND
    assert language_model.prompts == []


def test_bad_upload_stops_before_the_detector() -> None:
    describer = ImageDescriber(FakeDetector(found("cat")), FakeLanguageModel(), simple_prompt)
    with pytest.raises(InvalidImageError):
        describer.describe(b"nonsense")


def test_command_line_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    describer = ImageDescriber(FakeDetector(found("dog")), FakeLanguageModel(), simple_prompt)
    good, bad = tmp_path / "good.jpg", tmp_path / "bad.jpg"
    good.write_bytes(photo_bytes())
    bad.write_bytes(b"nonsense")
    assert describe_file(describer, good)
    assert not describe_file(describer, bad)
    assert not describe_file(describer, tmp_path / "missing.jpg")
    output = capsys.readouterr()
    assert "1 dog" in output.out
    assert "A calm scene." in output.out
    assert "not a JPEG" in output.err
