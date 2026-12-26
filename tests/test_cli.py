from pathlib import Path

import pytest

from fakes import FakeDetector, FakeLanguageModel, found, photo_bytes
from image_descriptor import cli
from image_descriptor.describer import ImageDescriber
from image_descriptor.prompts import simple_prompt


@pytest.fixture(autouse=True)
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    # An empty folder: a real .env file must not take part in the tests.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    describer = ImageDescriber(FakeDetector(found("dog")), FakeLanguageModel(), simple_prompt)
    monkeypatch.setattr(cli, "build_describer", lambda *_: describer)
    return tmp_path


def test_describes_every_photo_although_one_is_missing(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (folder / "dog.jpg").write_bytes(photo_bytes())
    assert cli.main(["missing.jpg", "dog.jpg"]) == 1
    output = capsys.readouterr()
    assert "cannot be read" in output.err
    assert "1 dog" in output.out
    assert cli.main(["dog.jpg"]) == 0


def test_missing_key_is_explained(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GROQ_API_KEY")
    assert cli.main(["dog.jpg"]) == 1
    assert "GROQ_API_KEY" in capsys.readouterr().err
