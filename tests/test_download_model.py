from pathlib import Path

import pytest

from image_descriptor import download_model
from image_descriptor.errors import ModelFileError


@pytest.fixture(autouse=True)
def without_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_needs_no_key(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("MODELS_DIR", "here")
    monkeypatch.setattr(download_model, "download_detector", lambda folder: folder / "m.onnx")
    download_model.main()
    assert "here/m.onnx" in capsys.readouterr().out


def test_failed_download_stops_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(folder: Path) -> Path:
        raise ModelFileError("It could not be downloaded.")

    monkeypatch.setattr(download_model, "download_detector", fail)
    with pytest.raises(SystemExit, match="could not be downloaded"):
        download_model.main()
