from pathlib import Path

import pytest

from image_descriptor.config import DEFAULT_BASE_URL, Settings
from image_descriptor.errors import ConfigurationError


def test_defaults_and_hidden_key() -> None:
    settings = Settings.from_env({"GROQ_API_KEY": " abc123 "})
    assert settings.api_key == "abc123"
    assert settings.base_url == DEFAULT_BASE_URL
    assert "abc123" not in repr(settings)


def test_values_can_be_changed() -> None:
    settings = Settings.from_env(
        {"GROQ_API_KEY": "k", "LLM_BASE_URL": "https://x.test/v1/", "MODELS_DIR": "/m"}
    )
    assert settings.base_url == "https://x.test/v1"
    assert settings.models_dir == Path("/m")


@pytest.mark.parametrize("env", [{}, {"GROQ_API_KEY": " "}])
def test_key_is_required(env: dict[str, str]) -> None:
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        Settings.from_env(env)


def test_key_is_never_sent_unencrypted() -> None:
    with pytest.raises(ConfigurationError, match="https"):
        Settings.from_env({"GROQ_API_KEY": "k", "LLM_BASE_URL": "http://x.test"})
