"""Settings, read from environment variables."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from image_descriptor.errors import ConfigurationError

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_LANGUAGE_MODEL = "openai/gpt-oss-20b"
DEFAULT_MODELS_DIR = Path("models")


@dataclass(frozen=True, slots=True)
class Settings:
    """Everything that may differ between a laptop and the server."""

    # repr=False keeps the key out of logs and error reports.
    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    language_model: str = DEFAULT_LANGUAGE_MODEL
    models_dir: Path = DEFAULT_MODELS_DIR

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Settings":
        api_key = env.get("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError(
                "GROQ_API_KEY is missing. Add it to the .env file or to the server's settings."
            )
        base_url = env.get("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL
        if not base_url.startswith("https://"):
            raise ConfigurationError("LLM_BASE_URL must start with https://.")
        return cls(
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            language_model=env.get("LLM_MODEL", "").strip() or DEFAULT_LANGUAGE_MODEL,
            models_dir=models_dir_from(env),
        )


def models_dir_from(env: Mapping[str, str]) -> Path:
    """Read this setting alone: the detector can be downloaded without a key."""
    return Path(env.get("MODELS_DIR", "").strip() or DEFAULT_MODELS_DIR)
