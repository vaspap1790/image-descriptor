"""Settings of the web server, read from environment variables."""

import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field

from image_descriptor.errors import ConfigurationError

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
LARGEST_PORT = 65535


@dataclass(frozen=True, slots=True)
class WebSettings:
    # repr=False keeps the secret out of logs and error reports.
    secret_key: str = field(repr=False)
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    visitor_header: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "WebSettings":
        return cls(
            # A new key at every start only makes unfinished photos expire.
            secret_key=env.get("SECRET_KEY", "").strip() or secrets.token_hex(32),
            host=env.get("HOST", "").strip() or DEFAULT_HOST,
            port=_read_port(env.get("PORT", "").strip()),
            visitor_header=env.get("VISITOR_IP_HEADER", "").strip() or None,
        )


def _read_port(text: str) -> int:
    if not text:
        return DEFAULT_PORT
    if not (text.isascii() and text.isdigit() and 1 <= int(text) <= LARGEST_PORT):
        raise ConfigurationError(f"PORT must be a number from 1 to {LARGEST_PORT}.")
    return int(text)
