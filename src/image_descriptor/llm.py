"""Asks a language model for text, through any OpenAI-compatible service."""

import logging
import time
from collections.abc import Callable
from http import HTTPStatus
from typing import Any, Protocol

import httpx

from image_descriptor.errors import (
    EmptyDescriptionError,
    LanguageModelAuthError,
    LanguageModelBusyError,
    LanguageModelError,
    LanguageModelTimeoutError,
)
from image_descriptor.prompts import Prompt

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
FIRST_WAIT_SECONDS = 1.0
# A visitor will not wait longer than this for a second try.
LONGEST_WAIT_SECONDS = 10.0
MAX_OUTPUT_TOKENS = 600
TEMPERATURE = 0.3


class LanguageModel(Protocol):
    def generate(self, prompt: Prompt) -> str:
        """Return the model's answer, or raise a LanguageModelError."""
        ...


class ChatCompletionsModel:
    """A model behind a "chat completions" address, such as Groq's."""

    def __init__(
        self,
        client: httpx.Client,
        *,
        base_url: str,
        api_key: str,
        model: str,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._url = f"{base_url}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._model = model
        self._sleep = sleep

    def generate(self, prompt: Prompt) -> str:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            wait = FIRST_WAIT_SECONDS * 2 ** (attempt - 1)
            try:
                return self._ask(prompt)
            except _TemporaryError as problem:
                wait = problem.wait_seconds or wait
                if attempt == MAX_ATTEMPTS or wait > LONGEST_WAIT_SECONDS:
                    raise problem.final_error from problem
                logger.warning("Language model attempt %d failed: %s", attempt, problem.final_error)
            self._sleep(wait)
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _ask(self, prompt: Prompt) -> str:
        try:
            response = self._client.post(
                self._url, headers=self._headers, json=self._request_body(prompt)
            )
        except httpx.TransportError as error:
            raise _TemporaryError(
                LanguageModelTimeoutError("The description service did not answer in time.")
            ) from error
        _check_status(response)
        return _read_text(response)

    def _request_body(self, prompt: Prompt) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
            "temperature": TEMPERATURE,
            "max_completion_tokens": MAX_OUTPUT_TOKENS,
        }
        if "gpt-oss" in self._model:
            # A short description needs little reasoning, and reasoning uses up tokens.
            body["reasoning_effort"] = "low"
        return body


class _TemporaryError(Exception):
    """A problem that may disappear if we try again."""

    def __init__(self, final_error: LanguageModelError, wait_seconds: float | None = None) -> None:
        super().__init__(str(final_error))
        self.final_error = final_error
        self.wait_seconds = wait_seconds


def _check_status(response: httpx.Response) -> None:
    status = response.status_code
    if status in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        raise LanguageModelAuthError("The description service rejected the API key.")
    if status == HTTPStatus.TOO_MANY_REQUESTS:
        raise _TemporaryError(
            LanguageModelBusyError("The free limit of the description service is used up for now."),
            _retry_after(response),
        )
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        raise _TemporaryError(LanguageModelError("The description service has a problem."))
    if not response.is_success:
        logger.error("Language model refused the request with status %d", status)
        raise LanguageModelError("The description service refused the request.")


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return max(0.0, float(response.headers["retry-after"]))
    except (KeyError, ValueError):
        return None


def _read_text(response: httpx.Response) -> str:
    try:
        text = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise LanguageModelError("The description service sent an unreadable answer.") from error
    if not isinstance(text, str) or not text.strip():
        raise _TemporaryError(
            EmptyDescriptionError("The description service sent an empty answer.")
        )
    return " ".join(text.split())
