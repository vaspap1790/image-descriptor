import json
from collections.abc import Callable

import httpx
import pytest

from image_descriptor.errors import (
    EmptyDescriptionError,
    LanguageModelAuthError,
    LanguageModelBusyError,
    LanguageModelError,
    LanguageModelTimeoutError,
)
from image_descriptor.llm import MAX_ATTEMPTS, ChatCompletionsModel
from image_descriptor.prompts import Prompt

KEY = "secret-test-key"
PROMPT = Prompt(system="Be brief.", user="1 cat")


def answer(text: str | None) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


class Service:
    """Gives the prepared answers in order and remembers what it was asked."""

    def __init__(self, *answers: httpx.Response | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []
        self.waits: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        result = self.answers.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def model(self, name: str = "openai/gpt-oss-20b") -> ChatCompletionsModel:
        return ChatCompletionsModel(
            httpx.Client(transport=httpx.MockTransport(self)),
            base_url="https://llm.test/v1",
            api_key=KEY,
            model=name,
            sleep=self.waits.append,
        )


def test_sends_the_prompt_and_cleans_the_answer() -> None:
    service = Service(answer("  A cat\nsits. "))
    assert service.model().generate(PROMPT) == "A cat sits."
    request = service.requests[0]
    body = json.loads(request.content)
    assert str(request.url) == "https://llm.test/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert [message["content"] for message in body["messages"]] == ["Be brief.", "1 cat"]
    assert body["reasoning_effort"] == "low"


def test_other_models_get_no_reasoning_setting() -> None:
    service = Service(answer("ok"))
    service.model("other/model").generate(PROMPT)
    assert "reasoning_effort" not in json.loads(service.requests[0].content)


@pytest.mark.parametrize(
    "problem",
    [
        httpx.Response(429, headers={"retry-after": "2"}),
        httpx.Response(503),
        httpx.ReadTimeout("slow"),
        answer(""),
        answer(None),
    ],
)
def test_temporary_problem_is_tried_again(problem: httpx.Response | Exception) -> None:
    service = Service(problem, answer("A cat."))
    assert service.model().generate(PROMPT) == "A cat."
    assert len(service.waits) == 1


@pytest.mark.parametrize(
    ("make_problem", "expected"),
    [
        (lambda: httpx.Response(429), LanguageModelBusyError),
        (lambda: httpx.Response(500), LanguageModelError),
        (lambda: httpx.ConnectError("down"), LanguageModelTimeoutError),
        (lambda: answer(" "), EmptyDescriptionError),
    ],
)
def test_gives_up_after_the_last_attempt(
    make_problem: Callable[[], httpx.Response | Exception], expected: type[Exception]
) -> None:
    service = Service(*(make_problem() for _ in range(MAX_ATTEMPTS)))
    with pytest.raises(expected):
        service.model().generate(PROMPT)
    assert len(service.requests) == MAX_ATTEMPTS
    assert service.waits == [1.0, 2.0]


def test_does_not_wait_for_a_limit_that_resets_much_later() -> None:
    service = Service(httpx.Response(429, headers={"retry-after": "800"}))
    with pytest.raises(LanguageModelBusyError):
        service.model().generate(PROMPT)
    assert service.waits == []


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(401, text=KEY), LanguageModelAuthError),
        (httpx.Response(400, text=KEY), LanguageModelError),
        (httpx.Response(200, text="not json"), LanguageModelError),
        (httpx.Response(200, json={"choices": []}), LanguageModelError),
    ],
)
def test_permanent_problem_is_not_repeated_and_never_shows_the_key(
    response: httpx.Response, expected: type[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    service = Service(response)
    with pytest.raises(expected) as caught:
        service.model().generate(PROMPT)
    assert len(service.requests) == 1
    assert KEY not in str(caught.value) + caplog.text
