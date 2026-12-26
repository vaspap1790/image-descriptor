import io
import threading
from typing import Any

import pytest
from flask.testing import FlaskClient
from PIL import Image
from werkzeug.test import TestResponse

from fakes import FakeDetector, FakeLanguageModel, found, photo_bytes
from image_descriptor.describer import NOTHING_FOUND, ImageDescriber
from image_descriptor.detection import DetectedObject
from image_descriptor.errors import (
    EmptyDescriptionError,
    LanguageModelAuthError,
    LanguageModelBusyError,
    LanguageModelTimeoutError,
)
from image_descriptor.llm import LanguageModel
from image_descriptor.prompts import Prompt, simple_prompt
from image_descriptor.web import tickets
from image_descriptor.web.app import MAX_REQUEST_BYTES, create_app
from image_descriptor.web.limits import BusyError, PhotoQueue, RequestLimiter


class FailingLanguageModel:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def generate(self, prompt: Prompt) -> str:
        raise self.error


def client(
    *objects: DetectedObject,
    language_model: LanguageModel | None = None,
    detector: Any = None,
    allowed: int = 100,
    key: str = "key",
    visitor_header: str | None = None,
) -> FlaskClient:
    describer = ImageDescriber(
        detector or FakeDetector(*objects), language_model or FakeLanguageModel(), simple_prompt
    )
    limiter = RequestLimiter(allowed, 60)
    app = create_app(
        describer,
        secret_key=key,
        limiter=limiter,
        queue=PhotoQueue(2, 0.05),
        visitor_header=visitor_header,
    )
    return app.test_client()


def send_photo(browser: FlaskClient, data: bytes | None = None) -> TestResponse:
    photo = io.BytesIO(photo_bytes() if data is None else data)
    return browser.post("/photos", data={"photo": (photo, "any-name.exe")})


def ask_for_text(browser: FlaskClient) -> TestResponse:
    return browser.post("/descriptions", json={"ticket": send_photo(browser).json["ticket"]})  # type: ignore[index]


def test_page_is_shown_with_security_headers() -> None:
    response = client().get("/")
    assert "Choose a photo" in response.text
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_objects_first_and_then_the_text() -> None:
    language_model = FakeLanguageModel("One dog.")
    browser = client(found("dog", 0.912), language_model=language_model)
    first = send_photo(browser)
    assert first.json is not None
    assert first.json["objects"] == [
        {"label": "dog", "confidence": 0.91, "box": [0.1, 0.1, 0.5, 0.5]}
    ]
    assert language_model.prompts == []
    second = browser.post("/descriptions", json={"ticket": first.json["ticket"]})
    assert second.json == {"text": "One dog."}
    assert "1 dog" in language_model.prompts[0].user


def test_photo_without_objects_needs_no_second_step() -> None:
    assert send_photo(client()).json == {"objects": [], "text": NOTHING_FOUND}


@pytest.mark.parametrize("data", [b"", b"not a photo", photo_bytes(image_format="GIF")])
def test_bad_photo(data: bytes) -> None:
    response = send_photo(client(found("dog")), data)
    assert response.status_code == 400
    assert response.json is not None
    assert response.json["error"]


def test_missing_photo() -> None:
    assert client().post("/photos").status_code == 400


def test_too_large_photo() -> None:
    response = send_photo(client(), b"x" * (MAX_REQUEST_BYTES + 1))
    assert response.status_code == 413
    assert "larger than 10 MB" in response.text


@pytest.mark.parametrize(
    ("error", "status", "words"),
    [
        (LanguageModelBusyError("The free limit is used up."), 503, "free limit"),
        (LanguageModelTimeoutError("No answer in time."), 504, "in time"),
        (EmptyDescriptionError("An empty answer."), 502, "empty"),
        (LanguageModelAuthError("The key was rejected."), 502, "not available"),
        (RuntimeError("internal secret"), 500, "went wrong"),
    ],
)
def test_language_model_problems_are_explained(error: Exception, status: int, words: str) -> None:
    response = ask_for_text(client(found("dog"), language_model=FailingLanguageModel(error)))
    assert response.status_code == status
    assert words in response.text
    assert "key" not in response.text
    assert "internal secret" not in response.text


@pytest.mark.parametrize("body", [None, [], {}, {"ticket": 5}, {"ticket": "made up"}])
def test_text_needs_a_real_ticket(body: object) -> None:
    language_model = FakeLanguageModel()
    browser = client(language_model=language_model)
    assert browser.post("/descriptions", json=body).status_code == 410
    assert language_model.prompts == []


def test_ticket_of_another_server_is_refused() -> None:
    first = send_photo(client(found("dog"), key="other")).json
    assert first is not None
    assert client().post("/descriptions", json=first).status_code == 410


def test_old_ticket_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tickets, "VALID_SECONDS", -1)
    assert ask_for_text(client(found("dog"))).status_code == 410


def test_each_visitor_has_a_limit() -> None:
    browser = client(allowed=1)
    assert send_photo(browser).status_code == 200
    assert send_photo(browser).status_code == 429


def statuses(browser: FlaskClient, *addresses: str) -> list[int]:
    return [
        browser.post("/photos", headers={"CF-Connecting-IP": address}).status_code
        for address in addresses
    ]


def test_visitors_behind_a_proxy_have_separate_limits() -> None:
    browser = client(allowed=1, visitor_header="CF-Connecting-IP")
    assert statuses(browser, "1.1.1.1", "2.2.2.2", "1.1.1.1") == [400, 400, 429]


def test_addresses_of_one_ipv6_network_share_a_limit() -> None:
    browser = client(allowed=1, visitor_header="CF-Connecting-IP")
    assert statuses(browser, "2001:db8::1", "2001:db8::2", "2001:db8:0:1::1") == [400, 429, 400]


def test_address_header_is_ignored_without_a_proxy() -> None:
    assert statuses(client(allowed=1), "1.1.1.1", "2.2.2.2") == [400, 429]


def test_text_that_is_not_an_address_does_not_avoid_the_limit() -> None:
    browser = client(allowed=1, visitor_header="CF-Connecting-IP")
    assert statuses(browser, "first", "second") == [400, 429]


def test_photo_does_not_wait_forever_for_another_one() -> None:
    started, finish = threading.Event(), threading.Event()

    class SlowDetector:
        def detect(self, photo: Image.Image) -> list[DetectedObject]:
            started.set()
            finish.wait(5)
            return []

    browser = client(detector=SlowDetector())
    first = threading.Thread(target=send_photo, args=(browser.application.test_client(),))
    first.start()
    started.wait(5)
    try:
        assert send_photo(browser).status_code == 429
    finally:
        finish.set()
        first.join()
    assert send_photo(browser).status_code == 200


def test_full_queue_refuses_at_once_and_opens_again() -> None:
    queue = PhotoQueue(photos=1, seconds=60)
    with queue.turn(), pytest.raises(BusyError), queue.turn():
        pass
    with queue.turn():
        pass


def test_unknown_address_and_health() -> None:
    assert client().get("/nothing").status_code == 404
    assert client().get("/photos").status_code == 405
    assert client().get("/health").json == {"status": "ok"}


def test_limiter_forgets_old_requests() -> None:
    now = [0.0]
    limiter = RequestLimiter(2, 10, clock=lambda: now[0])
    assert [limiter.allows("a") for _ in range(3)] == [True, True, False]
    assert limiter.allows("b")
    now[0] = 10
    assert limiter.allows("a")
