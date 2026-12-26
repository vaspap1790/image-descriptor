import json
import threading
from collections.abc import Iterator
from http.server import HTTPServer
from pathlib import Path

import httpx
import pytest

from image_descriptor.evaluation.rate import RatingSession, make_handler

STYLES = ("simple", "strict")
RECORDS = {
    f"{name}.jpg": {
        "answers": {style: f"{name} text {index}" for index, style in enumerate(STYLES)}
    }
    for name in "abc"
}


def new_session(folder: Path) -> RatingSession:
    return RatingSession(RECORDS, STYLES, folder / "ratings.json", photo_count=2)


def test_page_never_learns_the_style(tmp_path: Path) -> None:
    data = json.dumps(new_session(tmp_path).for_page())
    assert not any(style in data for style in STYLES)


def test_scores_are_saved_under_the_right_style_and_survive_a_restart(tmp_path: Path) -> None:
    session = new_session(tmp_path)
    page = session.for_page()["pages"][0]
    text = page["texts"][0]
    session.rate(text["id"], "clarity", 4)
    style = STYLES[int(text["text"][-1])]
    saved = json.loads((tmp_path / "ratings.json").read_text())
    assert saved == {page["photo"]: {style: {"clarity": 4}}}
    assert new_session(tmp_path).for_page()["ratings"][text["id"]] == {"clarity": 4}


@pytest.mark.parametrize(
    "rating",
    [("t99", "clarity", 3), ("t0", "beauty", 3), ("t0", "clarity", 6), ("t0", "clarity", True)],
)
def test_wrong_scores_are_refused(tmp_path: Path, rating: tuple[object, object, object]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        new_session(tmp_path).rate(*rating)
    assert not (tmp_path / "ratings.json").exists()


@pytest.fixture
def address(tmp_path: Path) -> Iterator[str]:
    session = new_session(tmp_path)
    (tmp_path / session.photos[0]).write_bytes(b"photo")
    (tmp_path / "secret.txt").write_text("secret")
    server = HTTPServer(("127.0.0.1", 0), make_handler(session, tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_server(address: str) -> None:
    assert "Rate the descriptions" in httpx.get(address).text
    page = httpx.get(f"{address}/pages").json()["pages"][0]
    assert httpx.get(f"{address}/photos/{page['photo']}").content == b"photo"
    assert httpx.get(f"{address}/photos/secret.txt").status_code == 404
    good = {"id": page["texts"][0]["id"], "question": "accuracy", "score": 5}
    assert httpx.post(f"{address}/ratings", json=good).status_code == 200
    assert httpx.post(f"{address}/ratings", json=good | {"score": 9}).status_code == 400
    assert httpx.post(f"{address}/ratings", content=b"[]").status_code == 400
