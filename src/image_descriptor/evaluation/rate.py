"""A local page where a person scores the texts without knowing which prompt wrote them.

Run it with: uv run python -m image_descriptor.evaluation.rate
"""

import json
import random
import sys
import webbrowser
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any

from image_descriptor.evaluation.run_prompts import EVALUATION, PHOTOS

RATINGS = Path("reports/evaluation/ratings.json")
QUESTIONS = ("clarity", "coherence", "accuracy")
PHOTO_COUNT = 10
SEED = 5
PORT = 7870
MAX_REQUEST_BYTES = 1000


class RatingSession:
    """Mixes the texts, hides their prompt style and keeps the scores in a file."""

    def __init__(
        self, records: Mapping[str, Any], styles: Sequence[str], path: Path, photo_count: int
    ) -> None:
        # A fixed seed gives the same order after a restart.
        shuffle = random.Random(SEED)  # noqa: S311
        self.photos = shuffle.sample(sorted(records), photo_count)
        self._path = path
        self._style_of: dict[str, tuple[str, str]] = {}
        self._pages: list[dict[str, Any]] = []
        for photo in self.photos:
            order = shuffle.sample(list(styles), len(styles))
            texts = []
            for style in order:
                text_id = f"t{len(self._style_of)}"
                self._style_of[text_id] = (photo, style)
                texts.append({"id": text_id, "text": records[photo]["answers"][style]})
            self._pages.append({"photo": photo, "texts": texts})
        self._scores: dict[str, dict[str, dict[str, int]]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def for_page(self) -> dict[str, Any]:
        """Return what the page may know: never the style."""
        ratings = {
            text_id: self._scores.get(photo, {}).get(style, {})
            for text_id, (photo, style) in self._style_of.items()
        }
        return {"pages": self._pages, "ratings": ratings}

    def rate(self, text_id: object, question: object, score: object) -> None:
        """Save one score, or raise ValueError if anything about it is wrong."""
        if not isinstance(text_id, str) or text_id not in self._style_of:
            raise ValueError("unknown text")
        if not isinstance(question, str) or question not in QUESTIONS:
            raise ValueError("unknown question")
        if type(score) is not int or not 1 <= score <= 5:
            raise ValueError("a score is a whole number from 1 to 5")
        photo, style = self._style_of[text_id]
        self._scores.setdefault(photo, {}).setdefault(style, {})[question] = score
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._scores, indent=1) + "\n", encoding="utf-8")


def make_handler(session: RatingSession, photo_folder: Path) -> type[BaseHTTPRequestHandler]:
    page = files("image_descriptor.evaluation").joinpath("rating.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._send(page, "text/html; charset=utf-8")
            elif self.path == "/pages":
                self._send(json.dumps(session.for_page()).encode(), "application/json")
            elif (name := self.path.removeprefix("/photos/")) in session.photos:
                self._send((photo_folder / name).read_bytes(), "image/jpeg")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                size = int(self.headers.get("Content-Length", ""))
                if self.path != "/ratings" or not 0 < size <= MAX_REQUEST_BYTES:
                    raise ValueError("wrong request")
                body = json.loads(self.rfile.read(size))
                session.rate(body["id"], body["question"], body["score"])
            except (ValueError, KeyError, TypeError):
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            self._send(b"{}", "application/json")

        def log_message(self, format: str, *args: object) -> None:
            """Stay quiet: every click would print a line."""

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> None:
    if not EVALUATION.answers.exists():
        sys.exit("Collect the answers first: see run_prompts.")
    records = json.loads(EVALUATION.answers.read_text(encoding="utf-8"))
    # A photo counts only when every style has answered about it.
    complete = {
        name: record
        for name, record in records.items()
        if set(EVALUATION.styles) <= set(record["answers"])
    }
    if len(complete) < len(records) or len(complete) < PHOTO_COUNT:
        sys.exit("Some answers are still missing. Run run_prompts again to continue.")
    session = RatingSession(complete, EVALUATION.styles, RATINGS, PHOTO_COUNT)
    server = HTTPServer(("127.0.0.1", PORT), make_handler(session, PHOTOS))
    print(f"Open http://127.0.0.1:{PORT} (press Ctrl+C here when you finish)", flush=True)
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nYour scores are saved.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
