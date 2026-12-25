import json
from pathlib import Path

import httpx
import pytest

from fakes import found
from image_descriptor.detection import Box
from image_descriptor.evaluation.coco import LabelledObject, download_photos, read_sample
from image_descriptor.evaluation.detection_scores import DetectionScore, score_photo

HERE, THERE = Box(0, 0, 0.4, 0.4), Box(0.6, 0.6, 1, 1)


def real(label: str, box: Box = HERE, *, crowd: bool = False) -> LabelledObject:
    return LabelledObject(label, box, crowd)


def test_right_wrong_and_missed() -> None:
    detected = [found("cat", box=HERE), found("dog", box=THERE)]
    labelled = [real("cat"), real("cat", THERE)]
    assert score_photo(detected, labelled) == DetectionScore(correct=1, wrong=1, missed=1)


def test_second_box_on_the_same_object_is_wrong() -> None:
    detected = [found("cat", 0.9, HERE), found("cat", 0.8, HERE)]
    assert score_photo(detected, [real("cat")]) == DetectionScore(correct=1, wrong=1)


def test_crowd_members_do_not_count() -> None:
    crowd = real("person", Box(0, 0, 1, 1), crowd=True)
    assert score_photo([found("person", box=HERE)], [crowd]) == DetectionScore()


def test_shares() -> None:
    score = DetectionScore(3, 1, 0) + DetectionScore(3, 1, 4)
    assert score.precision == 0.75
    assert score.recall == 0.6
    assert score.f1 == pytest.approx(2 * 0.75 * 0.6 / 1.35)
    assert DetectionScore().f1 == 0


def test_sample_is_read_and_photos_are_downloaded_once(tmp_path: Path) -> None:
    item = {"label": "cat", "box": [0, 0, 1, 1], "crowd": False}
    sample = tmp_path / "sample.json"
    sample.write_text(
        json.dumps({"photos": [{"name": "a.jpg", "url": "http://x.test/a", "objects": [item]}]})
    )
    photos = read_sample(sample)
    assert photos[0].objects[0] == real("cat", Box(0, 0, 1, 1))
    calls: list[httpx.Request] = []

    def serve(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=b"photo")

    client = httpx.Client(transport=httpx.MockTransport(serve))
    for _ in range(2):
        assert download_photos(photos, tmp_path / "data", client) == {"a.jpg": b"photo"}
    assert len(calls) == 1
