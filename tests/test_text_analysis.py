import pytest

from image_descriptor.evaluation.score_prompts import score_all
from image_descriptor.evaluation.text_analysis import (
    added_details,
    mentioned_objects,
    share_mentioned,
    talks_about_the_task,
)
from image_descriptor.prompts import PROMPT_STYLES


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Two men watch a flat\u2011screen TV.", {"person", "tv"}),
        ("A hot dog on a table.", {"hot dog", "dining table"}),
        ("A teddy bear. The bear is small.", {"teddy bear"}),
        ("A bear in a river.", {"bear"}),
        ("Knives, scissors and mice.", {"knife", "scissors", "mouse"}),
        ("A cart full of carpets.", set()),
    ],
)
def test_mentioned_objects(text: str, expected: set[str]) -> None:
    assert mentioned_objects(text) == expected


def test_share_counts_every_kind_once() -> None:
    assert share_mentioned("A cat sleeps.", ["cat", "cat", "dog"]) == 0.5


def test_added_details() -> None:
    details = added_details("A smiling man sits under a traffic light in a sunny park.")
    assert details == {
        "colour": [],
        "place": ["park"],
        "light": ["sunny"],
        "mood": ["smiling"],
        "action": ["sits"],
    }


def test_scores_of_each_style() -> None:
    answers = dict.fromkeys(PROMPT_STYLES, "A cat.") | {"simple": "A red cat sits."}
    scores = score_all({"a.jpg": {"objects": [{"label": "cat"}], "answers": answers}})
    assert scores["simple"]["details_per_answer"] == 2
    assert scores["strict"]["answers_with_details"] == 0
    assert scores["strict"]["objects_mentioned"] == 1


def test_answers_about_the_task_are_recognised() -> None:
    assert talks_about_the_task("Objects detected in the photo: 1 dog.")
    assert talks_about_the_task("A dog. No other objects are present.")
    assert not talks_about_the_task("A dog stands beside another object.")
