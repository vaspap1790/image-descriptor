import pytest

from fakes import found
from image_descriptor.detection import Box
from image_descriptor.labels import LABELS, count_phrase
from image_descriptor.prompts import PROMPT_STYLES, describe_place, list_objects, simple_prompt


@pytest.mark.parametrize(
    ("label", "count", "expected"),
    [
        ("cat", 1, "1 cat"),
        ("cat", 2, "2 cats"),
        ("bench", 2, "2 benches"),
        ("bus", 3, "3 buses"),
        ("toothbrush", 2, "2 toothbrushes"),
        ("person", 4, "4 people"),
        ("knife", 2, "2 knives"),
        ("skis", 1, "1 pair of skis"),
        ("mouse", 1, "1 computer mouse"),
    ],
)
def test_count_phrase(label: str, count: int, expected: str) -> None:
    assert count_phrase(label, count) == expected


def test_there_are_80_different_labels() -> None:
    assert len(set(LABELS)) == len(LABELS) == 80


def test_objects_are_counted_with_the_most_common_first() -> None:
    assert list_objects([found("couch"), found("cat"), found("cat")]) == "2 cats, 1 couch"


def test_prompt_holds_the_objects() -> None:
    assert "1 dog" in simple_prompt([found("dog")]).user


@pytest.mark.parametrize("style", PROMPT_STYLES)
def test_every_style_asks_the_same_question(style: str) -> None:
    objects = [found("dog"), found("dog"), found("frisbee")]
    prompt, simple = PROMPT_STYLES[style](objects), simple_prompt(objects)
    assert prompt.system.startswith(simple.system)
    assert prompt.user.startswith(simple.user)
    assert style == "simple" or prompt != simple


def test_positions_are_listed_for_each_object() -> None:
    corner = found("cat", box=Box(0, 0, 0.1, 0.1))
    user = PROMPT_STYLES["positions"]([corner, found("cat", box=Box(0, 0, 1, 1))]).user
    assert "- cat: top left, small" in user
    assert "- cat: center, large" in user


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        (Box(0.8, 0.8, 1, 1), "bottom right, small"),
        (Box(0.35, 0.0, 0.65, 0.3), "top center, medium"),
        (Box(0.0, 0.0, 0.3, 1.0), "middle left, large"),
        (Box(1.0, 1.0, 1.0, 1.0), "bottom right, small"),
    ],
)
def test_describe_place(box: Box, expected: str) -> None:
    assert describe_place(box) == expected
