import pytest

from fakes import found
from image_descriptor.labels import LABELS, count_phrase
from image_descriptor.prompts import list_objects, simple_prompt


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
