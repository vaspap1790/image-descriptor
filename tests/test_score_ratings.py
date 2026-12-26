import pytest

from image_descriptor.evaluation.score_ratings import average_ratings


def scores(clarity: int, coherence: int, accuracy: int) -> dict[str, int]:
    return {"clarity": clarity, "coherence": coherence, "accuracy": accuracy}


def test_average_of_each_style() -> None:
    ratings = {
        "a.jpg": {"simple": scores(5, 4, 1), "strict": scores(3, 2, 5)},
        "b.jpg": {"simple": scores(4, 4, 2)},
    }
    averages = average_ratings(ratings)
    assert averages["simple"] == {"texts": 2, "clarity": 4.5, "coherence": 4, "accuracy": 1.5}
    assert averages["strict"]["texts"] == 1


def test_unfinished_rating_is_not_averaged() -> None:
    with pytest.raises(KeyError):
        average_ratings({"a.jpg": {"simple": {"clarity": 3}}})
