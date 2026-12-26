"""Averages the scores that a person gave on the rating page.

Run it with: uv run python -m image_descriptor.evaluation.score_ratings
"""

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from statistics import mean

from image_descriptor.evaluation.rate import QUESTIONS, RATINGS

RESULTS = Path("reports/evaluation/rating_scores.json")

Ratings = Mapping[str, Mapping[str, Mapping[str, int]]]


def average_ratings(ratings: Ratings) -> dict[str, dict[str, float]]:
    """Return the mean score of each style for every question."""
    styles = {style: None for by_style in ratings.values() for style in by_style}
    averages: dict[str, dict[str, float]] = {}
    for style in styles:
        given = [by_style[style] for by_style in ratings.values() if style in by_style]
        averages[style] = {"texts": len(given)} | {
            question: round(mean(scores[question] for scores in given), 2) for question in QUESTIONS
        }
    return averages


def main() -> None:
    if not RATINGS.exists():
        sys.exit("There are no scores yet: see rate.")
    try:
        averages = average_ratings(json.loads(RATINGS.read_text(encoding="utf-8")))
    except KeyError:
        sys.exit("Some texts have no score for every question. Finish the rating first.")
    RESULTS.write_text(json.dumps(averages, indent=2) + "\n", encoding="utf-8")
    for style, row in averages.items():
        print(style, json.dumps(row))


if __name__ == "__main__":
    main()
