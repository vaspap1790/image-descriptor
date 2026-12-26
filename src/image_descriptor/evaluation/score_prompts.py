"""Summarises how each prompt style changes the answers.

Run it after run_prompts: uv run python -m image_descriptor.evaluation.score_prompts
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from image_descriptor.evaluation.run_prompts import DESIGN
from image_descriptor.evaluation.text_analysis import (
    DETAIL_WORDS,
    added_details,
    count_words,
    share_mentioned,
    talks_about_the_task,
)
from image_descriptor.prompts import PROMPT_STYLES

RESULTS = Path("reports/prompts/scores.json")


def score_style(answers: Sequence[tuple[str, Sequence[str]]]) -> dict[str, Any]:
    """Score pairs of an answer and the labels that the model was given."""
    details = [added_details(text) for text, _ in answers]
    return {
        "answers": len(answers),
        "words": round(mean(count_words(text) for text, _ in answers), 1),
        "objects_mentioned": round(mean(share_mentioned(*answer) for answer in answers), 3),
        "details_per_answer": round(mean(sum(map(len, found.values())) for found in details), 2),
        "answers_with_details": sum(any(found.values()) for found in details),
        "answers_about_the_task": sum(talks_about_the_task(text) for text, _ in answers),
        "details_by_kind": {
            kind: round(mean(len(found[kind]) for found in details), 2) for kind in DETAIL_WORDS
        },
    }


def score_all(records: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        style: score_style(
            [
                (record["answers"][style], [item["label"] for item in record["objects"]])
                for record in records.values()
                if style in record["answers"]
            ]
        )
        for style in PROMPT_STYLES
    }


def main() -> None:
    scores = score_all(json.loads(DESIGN.answers.read_text(encoding="utf-8")))
    RESULTS.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    for style, row in scores.items():
        print(style, json.dumps(row))


if __name__ == "__main__":
    main()
