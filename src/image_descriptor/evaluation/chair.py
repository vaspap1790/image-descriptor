"""Checks the objects of each description against the objects people labelled.

The measure follows CHAIR (Rohrbach et al., 2018): the share of the mentioned objects
that are not in the photo, and the share of the texts with at least one of them.
Two simplifications: a kind of object counts once per text, and the truth comes only
from the labelled objects, not from captions written by people.

Run it with: uv run python -m image_descriptor.evaluation.chair
"""

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from image_descriptor.evaluation.coco import read_sample
from image_descriptor.evaluation.run_prompts import EVALUATION, SAMPLE
from image_descriptor.evaluation.text_analysis import mentioned_objects

RESULTS = Path("reports/evaluation/chair.json")


@dataclass(frozen=True, slots=True)
class ObjectCheck:
    """The kinds of object of one text, divided by who caused each mistake."""

    correct: frozenset[str]
    wrong_from_detector: frozenset[str]
    wrong_from_writer: frozenset[str]
    missed_by_detector: frozenset[str]
    missed_by_writer: frozenset[str]

    @property
    def wrong(self) -> frozenset[str]:
        return self.wrong_from_detector | self.wrong_from_writer

    @property
    def missed(self) -> frozenset[str]:
        return self.missed_by_detector | self.missed_by_writer


def check_objects(text: str, detected: AbstractSet[str], real: AbstractSet[str]) -> ObjectCheck:
    mentioned = mentioned_objects(text)
    wrong, missed = mentioned - real, set(real) - mentioned
    return ObjectCheck(
        correct=frozenset(mentioned & real),
        wrong_from_detector=frozenset(wrong & detected),
        wrong_from_writer=frozenset(wrong - detected),
        missed_by_detector=frozenset(missed - detected),
        missed_by_writer=frozenset(missed & detected),
    )


def summarize(checks: Sequence[ObjectCheck]) -> dict[str, Any]:
    correct = sum(len(check.correct) for check in checks)
    wrong = sum(len(check.wrong) for check in checks)
    missed = sum(len(check.missed) for check in checks)
    return {
        "texts": len(checks),
        "chair_objects": _share(wrong, correct + wrong),
        "chair_texts": _share(sum(bool(check.wrong) for check in checks), len(checks)),
        "recall": _share(correct, correct + missed),
        "wrong_from_detector": _count(check.wrong_from_detector for check in checks),
        "wrong_from_writer": _count(check.wrong_from_writer for check in checks),
        "missed_by_detector": _count(check.missed_by_detector for check in checks),
        "missed_by_writer": _count(check.missed_by_writer for check in checks),
    }


def score_answers(
    records: Mapping[str, Any], real: Mapping[str, AbstractSet[str]]
) -> dict[str, dict[str, Any]]:
    """Summarise every style of an answers file."""
    checks: dict[str, list[ObjectCheck]] = {}
    for name, record in records.items():
        detected = {item["label"] for item in record["objects"]}
        for style, text in record["answers"].items():
            checks.setdefault(style, []).append(check_objects(text, detected, real[name]))
    return {style: summarize(found) for style, found in checks.items()}


def _count(groups: Iterable[AbstractSet[str]]) -> dict[str, int]:
    return dict(Counter(label for group in groups for label in sorted(group)).most_common())


def _share(part: int, whole: int) -> float:
    return round(part / whole, 3) if whole else 0.0


def main() -> None:
    real = {photo.name: {item.label for item in photo.objects} for photo in read_sample(SAMPLE)}
    scores = score_answers(json.loads(EVALUATION.answers.read_text(encoding="utf-8")), real)
    RESULTS.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    for style, row in scores.items():
        print(style, json.dumps(row))


if __name__ == "__main__":
    main()
