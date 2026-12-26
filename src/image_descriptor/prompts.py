"""Turns detected objects into instructions for the language model.

The strict, examples and positions styles each change one thing compared with the
simple one, so that a difference in the answers can be traced to that change. The
combined style was written afterwards, from what their answers showed.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from image_descriptor.detection import Box, DetectedObject
from image_descriptor.labels import count_phrase


@dataclass(frozen=True, slots=True)
class Prompt:
    system: str
    user: str


PromptBuilder = Callable[[Sequence[DetectedObject]], Prompt]

TASK = "You describe photos in one short paragraph of two or three sentences."
RULES = """
You cannot see the photo. You only know the list of detected objects, so:
- Mention every object in the list, with its number.
- Do not add other objects, people or animals.
- Do not invent colours, places, weather, actions, feelings or a story.
- If there is little to say, write less."""
NATURAL_RULES = """
You cannot see the photo. You only know the detected objects and roughly where they are, so:
- Mention every kind of object with its number, and nothing else that could be in the photo.
- Do not invent colours, rooms, weather, actions, feelings or a story.
- Treat objects of the same kind as one group. Never number them, as in "person 1".
- Do not guess that someone holds or uses an object, or that objects form a row.
- Do not comment on the composition, the arrangement or the mood.
- Start with what stands out and use places only where they help to imagine the photo.
- Write natural, flowing sentences for a reader who sees neither the list nor these rules.
- Never mention the list, the rules, or what is missing or unknown.
- One sentence is enough for one or two objects."""
# Written for this purpose; neither list comes from a photo of the evaluation.
EXAMPLES = """
Examples of good answers:

Objects detected in the photo: 3 books, 1 cup, 1 laptop.
The photo shows a laptop together with three books and a cup.

Objects detected in the photo: 2 people, 1 bicycle.
Two people appear in the photo, along with one bicycle."""

LARGE_SHARE = 0.25
MEDIUM_SHARE = 0.05
ROWS = ("top", "middle", "bottom")
COLUMNS = ("left", "center", "right")


def list_objects(objects: Sequence[DetectedObject]) -> str:
    """Return for example "2 cats, 1 couch", the most common object first."""
    counts = Counter(item.label for item in objects)
    return ", ".join(count_phrase(label, count) for label, count in counts.most_common())


def simple_prompt(objects: Sequence[DetectedObject]) -> Prompt:
    """The plain request, without any rule against inventing details."""
    return Prompt(TASK, _request(objects))


def strict_prompt(objects: Sequence[DetectedObject]) -> Prompt:
    """Adds rules that forbid anything outside the list."""
    return Prompt(f"{TASK}\n{RULES}", _request(objects))


def examples_prompt(objects: Sequence[DetectedObject]) -> Prompt:
    """Adds two model answers to imitate (few-shot prompting)."""
    return Prompt(f"{TASK}\n{EXAMPLES}", _request(objects))


def positions_prompt(objects: Sequence[DetectedObject]) -> Prompt:
    """Adds where every object is and how large it looks."""
    return Prompt(TASK, _request_with_places(objects))


def combined_prompt(objects: Sequence[DetectedObject]) -> Prompt:
    """Joins the rules with one place for each kind of object, and asks for natural language."""
    return Prompt(f"{TASK}\n{NATURAL_RULES}", _request_with_groups(objects))


PROMPT_STYLES: Mapping[str, PromptBuilder] = MappingProxyType(
    {
        "simple": simple_prompt,
        "strict": strict_prompt,
        "examples": examples_prompt,
        "positions": positions_prompt,
        "combined": combined_prompt,
    }
)


# It invents the least while still sounding like a description.
DEFAULT_STYLE = "combined"


def describe_place(box: Box) -> str:
    """Return for example "bottom left, small"."""
    row, column = _cell(box)
    place = "center" if (row, column) == ("middle", "center") else f"{row} {column}"
    if box.area >= LARGE_SHARE:
        return f"{place}, large"
    return f"{place}, {'medium' if box.area >= MEDIUM_SHARE else 'small'}"


def describe_group(boxes: Sequence[Box]) -> str:
    """Return for example "on the left" for one box, or "spread from the left to the right"."""
    places = {_cell(box) for box in boxes}
    rows, columns = ({place[axis] for place in places} for axis in (0, 1))
    if len(places) == 1:
        text = _name_cell(*places.pop())
    elif len(columns) == 1:
        text = {"left": "on the left", "center": "in the center", "right": "on the right"}[
            columns.pop()
        ]
    else:
        ends = [name for name in COLUMNS if name in columns]
        text = f"spread from the {ends[0]} to the {ends[-1]}"
        if len(rows) == 1 and rows != {"middle"}:
            text += f", at the {rows.pop()}"
    if max(box.area for box in boxes) >= LARGE_SHARE:
        text += ", filling much of the photo"
    return text


def _name_cell(row: str, column: str) -> str:
    if row == "middle":
        return "in the center" if column == "center" else f"on the {column}"
    return f"at the {row}" if column == "center" else f"at the {row} {column}"


def _request(objects: Sequence[DetectedObject]) -> str:
    return f"Objects detected in the photo: {list_objects(objects)}. Describe the photo."


def _request_with_places(objects: Sequence[DetectedObject]) -> str:
    places = "\n".join(f"- {item.label}: {describe_place(item.box)}" for item in objects)
    return f"{_request(objects)}\n\nPlace and size of each object:\n{places}"


def _request_with_groups(objects: Sequence[DetectedObject]) -> str:
    boxes: dict[str, list[Box]] = {}
    for item in objects:
        boxes.setdefault(item.label, []).append(item.box)
    places = "\n".join(
        f"- {count_phrase(label, len(group))}: {describe_group(group)}"
        for label, group in boxes.items()
    )
    return f"{_request(objects)}\n\nWhere they are:\n{places}"


def _cell(box: Box) -> tuple[str, str]:
    return _third((box.top + box.bottom) / 2, ROWS), _third((box.left + box.right) / 2, COLUMNS)


def _third(value: float, names: tuple[str, str, str]) -> str:
    return names[min(2, int(value * 3))]
