"""Finds which objects a text mentions and which details nobody gave the model."""

import re
from collections.abc import Collection, Iterable, Mapping

from image_descriptor.labels import LABELS, count_phrase

_SYNONYMS: Mapping[str, tuple[str, ...]] = {
    "person": ("man", "men", "woman", "women", "child", "children", "boy", "boys", "girl",
               "girls", "individual", "individuals", "figure", "figures", "persons"),
    "bicycle": ("bike", "bikes"),
    "motorcycle": ("motorbike", "motorbikes"),
    "airplane": ("plane", "planes", "aircraft"),
    "tv": ("television", "televisions"),
    "couch": ("sofa", "sofas"),
    "refrigerator": ("fridge", "fridges"),
    "cell phone": ("phone", "phones", "smartphone", "smartphones"),
    "potted plant": ("plant", "plants"),
    "dining table": ("table", "tables"),
    "remote": ("remote control", "remote controls"),
    "teddy bear": ("stuffed bear", "stuffed bears"),
    "mouse": ("mouse", "mice"),
    "knife": ("knife", "knives"),
    "skis": ("skis",),
    "scissors": ("scissors",),
}  # fmt: skip

# Details that the list of objects never contains. They may still be true: the model
# can guess a kitchen from a sink. The lists were fixed before the answers were read.
DETAIL_WORDS: Mapping[str, tuple[str, ...]] = {
    "colour": ("red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black",
               "white", "gray", "grey", "silver", "golden", "beige", "colorful", "colourful",
               "dark", "pale", "wooden", "metal", "metallic", "steel", "plastic", "leather"),
    "place": ("kitchen", "bathroom", "bedroom", "living room", "room", "office", "restaurant",
              "cafe", "café", "street", "road", "park", "garden", "beach", "ocean", "sea",
              "city", "urban", "station", "platform", "indoor", "indoors", "outdoor", "outdoors",
              "airport", "field", "track", "tracks"),
    "light": ("sunny", "sunlight", "sunlit", "sun", "bright", "brightly", "dim", "dimly", "lit",
              "light", "lighting", "glow", "glows", "glowing", "shadow", "shadows", "sky",
              "cloudy", "rain", "rainy"),
    "mood": ("cozy", "cosy", "calm", "quiet", "peaceful", "relaxed", "relaxing", "warm",
             "cheerful", "happy", "joyful", "playful", "lively", "bustling", "busy", "casual",
             "inviting", "serene", "smiling", "smile", "comfortable", "friendly", "tranquil"),
    "action": ("sits", "sitting", "seated", "stands", "standing", "holds", "holding", "walks",
               "walking", "rides", "riding", "eating", "watching", "looking", "waiting",
               "running", "playing", "resting", "enjoying", "reaching", "leaning", "lounging"),
}  # fmt: skip


# Sentences about the task instead of the photo, collected while reading the answers.
_ABOUT_THE_TASK = re.compile(
    r"objects detected|detected objects|no other (?:objects|elements)|no additional|"
    r"without additional|listed items|is numbered|only objects|only figure"
)


def _pattern(phrases: Iterable[str]) -> re.Pattern[str]:
    # The longest phrase wins, so "hot dog" is never read as "dog".
    ordered = sorted(phrases, key=len, reverse=True)
    return re.compile(rf"\b(?:{'|'.join(map(re.escape, ordered))})\b")


def _phrases(label: str) -> set[str]:
    plural = count_phrase(label, 2).removeprefix("2 ").removeprefix("pairs of ")
    return {label, plural, *_SYNONYMS.get(label, ())}


_LABEL_BY_PHRASE = {phrase: label for label in LABELS for phrase in _phrases(label)}
_OBJECTS = _pattern(_LABEL_BY_PHRASE)
_DETAILS = {kind: _pattern(words) for kind, words in DETAIL_WORDS.items()}


def mentioned_objects(text: str) -> set[str]:
    """Return the labels of the COCO objects that the text names."""
    labels = {_LABEL_BY_PHRASE[phrase] for phrase in _OBJECTS.findall(_normalize(text))}
    if "teddy bear" in labels:
        # After "a teddy bear", the words "the bear" mean the same toy.
        labels.discard("bear")
    return labels


def share_mentioned(text: str, labels: Collection[str]) -> float:
    """Return the share of the given kinds of object that the text names."""
    kinds = set(labels)
    return len(kinds & mentioned_objects(text)) / len(kinds) if kinds else 0.0


def added_details(text: str) -> dict[str, list[str]]:
    """Return the detail words of each kind, ignoring the names of objects."""
    rest = _OBJECTS.sub(" ", _normalize(text))
    return {kind: pattern.findall(rest) for kind, pattern in _DETAILS.items()}


def talks_about_the_task(text: str) -> bool:
    """Tell whether the answer repeats its instructions instead of describing."""
    return _ABOUT_THE_TASK.search(_normalize(text)) is not None


def count_words(text: str) -> int:
    return len(text.split())


def _normalize(text: str) -> str:
    return re.sub(r"[\u2010\u2011]", "-", text).lower()
