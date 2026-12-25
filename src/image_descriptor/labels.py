"""The 80 everyday objects of the COCO dataset, in the detector's order.

The names are COCO's official ones, except "hair dryer" (COCO writes "hair drier").
"""

LABELS: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair dryer",
    "toothbrush",
)  # fmt: skip

_IRREGULAR_PLURALS = {
    "person": "people",
    "sheep": "sheep",
    "skis": "pairs of skis",
    "scissors": "pairs of scissors",
    "knife": "knives",
    "mouse": "computer mice",
}
_CLEARER_SINGULARS = {
    "skis": "pair of skis",
    "scissors": "pair of scissors",
    "mouse": "computer mouse",
}


def count_phrase(label: str, count: int) -> str:
    """Return for example "1 cat", "2 benches" or "3 people"."""
    if count == 1:
        return f"1 {_CLEARER_SINGULARS.get(label, label)}"
    plural = _IRREGULAR_PLURALS.get(label)
    if plural is None:
        plural = label + ("es" if label.endswith(("s", "ch", "sh", "x")) else "s")
    return f"{count} {plural}"
