"""Stand-ins for the slow or external parts."""

import io

from PIL import Image

from image_descriptor.detection import Box, DetectedObject
from image_descriptor.prompts import Prompt


def photo_bytes(size: tuple[int, int] = (64, 48), image_format: str = "JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "teal").save(buffer, image_format)
    return buffer.getvalue()


def found(label: str, confidence: float = 0.9, box: Box | None = None) -> DetectedObject:
    return DetectedObject(label, confidence, box or Box(0.1, 0.1, 0.5, 0.5))


class FakeDetector:
    def __init__(self, *objects: DetectedObject) -> None:
        self.objects = list(objects)

    def detect(self, photo: Image.Image) -> list[DetectedObject]:
        return self.objects


class FakeLanguageModel:
    def __init__(self, answer: str = "A calm scene.") -> None:
        self.answer = answer
        self.prompts: list[Prompt] = []

    def generate(self, prompt: Prompt) -> str:
        self.prompts.append(prompt)
        return self.answer
