"""The heart of the application: photo in, objects and description out."""

from dataclasses import dataclass

from image_descriptor.detection import DetectedObject, ObjectDetector
from image_descriptor.images import load_photo
from image_descriptor.llm import LanguageModel
from image_descriptor.prompts import PromptBuilder

NOTHING_FOUND = "I did not recognise any object in this photo, so I cannot describe it."


@dataclass(frozen=True, slots=True)
class Description:
    objects: tuple[DetectedObject, ...]
    text: str


class ImageDescriber:
    def __init__(
        self, detector: ObjectDetector, language_model: LanguageModel, build_prompt: PromptBuilder
    ) -> None:
        self._detector = detector
        self._language_model = language_model
        self._build_prompt = build_prompt

    def describe(self, data: bytes) -> Description:
        """Describe an uploaded photo, or raise an ImageDescriptorError."""
        return self.write_text(self.find_objects(data))

    def find_objects(self, data: bytes) -> tuple[DetectedObject, ...]:
        return tuple(self._detector.detect(load_photo(data)))

    def write_text(self, objects: tuple[DetectedObject, ...]) -> Description:
        if not objects:
            # With an empty list the language model could only invent something.
            return Description(objects, NOTHING_FOUND)
        return Description(objects, self._language_model.generate(self._build_prompt(objects)))
