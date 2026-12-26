"""Lets the browser carry the detected objects between the two steps.

The server stores nothing. The signature proves that the list came from our own
detector, so nobody can send their own text to the language model.
"""

from dataclasses import astuple

from itsdangerous import BadSignature, URLSafeTimedSerializer

from image_descriptor.detection import Box, DetectedObject
from image_descriptor.errors import ImageDescriptorError

VALID_SECONDS = 15 * 60


class InvalidTicketError(ImageDescriptorError):
    """The ticket is too old or was not made by this server."""


class TicketOffice:
    def __init__(self, secret_key: str) -> None:
        self._serializer = URLSafeTimedSerializer(secret_key, salt="detected-objects")

    def issue(self, objects: tuple[DetectedObject, ...]) -> str:
        return self._serializer.dumps(
            [(item.label, round(item.confidence, 3), astuple(item.box)) for item in objects]
        )

    def read(self, ticket: object) -> tuple[DetectedObject, ...]:
        if not isinstance(ticket, str):
            raise InvalidTicketError("Send the photo first.")
        try:
            items = self._serializer.loads(ticket, max_age=VALID_SECONDS)
        except BadSignature as error:  # also raised when the ticket is too old
            raise InvalidTicketError("This photo is too old. Send it again.") from error
        return tuple(
            DetectedObject(label, confidence, Box(*box)) for label, confidence, box in items
        )
