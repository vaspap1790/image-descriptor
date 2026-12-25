"""Errors the application can explain to the person using it.

The message of every error is safe to show: it never holds a key, a file path or
a raw answer from another service.
"""


class ImageDescriptorError(Exception):
    """Base class of every expected error."""


class ConfigurationError(ImageDescriptorError):
    """A setting is missing or wrong."""


class InvalidImageError(ImageDescriptorError):
    """The uploaded file is not a photo we can use."""


class ModelFileError(ImageDescriptorError):
    """The detector file could not be downloaded or is damaged."""


class DetectionError(ImageDescriptorError):
    """The detector failed on a valid photo."""


class LanguageModelError(ImageDescriptorError):
    """The language model gave no usable answer."""


class LanguageModelAuthError(LanguageModelError):
    """The service rejected the API key."""


class LanguageModelBusyError(LanguageModelError):
    """The free request limit is used up for now."""


class LanguageModelTimeoutError(LanguageModelError):
    """The service took too long or could not be reached."""


class EmptyDescriptionError(LanguageModelError):
    """The service answered without any text."""
