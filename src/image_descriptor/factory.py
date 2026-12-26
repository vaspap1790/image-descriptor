"""Connects the real parts of the application."""

from pathlib import Path

import httpx

from image_descriptor.config import Settings
from image_descriptor.describer import ImageDescriber
from image_descriptor.detection import DFineDetector
from image_descriptor.llm import ChatCompletionsModel
from image_descriptor.model_files import DFINE_SMALL, ensure_model
from image_descriptor.prompts import PromptBuilder

LLM_TIMEOUT = httpx.Timeout(20.0, connect=5.0)
DOWNLOAD_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


def download_detector(models_dir: Path) -> Path:
    with httpx.Client(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True) as client:
        return ensure_model(DFINE_SMALL, models_dir, client)


def build_detector(settings: Settings) -> DFineDetector:
    return DFineDetector.from_file(download_detector(settings.models_dir))


def build_language_model(settings: Settings, client: httpx.Client) -> ChatCompletionsModel:
    """The caller owns the client, which stays open for the life of the model."""
    return ChatCompletionsModel(
        client,
        base_url=settings.base_url,
        api_key=settings.api_key,
        model=settings.language_model,
    )


def build_describer(
    settings: Settings, client: httpx.Client, build_prompt: PromptBuilder
) -> ImageDescriber:
    return ImageDescriber(
        build_detector(settings), build_language_model(settings, client), build_prompt
    )
