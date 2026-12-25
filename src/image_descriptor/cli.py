"""Command line: describe one or more photos."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
from dotenv import load_dotenv

from image_descriptor.config import Settings
from image_descriptor.describer import ImageDescriber
from image_descriptor.errors import ImageDescriptorError
from image_descriptor.factory import LLM_TIMEOUT, build_describer
from image_descriptor.prompts import DEFAULT_STYLE, PROMPT_STYLES, list_objects


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="image-descriptor", description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path, help="JPEG, PNG or WebP files")
    parser.add_argument(
        "--prompt",
        choices=PROMPT_STYLES,
        default=DEFAULT_STYLE,
        help="how to ask the language model",
    )
    options = parser.parse_args(arguments)
    photos: list[Path] = options.photos

    load_dotenv(Path(".env"))
    try:
        settings = Settings.from_env(os.environ)
        with httpx.Client(timeout=LLM_TIMEOUT) as client:
            describer = build_describer(settings, client, PROMPT_STYLES[options.prompt])
            results = [describe_file(describer, photo) for photo in photos]
    except ImageDescriptorError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0 if all(results) else 1


def describe_file(describer: ImageDescriber, photo: Path) -> bool:
    """Print the result of one photo; return False if it failed."""
    print(f"\n{photo.name}")
    try:
        result = describer.describe(photo.read_bytes())
    except OSError:
        print("  Error: the file cannot be read.", file=sys.stderr)
        return False
    except ImageDescriptorError as error:
        print(f"  Error: {error}", file=sys.stderr)
        return False
    print(f"  Objects: {list_objects(result.objects) or 'none'}")
    print(f"  Description: {result.text}")
    return True
