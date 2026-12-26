"""Downloads the detector before the application starts, for example while a server is built.

Run it with: uv run python -m image_descriptor.download_model
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from image_descriptor.config import models_dir_from
from image_descriptor.errors import ImageDescriptorError
from image_descriptor.factory import download_detector


def main() -> None:
    load_dotenv(Path(".env"))
    try:
        path = download_detector(models_dir_from(os.environ))
    except ImageDescriptorError as error:
        sys.exit(f"Error: {error}")
    print(f"The detector is ready: {path}")


if __name__ == "__main__":
    main()
