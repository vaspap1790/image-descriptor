"""Starts the web application: uv run image-descriptor-web"""

import logging
import os
import sys
from pathlib import Path

import httpx
import waitress
from dotenv import load_dotenv

from image_descriptor.config import Settings
from image_descriptor.errors import ImageDescriptorError
from image_descriptor.factory import LLM_TIMEOUT, build_describer
from image_descriptor.prompts import DEFAULT_STYLE, PROMPT_STYLES
from image_descriptor.web.app import create_app
from image_descriptor.web.limits import PhotoQueue, RequestLimiter
from image_descriptor.web.settings import WebSettings

# One photo needs two requests, so this is ten photos in ten minutes.
REQUESTS_PER_VISITOR = 20
PERIOD_SECONDS = 600
# Waiting photos keep a thread busy, so some threads must stay free for other requests.
THREADS = 12
PHOTOS_AT_ONCE = 5
LONGEST_QUEUE_SECONDS = 45.0


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv(Path(".env"))
    try:
        web = WebSettings.from_env(os.environ)
        settings = Settings.from_env(os.environ)
        with httpx.Client(timeout=LLM_TIMEOUT) as client:
            app = create_app(
                build_describer(settings, client, PROMPT_STYLES[DEFAULT_STYLE]),
                secret_key=web.secret_key,
                limiter=RequestLimiter(REQUESTS_PER_VISITOR, PERIOD_SECONDS),
                queue=PhotoQueue(PHOTOS_AT_ONCE, LONGEST_QUEUE_SECONDS),
                visitor_header=web.visitor_header,
            )
            print(f"Open http://{web.host}:{web.port} (press Ctrl+C to stop)", flush=True)
            waitress.serve(app, host=web.host, port=web.port, threads=THREADS)
    except ImageDescriptorError as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
