"""Starts the web application: uv run image-descriptor-web"""

import logging
import os
import secrets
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
from image_descriptor.web.limits import RequestLimiter

# One photo needs two requests, so this is ten photos in ten minutes.
REQUESTS_PER_VISITOR = 20
PERIOD_SECONDS = 600
THREADS = 8


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv(Path(".env"))
    host = os.environ.get("HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("PORT", "8000"))
        settings = Settings.from_env(os.environ)
        with httpx.Client(timeout=LLM_TIMEOUT) as client:
            app = create_app(
                build_describer(settings, client, PROMPT_STYLES[DEFAULT_STYLE]),
                # A new key at every start only makes unfinished photos expire.
                secret_key=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
                limiter=RequestLimiter(REQUESTS_PER_VISITOR, PERIOD_SECONDS),
                visitor_header=os.environ.get("VISITOR_IP_HEADER", "").strip() or None,
            )
            print(f"Open http://{host}:{port} (press Ctrl+C to stop)", flush=True)
            waitress.serve(app, host=host, port=port, threads=THREADS)
    except ImageDescriptorError as error:
        sys.exit(f"Error: {error}")
    except ValueError:
        sys.exit("Error: PORT must be a number.")


if __name__ == "__main__":
    main()
