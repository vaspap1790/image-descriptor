"""The Flask application: one page and two steps, objects first and then the text."""

import logging
from http import HTTPStatus
from ipaddress import IPv6Address, ip_address, ip_network

from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from image_descriptor.describer import NOTHING_FOUND, ImageDescriber
from image_descriptor.detection import DetectedObject
from image_descriptor.errors import (
    ImageDescriptorError,
    InvalidImageError,
    LanguageModelAuthError,
    LanguageModelBusyError,
    LanguageModelError,
    LanguageModelTimeoutError,
)
from image_descriptor.images import MAX_BYTES
from image_descriptor.web.limits import BusyError, PhotoQueue, RequestLimiter
from image_descriptor.web.tickets import InvalidTicketError, TicketOffice

logger = logging.getLogger(__name__)

# The form around the photo needs a little space too.
MAX_REQUEST_BYTES = MAX_BYTES + 64 * 1024
# One home or phone usually owns all the IPv6 addresses that share these first bits.
IPV6_NETWORK_BITS = 64

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob:; object-src 'none'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


# The first matching class decides, so the special cases come first.
STATUS_OF_ERROR: tuple[tuple[type[ImageDescriptorError], HTTPStatus], ...] = (
    (InvalidImageError, HTTPStatus.BAD_REQUEST),
    (InvalidTicketError, HTTPStatus.GONE),
    (BusyError, HTTPStatus.TOO_MANY_REQUESTS),
    (LanguageModelBusyError, HTTPStatus.SERVICE_UNAVAILABLE),
    (LanguageModelTimeoutError, HTTPStatus.GATEWAY_TIMEOUT),
    (LanguageModelError, HTTPStatus.BAD_GATEWAY),
)


def create_app(
    describer: ImageDescriber,
    *,
    secret_key: str,
    limiter: RequestLimiter,
    queue: PhotoQueue,
    visitor_header: str | None = None,
) -> Flask:
    """Build the application.

    Behind a proxy every request seems to come from the proxy. Then visitor_header names
    the header with the visitor's address; use one that the proxy always overwrites.
    """
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    tickets = TicketOffice(secret_key)

    @app.get("/")
    def show_page() -> str:
        return render_template("index.html")

    @app.get("/health")
    def report_health() -> Response:
        return jsonify(status="ok")

    @app.post("/photos")
    def find_objects() -> Response:
        _check_limit(limiter, visitor_header)
        upload = request.files.get("photo")
        if upload is None:
            raise InvalidImageError("Choose a photo first.")
        with queue.turn():
            objects = describer.find_objects(upload.read())
        if not objects:
            return jsonify(objects=[], text=NOTHING_FOUND)
        return jsonify(objects=[_for_page(item) for item in objects], ticket=tickets.issue(objects))

    @app.post("/descriptions")
    def write_description() -> Response:
        _check_limit(limiter, visitor_header)
        body = request.get_json(silent=True)
        objects = tickets.read(body.get("ticket") if isinstance(body, dict) else None)
        return jsonify(text=describer.write_text(objects).text)

    @app.after_request
    def add_security_headers(response: Response) -> Response:
        response.headers.update(SECURITY_HEADERS)
        return response

    app.register_error_handler(ImageDescriptorError, _explain_expected_error)
    app.register_error_handler(HTTPException, _explain_http_error)
    app.register_error_handler(Exception, _explain_unexpected_error)
    return app


def _check_limit(limiter: RequestLimiter, visitor_header: str | None) -> None:
    if not limiter.allows(_visitor_address(visitor_header)):
        raise BusyError("You sent many photos in a short time. Try again in a few minutes.")


def _visitor_address(header: str | None) -> str:
    connected = request.remote_addr or "unknown"
    if header is None:
        return connected
    try:
        address = ip_address(request.headers.get(header, "").strip())
    except ValueError:
        return connected
    if isinstance(address, IPv6Address):
        return str(ip_network((address, IPV6_NETWORK_BITS), strict=False))
    return str(address)


def _for_page(item: DetectedObject) -> dict[str, object]:
    box = item.box
    return {
        "label": item.label,
        "confidence": round(item.confidence, 2),
        "box": [round(edge, 4) for edge in (box.left, box.top, box.right, box.bottom)],
    }


def _explain_expected_error(error: ImageDescriptorError) -> tuple[Response, HTTPStatus]:
    status = next(
        (status for kind, status in STATUS_OF_ERROR if isinstance(error, kind)),
        HTTPStatus.INTERNAL_SERVER_ERROR,
    )
    if status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        logger.warning("%s: %s", type(error).__name__, error)
    message = str(error)
    if isinstance(error, LanguageModelAuthError):
        # The visitor cannot do anything about our key.
        message = "The description service is not available right now."
    return jsonify(error=message), status


def _explain_http_error(error: HTTPException) -> tuple[Response, int]:
    message = "This page does not exist or cannot be used like this."
    if isinstance(error, RequestEntityTooLarge):
        message = f"The photo is larger than {MAX_BYTES // 1024**2} MB."
    return jsonify(error=message), error.code or HTTPStatus.INTERNAL_SERVER_ERROR


def _explain_unexpected_error(error: Exception) -> tuple[Response, HTTPStatus]:
    logger.error("Unexpected error", exc_info=error)
    return jsonify(error="Something went wrong on our side."), HTTPStatus.INTERNAL_SERVER_ERROR
