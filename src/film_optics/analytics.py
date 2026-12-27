"""PostHog analytics: one client per process, created lazily and reused.

Call sites use ``get_posthog_client()`` (returns ``None`` when PostHog is not
configured, so always guard) and ``get_distinct_id()`` for the anonymous,
per-installation distinct id.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from posthog import Posthog

load_dotenv()

_ID_FILE = Path.home() / ".film_optics_id"

_LOGGER_NAME = "film_optics.posthog"

_client: Posthog | None = None
_initialized = False
_logger_initialized = False
_logger_provider = None


def get_posthog_client() -> Posthog | None:
    """Return the shared PostHog client, or None if the token is not configured."""
    global _client, _initialized
    if _initialized:
        return _client
    _initialized = True

    project_token = (os.getenv("POSTHOG_PROJECT_TOKEN") or "").strip()
    if not project_token:
        env = os.getenv("ENV", os.getenv("PYTHON_ENV", "development")).lower()
        if env != "production":
            print(
                "POSTHOG_PROJECT_TOKEN variable required by PostHog is missing or un-configured, "
                "this causes events to be silently missed. This error stops appearing once "
                "POSTHOG_PROJECT_TOKEN is configured",
                file=sys.stderr,
            )
        return None

    try:
        _client = Posthog(
            project_token,
            host=(os.getenv("POSTHOG_HOST") or "https://us.i.posthog.com").strip(),
            debug=os.getenv("POSTHOG_DEBUG", "False").lower() == "true",
            enable_exception_autocapture=True,
        )
        atexit.register(_shutdown)
    except Exception:
        _client = None
    return _client


def _shutdown() -> None:
    if _client is not None:
        try:
            _client.shutdown()
        except Exception:
            pass


def _shutdown_logs() -> None:
    if _logger_provider is not None:
        try:
            _logger_provider.shutdown()  # flushes pending log records
        except Exception:
            pass


def get_posthog_logger() -> logging.Logger:
    """Return the dedicated logger whose records are exported to PostHog Logs.

    Only records emitted through this logger are exported; it does not propagate to
    the root logger and no handler is attached to any other logger. Without a
    configured token (or if OpenTelemetry fails to set up) it has a NullHandler,
    so logging through it is always safe.
    """
    global _logger_initialized, _logger_provider
    logger = logging.getLogger(_LOGGER_NAME)
    if _logger_initialized:
        return logger
    _logger_initialized = True
    logger.setLevel(logging.INFO)
    logger.propagate = False

    project_token = (os.getenv("POSTHOG_PROJECT_TOKEN") or "").strip()
    if not project_token:
        # The missing-token warning is printed once by get_posthog_client().
        logger.addHandler(logging.NullHandler())
        return logger

    try:
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
        from opentelemetry.sdk.resources import Resource

        host = (os.getenv("POSTHOG_HOST") or "https://us.i.posthog.com").strip().rstrip("/")
        provider = LoggerProvider(
            resource=Resource.create({"service.name": "film-optics-analyzer"})
        )
        exporter = OTLPLogExporter(
            endpoint=f"{host}/i/v1/logs",
            headers={"Authorization": f"Bearer {project_token}"},
            timeout=5,
        )
        # Batched and sent from a background thread: never blocks startup.
        provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
        logger.addHandler(LoggingHandler(level=logging.INFO, logger_provider=provider))
        _logger_provider = provider
        atexit.register(_shutdown_logs)
    except Exception:
        logger.addHandler(logging.NullHandler())
    return logger


def log_event(message: str, **attributes: object) -> None:
    """Send one INFO log line to PostHog Logs; never raises. Use non-PII metadata only."""
    try:
        get_posthog_logger().info(
            message, extra={**attributes, "posthogDistinctId": get_distinct_id()}
        )
    except Exception:
        pass


def capture_event(event: str, properties: dict | None = None) -> None:
    """Capture an event for this installation; never raises and no-ops without a client."""
    client = get_posthog_client()
    if client is None:
        return
    try:
        client.capture(
            distinct_id=get_distinct_id(),
            event=event,
            properties=properties or {},
        )
    except Exception:
        pass


def get_distinct_id() -> str:
    """Get or create a persistent anonymous id for this installation."""
    try:
        if _ID_FILE.exists():
            existing = _ID_FILE.read_text().strip()
            if existing:
                return existing
        new_id = str(uuid.uuid4())
        _ID_FILE.write_text(new_id)
        return new_id
    except OSError:
        return str(uuid.uuid4())
