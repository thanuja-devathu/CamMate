"""One logging configuration for the whole backend: console + size-rotated file, same format.

Line format:  2025-01-31T14:05:09+0000 INFO  [monitor] message
Levels are INFO / WARN / ERROR / FATAL (Python's WARNING and CRITICAL, renamed for readability).
"""
import logging
import sys
from logging.handlers import RotatingFileHandler

from .config import Settings

LOG_FILE_NAME = "app.log"
LOG_FORMAT = "%(asctime)s %(levelname)-5s [%(name)s] %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
_HANDLER_TAG = "camera-monitor"
# Libraries whose INFO output would leak secrets (Telegram bot tokens are part of request URLs) or flood the log.
_QUIET_LIBRARIES = ("httpx", "httpcore", "urllib3")

logging.addLevelName(logging.WARNING, "WARN")
logging.addLevelName(logging.CRITICAL, "FATAL")


def setup_logging(settings: Settings) -> logging.Logger:
    """Install the console and rotating-file handlers on the root logger (safe to call repeatedly)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_tag", None) == _HANDLER_TAG:
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    file_problem = None
    try:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(
            settings.log_dir / LOG_FILE_NAME,
            maxBytes=settings.log_max_mb * 1024 * 1024,
            backupCount=settings.log_backup_count,
            encoding="utf-8",
        ))
    except OSError as error:
        file_problem = f"Cannot write logs to {settings.log_dir} ({error.strerror}); logging to the console only"

    for handler in handlers:
        handler.setFormatter(formatter)
        handler._tag = _HANDLER_TAG  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(settings.log_level)

    # Route uvicorn through the same handlers instead of its own differently-formatted ones.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    for name in _QUIET_LIBRARIES:
        logging.getLogger(name).setLevel(logging.WARNING)
    # One access-log line per request (the dashboard polls constantly) would drown the log; show them only for DEBUG.
    logging.getLogger("uvicorn.access").setLevel(logging.DEBUG if settings.log_level == "DEBUG" else logging.WARNING)

    logger = logging.getLogger("app")
    if file_problem:
        logger.warning(file_problem)
    return logger
