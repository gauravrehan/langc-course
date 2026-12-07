"""Central logging setup for the whole app (standard library only).

- Console and, by default, a rotating file `logs/app.log` (5 MB x 5 files).
- Every line carries the id of the HTTP request that produced it, so one
  request's logs can be found with `grep <request id> logs/app.log`. The id is
  also returned in the `X-Request-ID` response header and in error bodies.
- Settings come from environment variables, which `run.py` sets from its
  command-line options:

    LOG_LEVEL   INFO (default, everything) | WARNING | ERROR
    LOG_FILE    path of the log file (default logs/app.log); empty to disable
    LOG_FORMAT  text (default) | json

Everything is logged at INFO, including every LLM request and raw answer in
full. Secrets (the MongoDB connection string) are never logged.
"""

import json
import logging
import logging.config
import os
from contextvars import ContextVar
from pathlib import Path
from typing import Any

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

DEFAULT_LOG_FILE = "logs/app.log"
TEXT_FORMAT = "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s"


class RequestIdFilter(logging.Filter):
    """Adds the current request id (or "-" outside a request) to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line, for log tools."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "requestId": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def settings_from_env() -> dict[str, str]:
    return {
        "level": os.getenv("LOG_LEVEL", "INFO").upper(),
        "file": os.getenv("LOG_FILE", DEFAULT_LOG_FILE),
        "format": os.getenv("LOG_FORMAT", "text").lower(),
    }


def build_config(level: str | None = None, log_file: str | None = None, fmt: str | None = None) -> dict[str, Any]:
    """A logging.config.dictConfig dict. Also usable as uvicorn's `log_config`."""
    env = settings_from_env()
    level = (level or env["level"]).upper()
    log_file = env["file"] if log_file is None else log_file
    fmt = (fmt or env["format"]).lower()

    formatter = {"()": JsonFormatter} if fmt == "json" else {"format": TEXT_FORMAT}
    handlers: dict[str, Any] = {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
            "filters": ["request_id"],
            "stream": "ext://sys.stderr",
        },
    }
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "formatter": "default",
            "filters": ["request_id"],
            "filename": log_file,
            "maxBytes": 5 * 1024 * 1024,
            "backupCount": 5,
            "encoding": "utf-8",
        }
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "filters": {"request_id": {"()": RequestIdFilter}},
        "formatters": {"default": formatter},
        "handlers": handlers,
        "root": {"level": level, "handlers": list(handlers)},
        "loggers": {
            # Uvicorn's own messages go through the same handlers and format.
            "uvicorn": {"handlers": [], "propagate": True},
            "uvicorn.error": {"handlers": [], "propagate": True},
            # The app logs every request itself (with id and duration).
            "uvicorn.access": {"handlers": [], "propagate": False},
            # Libraries that would otherwise log every HTTP call or heartbeat.
            "httpx": {"level": "WARNING"},
            "httpcore": {"level": "WARNING"},
            "pymongo": {"level": "WARNING"},
            "multipart": {"level": "WARNING"},
        },
    }


def setup_logging(level: str | None = None, log_file: str | None = None, fmt: str | None = None) -> dict[str, str]:
    """Apply the logging configuration. Safe to call more than once."""
    config = build_config(level, log_file, fmt)
    logging.config.dictConfig(config)
    return {
        "level": config["root"]["level"],
        "file": config["handlers"].get("file", {}).get("filename", "") or "(none)",
        "format": "json" if "()" in config["formatters"]["default"] else "text",
    }
