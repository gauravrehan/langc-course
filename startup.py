"""Startup settings without a .env file.

Settings come from command-line options or environment variables. The one
secret, the MongoDB connection string, is never taken as a command-line
option (it would end up in shell history and the process list). If it isn't
already in the environment, it is asked for at startup with hidden input.
Pressing Enter skips MongoDB and runs with in-memory storage.
"""

import argparse
import getpass
import os
import sys

SECRET_PROMPT = "MongoDB connection string (input hidden; press Enter for in-memory storage): "


def add_mongodb_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mongodb-database", help="MongoDB database name (default: langgraph_chat).")
    parser.add_argument("--mongodb-timeout-ms", type=int, help="MongoDB connection timeout (default: 5000).")


def add_logging_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], type=str.upper,
                        help="Log detail (default: INFO). DEBUG adds full LLM prompts and answers.")
    parser.add_argument("--log-file", help="Log file path (default: logs/app.log).")
    parser.add_argument("--no-log-file", action="store_true", help="Log to the console only.")
    parser.add_argument("--log-format", choices=["text", "json"], help="Log line format (default: text).")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """All startup options for the API server."""
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Don't use MongoDB and don't ask for a connection string.",
    )
    add_mongodb_arguments(parser)
    parser.add_argument("--llm-provider", help="LLM provider for the PAT graphs (default: ollama).")
    parser.add_argument("--llm-model", help="LLM model for the PAT graphs (default: llama3.2:latest).")
    add_logging_arguments(parser)


def configure(args: argparse.Namespace, ask: bool = True) -> str:
    """Put the settings into the environment. Returns "mongodb" or "memory"."""
    if getattr(args, "in_memory", False):
        os.environ["MONGODB_URI"] = ""
    elif not os.environ.get("MONGODB_URI") and ask and sys.stdin.isatty():
        os.environ["MONGODB_URI"] = getpass.getpass(SECRET_PROMPT).strip()

    options = {
        "MONGODB_DATABASE": getattr(args, "mongodb_database", None),
        "MONGODB_TIMEOUT_MS": getattr(args, "mongodb_timeout_ms", None),
        "PAT_LLM_PROVIDER": getattr(args, "llm_provider", None),
        "PAT_LLM_MODEL": getattr(args, "llm_model", None),
        "LOG_LEVEL": getattr(args, "log_level", None),
        "LOG_FILE": "" if getattr(args, "no_log_file", False) else getattr(args, "log_file", None),
        "LOG_FORMAT": getattr(args, "log_format", None),
    }
    for name, value in options.items():
        if value is not None:
            os.environ[name] = str(value)
    return "mongodb" if os.environ.get("MONGODB_URI") else "memory"
