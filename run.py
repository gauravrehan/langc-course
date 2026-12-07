"""Start the API.

    uv run python run.py                 # asks for the MongoDB connection string (hidden)
    uv run python run.py --in-memory     # no MongoDB, no question
    uv run python run.py --reload --port 8001
    uv run python run.py --log-level WARNING  # only problems (INFO logs everything, LLM calls included)

If MONGODB_URI is already set in the environment, it is used without asking.
"""

import argparse
import logging
import os

import uvicorn

from llm_service import llm_model, llm_provider
from logging_config import build_config, setup_logging
from startup import add_arguments, configure

logger = logging.getLogger("run")


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the langc-course API.")
    add_arguments(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Restart on code changes (development).")
    args = parser.parse_args()

    storage = configure(args)
    log_settings = setup_logging()
    logger.info(
        "Starting API on http://%s:%d (reload=%s); storage=%s; database=%s; "
        "LLM (chat + PAT)=%s/%s; logs: level=%s file=%s format=%s",
        args.host, args.port, args.reload,
        "MongoDB" if storage == "mongodb" else "in memory (lost on restart)",
        os.getenv("MONGODB_DATABASE", "langgraph_chat") if storage == "mongodb" else "-",
        llm_provider(), llm_model(),
        log_settings["level"], log_settings["file"], log_settings["format"],
    )
    # The reloader's worker processes inherit these environment variables, and
    # uvicorn applies the same logging configuration in each of them.
    uvicorn.run(
        "chat:app", host=args.host, port=args.port, reload=args.reload, log_config=build_config()
    )


if __name__ == "__main__":
    main()
