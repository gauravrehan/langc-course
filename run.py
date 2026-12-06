"""Start the API.

    uv run python run.py                 # asks for the MongoDB connection string (hidden)
    uv run python run.py --in-memory     # no MongoDB, no question
    uv run python run.py --reload --port 8001

If MONGODB_URI is already set in the environment, it is used without asking.
"""

import argparse

import uvicorn

from startup import add_arguments, configure


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the langc-course API.")
    add_arguments(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Restart on code changes (development).")
    args = parser.parse_args()

    storage = configure(args)
    print(f"Storage: {'MongoDB' if storage == 'mongodb' else 'in memory (lost on restart)'}")
    # The reloader's worker processes inherit these environment variables.
    uvicorn.run("chat:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
