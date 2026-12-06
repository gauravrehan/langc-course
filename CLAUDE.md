# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

The full project guide for all AI agents is in `AGENTS.md`, imported below. Follow it, including its ground rules. Only Claude Code-specific notes are kept in this file.

@AGENTS.md

## Claude Code specifics

- **Permissions:** `.claude/settings.json` denies Read, Edit and Write on `learn/**` and on any stray `.env`. Those rules don't cover Bash, so also never `cat`, `grep`, `sed` or otherwise touch `learn/` from the shell, and never print `MONGODB_URI`.
- **The hidden prompt:** `run.py` and `pat.seed` ask for the MongoDB connection string interactively, which you can't answer. For live runs, use `uv run python run.py --in-memory --port 8765`. When MongoDB is needed (for example seeding), ask the user to run the command in their own terminal.
- **Live runs:**
  - Start long-running processes (`ollama serve`, `uvicorn`) as background tasks and on a spare port (e.g. `--port 8765`).
  - Wait for readiness with `curl --retry 30 --retry-connrefused --retry-delay 1`, not `sleep`.
  - Stop any process you started before finishing.
- **MongoDB writes:** `uv run python -m pat.seed` replaces the `pat_*` collections in the user's MongoDB. It needs the connection string, so the user runs it.
- **Commits:** follow the git ground rules in `AGENTS.md`, and use the commit attribution given in the session.
