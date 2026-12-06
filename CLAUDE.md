# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

The full project guide for all AI agents is in `AGENTS.md`, imported below. Follow it, including its ground rules. Only Claude Code-specific notes are kept in this file.

@AGENTS.md

## Claude Code specifics

- **Permissions:** `.claude/settings.json` denies Read, Edit and Write on `learn/**` and on `.env`. Those rules don't cover Bash, so also never `cat`, `grep`, `sed` or otherwise touch `learn/` or print `.env` values from the shell. To check whether a setting is configured, test for its presence without printing it, e.g. `uv run python -c "import os; from dotenv import load_dotenv; load_dotenv(); print(bool(os.getenv('MONGODB_URI')))"`.
- **Live runs:**
  - Start long-running processes (`ollama serve`, `uvicorn`) as background tasks and on a spare port (e.g. `--port 8765`).
  - Wait for readiness with `curl --retry 30 --retry-connrefused --retry-delay 1`, not `sleep`.
  - Stop any process you started before finishing.
- **MongoDB writes:** `uv run python -m pat.seed` writes to the user's MongoDB, replacing the `pat_*` collections only. It's fine when a task calls for it; say that you ran it.
- **Commits:** follow the git ground rules in `AGENTS.md`, and use the commit attribution given in the session.
