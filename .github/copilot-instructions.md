# Copilot instructions

Read `AGENTS.md` in the repository root before making changes. It is the full guide to this project: architecture, commands, testing, how to make common changes, and gotchas.

Rules that always apply:

- **`learn/` is off-limits.** Don't read, reference, suggest from, or change anything in it.
- **No `.env` files.** The MongoDB connection string is entered at startup (hidden prompt). Never write it into code, docs, tests or commands, and don't reintroduce `python-dotenv`. Stage files by name.
- **PAT data is synthetic only.** No real records, names or firm branding.
- **In `pat/`, the LLM reasons and code computes.** Every number comes from code; LLM output goes through `pat/guards.py` and `policy_check`, with a code fallback.
- **Tests must run offline:** `uv run python -m unittest discover -s tests`. New LLM call sites go through `pat/llm.py` and get a fake in `tests/pat_fakes.py`.
- **Keep docs in sync:** `README.md`, `docs/pat_workflows.md` and `langgraph_workflow.mmd`.
