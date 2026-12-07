# Copilot instructions

Read `AGENTS.md` in the repository root before making changes. It is the full guide to this project: architecture, commands, testing, how to make common changes, and gotchas.

Rules that always apply:

- **`learn/` is off-limits.** Don't read, reference, suggest from, or change anything in it.
- **No `.env` files.** The MongoDB connection string is entered at startup (hidden prompt). Never write it into code, docs, tests or commands, and don't reintroduce `python-dotenv`. Stage files by name.
- **PAT data is synthetic only.** No real records, names or firm branding.
- **In `pat/`, the LLM reasons and code computes.** Every number comes from code, and LLM output is checked by `pat/guards.py` and `policy_check`.
- **No fallbacks.** Never substitute code-written text or defaults for an LLM answer. An unreachable LLM raises `LLMUnavailableError` (503); an answer that keeps failing its checks raises `LLMOutputError` (502) after `llm_service.call_with_retries` retries. Don't catch these in graph nodes.
- **Tests must run offline:** `uv run python -m unittest discover -s tests`. New LLM call sites go through `pat/llm.py` and get a fake in `tests/pat_fakes.py`.
- **Keep docs in sync:** `README.md`, `docs/pat_workflows.md` and `langgraph_workflow.mmd`.
- **One LLM setting:** chat and PAT share the model from `llm_service.create_chat_model()`, chosen with `--llm-provider` / `--llm-model` (default `qwen2.5:1.5b`). Never hard-code a model name elsewhere.
- **Logging:** use `logger = logging.getLogger(__name__)`; configuration lives only in `logging_config.py`. Never log connection strings. Everything else, including full LLM prompts and answers, is logged at INFO; don't add DEBUG-only logs.
