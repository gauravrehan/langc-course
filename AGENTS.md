# AGENTS.md

Guide for AI coding agents (Claude Code, Codex, Cursor, Copilot and others) working in this repository. This is the single source of truth for agents; `CLAUDE.md` imports it. Human-facing setup instructions are in `README.md`.

## Ground rules

These apply to every task.

### 1. `learn/` is off-limits

`learn/` holds personal LangGraph/LangChain learning scripts. It is unrelated to the app and nothing imports it.

- Do not read, search, open or index any file under `learn/`, including through shell commands such as `cat`, `grep`, `sed` or `find`.
- Do not use its contents as context or examples.
- Do not create, edit, move, rename or delete anything in it.
- Leave it out of searches, refactors, formatting, test runs and code reviews.
- If a task truly needs it, stop and ask the user.

### 2. Secrets stay out of git and out of output

The only secret is the MongoDB connection string (`MONGODB_URI`). There is deliberately **no `.env` file**: the connection string is typed at startup (hidden prompt) or supplied as an environment variable by the user's tools.

- Never write the connection string into code, docs, tests, commit messages, logs or command lines, and never print its value.
- Don't reintroduce `.env` files or `python-dotenv`. If a stray `.env` appears, never stage or commit it (it stays in `.gitignore`).
- Do not use `git add .`, `git add -A` or `git commit -a`. Stage files by name and check `git status` before committing.

### 3. PAT data is synthetic only

Never add real PAT records, real people's names, or real firm branding to code, tests, fixtures or docs. Never send real data to an LLM. Issuers in `pat/data.py` are fictional (Contoso, Northwind and similar).

### 4. In the PAT code, the LLM reasons and code computes

- Every number (probabilities, durations, countdowns, risk %) comes from code.
- LLM output is always checked (`pat/guards.py`) and can be overridden by policy rules (`policy_check`).
- Keep this design in any change.

### 4a. No fallbacks, anywhere (chat and PAT)

Never substitute code-written text, defaults or "safe" values for an LLM answer. The user explicitly wants failures surfaced:

- **LLM unreachable, model missing, or timed out:** raise `LLMUnavailableError`, which becomes HTTP **503**. LLM-backed endpoints call `pat_llm.ensure_available()` / `ensure_chat_llm_available()` before doing any work.
- **Answer fails a check:** `llm_service.call_with_retries` retries with feedback, up to `MAX_RETRIES` (2) times, then raises `LLMOutputError`, which becomes HTTP **502** naming the step and problems.
- **Never catch these errors in a node.** Let them propagate; `chat.py` turns them into HTTP responses.
- **Policy rules are not fallbacks.** Deterministic rules applied to a valid LLM decision (`policy_check`, the health severity rule) are allowed.

### 5. Git workflow

- PAT work lives on `feature/prototype` and is merged into `main` only when the user decides.
- Commit or push only when asked, and never merge into `main` yourself.

### 6. Tests run offline

`uv run python -m unittest discover -s tests` must pass without Ollama or MongoDB. Every LLM call site must be patchable with a fake (see [Testing](#testing)).

### 7. Keep docs in sync

| When you change | Also update |
|---|---|
| Chat graph edges | `langgraph_workflow.mmd` |
| PAT graph edges, nodes or LLM call sites | `docs/pat_workflows.md` |
| Commands, setup, endpoints or env vars | `README.md` (Mac and Windows sections) |
| Endpoints, request bodies or response fields | `postman/langc-course.postman_collection.json` (Postman v2.1; keep requests runnable in folder order) |
| PAT milestones or design decisions | Status section of `docs/pat_prototype_plan.md` |
| Architecture or conventions | This file |

## Project overview

One FastAPI app (`chat.py`) serving two features. Both are LangGraph `StateGraph`s.

| Feature | Prefix | What it does |
|---|---|---|
| Chat command API | `/chat` | Turns a natural-language request from a web app screen into a confirmed UI command (`executeCommand` with `tool`, `functionName`, `parameters`). The server never executes actions itself |
| PAT AI Intelligence prototype | `/pat` | Decision support for PAT (Public Appearance Tool) approvals. The **Submission Advisor** predicts and explains approval outlook before submission; the **Approval Intelligence Agent** monitors in-flight PATs and decides whether to intervene. Built from a business proposal; the design is in `docs/pat_prototype_plan.md` |

Stack:
- Python 3.13, managed by `uv`.
- FastAPI and LangGraph 1.x / LangChain 1.x.
- Pydantic v2.
- One LLM for both features, configured in `llm_service.py` (default: Ollama `qwen2.5:1.5b`, chosen for 8 GB Macs).
- MongoDB (optional) for checkpoints and PAT data.

## Repository map

```
run.py                  API launcher: startup options + hidden MongoDB prompt, then uvicorn
startup.py              Shared startup settings (configure(), argparse options)
chat.py                 FastAPI app; /chat endpoints; /health; LLM error handlers (503/502); mounts pat.api.router
llm_service.py          LLM availability check, LLMUnavailableError/LLMOutputError, call_with_retries (shared by chat and PAT)
logging_config.py       Central logging: dictConfig, console + rotating logs/app.log, request-id filter, text/JSON
chat_graph.py           Chat StateGraph, module-level llm, checkpointer selection
chat_models.py          Chat request models
chat_response.py        ChatResponse (status Literal must list every status a node sets)
tools_config.json       Per-screen tool catalogue for the chat feature
langgraph_workflow.mmd  Chat graph flowchart
pat/
  api.py                /pat endpoints; lazy service construction (get_services / set_services)
  advisor_graph.py      Submission Advisor graph (no checkpointer)
  monitor_graph.py      Approval Intelligence Agent graph (checkpointed, one thread per PAT)
  predict.py            Prediction engine: gate-duration Monte Carlo, similar PATs, risk drivers (no LLM)
  tools.py              Agent tools: zero-argument closures bound to one PAT and time
  guards.py             Checks on LLM output (numbers, gates, entities, time left)
  llm.py                The only place PAT code touches the LLM
  models.py             Pydantic models (snake_case internally, camelCase over HTTP)
  runtime.py            PatContext: repo + prediction model + notifier, passed as LangGraph runtime context
  repository.py         PatRepository: MongoPatRepository / InMemoryPatRepository
  data.py               Synthetic data generator (history + in-flight + demo scenarios)
  seed.py               CLI that loads synthetic data into MongoDB
  clock.py              Coverage hours, time buckets, business-hour arithmetic
  config.py             Loads pat_config.json (re-read on every call)
  pat_config.json       Gates, gate paths, regions, coverage hours, thresholds, action catalogues
  notify.py             Notifier interface; LogNotifier (logging only), RecordingNotifier (tests)
tests/
  test_chat_workflow.py Chat graph tests
  test_pat_*.py         PAT tests (predict, advisor, monitor, api)
  test_llm_service.py   LLM availability check, error classification, retries
  pat_fakes.py          Shared PAT fixtures and FakeLLM
postman/
  langc-course.postman_collection.json  Postman collection for every endpoint (variables: baseUrl, patId, newPatId, sessionId)
docs/
  pat_prototype_plan.md Design, milestones, status, decisions made while building
  pat_workflows.md      Mermaid flowcharts of both PAT graphs, LLM nodes highlighted
learn/                  OFF-LIMITS (see ground rules)
```

## Commands

The same commands work on Mac and Windows.

```bash
uv sync                                                # install deps (creates .venv)
uv run python run.py --reload                          # run the API on :8000 (docs at /docs); asks for the MongoDB string
uv run python run.py --reload --in-memory              # same, without MongoDB and without asking
uv run python -m unittest discover -s tests            # all tests, offline (~10 s)
uv run python -m unittest tests.test_pat_monitor       # one file
uv run python -m unittest tests.test_chat_workflow.ChatWorkflowTests.test_evidence_modes   # one test
uv run python -m pat.seed                              # load synthetic PAT data into MongoDB (asks for the string)
uv run python -m pat.seed --in-flight-only             # refresh demo PATs only
ollama serve                                           # local LLM, needed only for live runs
```

There is no linter or formatter configured. Follow the existing style: type hints, `from typing import Any, Literal`, Pydantic models, small functions, comments only where the reason isn't obvious.

On Windows PowerShell, use `Invoke-RestMethod` or `curl.exe` for HTTP calls, because `curl` is an alias with different syntax.

## Configuration

There is no `.env` file. Settings are environment variables, set at startup by `startup.configure()`:

- **`run.py`** (the API launcher) and **`pat/seed.py`** call it.
- **The secret:** if `MONGODB_URI` isn't already in the environment and stdin is a terminal, `configure()` asks for it with `getpass` (hidden). An empty answer means in-memory storage.
- **Non-secret settings** are command-line options that `configure()` copies into the environment.
- **Read once:** modules read the environment once, at import time (`chat_graph.py`) or on first use (`pat/repository.py`, `pat/llm.py`). That is why `configure()` must run before `chat` is imported; `run.py` passes uvicorn the import string `"chat:app"`.

| Variable | Set by | Default | Used by |
|---|---|---|---|
| `MONGODB_URI` | hidden prompt, or the user's environment | unset → in-memory | `chat_graph.py` checkpointer; `pat/repository.py` |
| `MONGODB_DATABASE` | `--mongodb-database` | `langgraph_chat` | Both |
| `MONGODB_TIMEOUT_MS` | `--mongodb-timeout-ms` | `5000` | Both |
| `LLM_PROVIDER` | `--llm-provider` | `ollama` | `llm_service.create_chat_model()`, used by `chat_graph.py` and `pat/llm.py` (any `init_chat_model` provider) |
| `LLM_MODEL` | `--llm-model` | `qwen2.5:1.5b` | Same; the default is `llm_service.DEFAULT_MODEL` |
| `LOG_LEVEL` | `--log-level` | `INFO` | `logging_config.py` |
| `LOG_FILE` | `--log-file` / `--no-log-file` | `logs/app.log` | `logging_config.py` (rotating, 5 MB x 5) |
| `LOG_FORMAT` | `--log-format` | `text` | `logging_config.py` (`text` or `json`) |
| `LLM_TIMEOUT_S` | environment only | `120` | `llm_service.py`: per-call timeout; a timeout becomes 503 |
| `OLLAMA_HOST` | environment only | `http://localhost:11434` | `llm_service.py`: availability check |

To add a setting: add an option in `startup.add_arguments()`, map it in `configure()`, read it with `os.getenv` where it is used, and document it in `README.md`. Never add a command-line option for a secret; secrets go through the hidden prompt or the environment.

Agents can't answer the hidden prompt. For live runs, use `--in-memory`, or let the user start the server themselves.

Chat and PAT always use the same configured model. Never hard-code a model name elsewhere; use `llm_service.create_chat_model()`, `llm_provider()` and `llm_model()`. The user plans to replace Ollama with a hosted model later, so don't spend effort tuning for Ollama.

## Chat feature architecture

- **`chat.py`:**
  - `POST /chat` starts a session; a new UUID becomes the LangGraph `thread_id`.
  - `POST /chat/{id}/message` resumes an interrupted graph.
  - `GET /chat/{id}` reads the current state.
  - Interrupts are translated into `ChatResponse`. The internal interrupt kind `confirm_action` maps to the public status `confirm`.
- **`chat_graph.py` nodes:** `identify_tool` → (`clarify_tool` | `unsupported` | `parse_parameters`) → `decide_next_step` → (`collect_missing_parameters` | `confirm`) → `classify_confirmation` → (`prepare_command` | `cancel` | `give_up`).
- **Human-in-the-loop:** steps use `interrupt()` with a payload dict (`kind`, `message`, `action`, `parameters`, `missingParameters`) and resume via `Command(resume={"message": ...})`.
- **LLM use:** a single module-level `llm`, used only via `with_structured_output(..., method="json_schema")`.
  - Tool selection builds a dynamic schema whose `toolName` is a `Literal` of that screen's tools (`_build_tool_selector`).
  - Confirmation replies go through `confirmation_classifier`.
- **Extracted values are not trusted.** `_validate_values` checks each one against `pattern` and against the user's own reply text using `evidenceMatch`:
  - `exact`: the default when a `pattern` is set.
  - `loose`: the default otherwise.
  - `none`: paraphrase allowed.
  - The server's question never counts as evidence.
- **`decide_next_step`** is deterministic. Limits are constants at the top of `chat_graph.py`.
- **`tools_config.json`** is re-read on each `identify_tool` call. Adding a tool or screen is normally a config-only change.
- **Checkpointer:** chosen at import time in `chat_graph.py`: `MongoDBSaver` if `MONGODB_URI` is set, otherwise `InMemorySaver`. The PAT monitor graph shares this checkpointer.

## PAT feature architecture

### Domain

- A PAT must pass approval **gates** before its event, or it is terminated at event time.
- Gates are sequential:
  - `RM` (Research Management), `SA` (Supervisory Analyst), `CG` (Control Group).
  - Media events add `CC` (Corporate Communications).
  - Paths are in `pat_config.json` under `gatePaths`.
- The deadline is `event_time`.
- Approval groups work only in their region's coverage hours: weekdays 08:00–19:00 local; regions AMER, EMEA and APAC.
- Control Group is the main bottleneck. This mirrors the proposal's real-world analysis.

### Request flow

```
HTTP (pat/api.py)
  → get_services(): repo (Mongo or memory), PredictionModel built once from history, LogNotifier,
                    compiled advisor graph, compiled monitor graph (chat checkpointer)
  → graph.invoke(state, config, context=PatContext(...))
      nodes read repo/model/notifier from runtime.context (never from state)
      LLM nodes call pat.llm.invoke_structured / bind_tools
      guards + policy check LLM output
  → repository writes (pat_requests, pat_gate_events, pat_interventions)
```

### Submission Advisor (`advisor_graph.py`)

- **Flow:** `extract_signals` (LLM) → `compute_outlook` → `assess_risk` (LLM) → `recommend_actions` (LLM) → `summarise` (LLM) → `respond`. Each LLM node passes its checks as `validate` to `invoke_structured`.
- **Single pass:** compiled without a checkpointer.
- **Risk ranking:** risk-driver ids come from `predict.candidate_risk_drivers`, and the LLM ranks them through a dynamic `Literal` schema.
- **Recommended actions:** the ids come from `advisorActions` in the config.

### Approval Intelligence Agent (`monitor_graph.py`)

- **Flow:** `load_state` → `agent_reason` (LLM + tools, ReAct loop, max `agent.maxToolSteps`) → `assess_health` (LLM) → `choose_intervention` (LLM) → `policy_check` → one of:
  - `record`
  - `confirm_escalation` (interrupt) → `classify_escalation_reply` (LLM)
  - `draft_message` (LLM) → `emit_notification` → `record`
- **Threads and ticks:** each PAT has one thread, `thread_id = "pat:<id>"`. Each `/tick` is a new run on that thread; `start_tick` resets every per-run state field.
- **Tool calls are required:** `agent_reason` must make at least one valid tool call. If the LLM answers without one, it is nudged up to `MAX_RETRIES` times, then `LLMOutputError` is raised. Unknown tool names get an error `ToolMessage` back so the LLM can correct itself.
- **Failed runs:** a failed run records nothing and sends nothing. The next `start_tick` on the same thread starts cleanly (tested).
- **`load_state` computes the core facts** that every LLM prompt starts from:
  - `keyFacts`: plain-English sentences, because the 3B model confused "hours pending" with "hours left".
  - `gateStatus`, `prediction`, `coverage`, `reminders`.
- **Health:** `_computed_health` derives health from the probability bands (`healthBands` in config). It returns critical when the blocking group has no coverage before the deadline. The LLM's health is accepted only if it is equal or one level more severe.
- **`policy_check` rules, in order:**
  1. On-track PATs get no alert.
  2. Critical PATs always get at least `notify_submitter`.
  3. Escalation requires critical health and `maxPerPat`; otherwise it is downgraded to a nudge.
  4. Urgency floor: critical → high, at risk → medium.
  5. `respectsCoverage` actions are deferred outside working hours unless the PAT is critical.
  6. `cooldownHours` suppresses repeats.
- **Escalation:** `escalate_to_backup` has `requiresConfirmation`, so it pauses with `interrupt()`. Resume with `/pat/{id}/resume`. Unclear replies re-ask up to `maxUnclearConfirmations` times, then the escalation is cancelled.
- **Termination:** a tick at or after `event_time` marks the PAT `terminated` without calling the LLM.

### Prediction engine (`predict.py`, no LLM)

- **Segments:** gate durations come from history, grouped by `(gate, event_type, time_bucket, queue_load, complexity)`. Lookups fall back to coarser groups when data is thin.
  - `complexity` is `complex` when a PAT has sovereign entities or 3+ securities.
- **Window:** inside a segment, samples are matched on hours-to-event at gate start, within `WINDOW_RATIO`, widening if there are fewer than `MIN_WINDOW_SAMPLES`.
- **Deadline-driven samples:** samples that finished in the last quarter of their available time keep their slack before the event rather than their raw duration (`_draw`).
- **Censored samples:** pending gates of terminated PATs are stored as censored samples. **Do not drop them**: without them, a stuck PAT looks safe (survivorship bias).
- **Stalls:** a pending gate that has already exceeded nearly all similar cases is "stalled". It gets a fresh sample at today's urgency plus half the overrun.
- **Determinism:** Monte Carlo is seeded from `crc32(pat id + as_of)`, so it is reproducible.
- **Similar PATs:** `similar()` uses a weighted feature distance (event type, region, log lead time, sovereign, securities, time bucket).
- **Live queue load:** `current_loads()` counts in-flight PATs pending at each gate, banded by `queueLoad` in config.

### Guards (`guards.py`)

- `allowed_numbers(facts...)`: every number in the facts JSON plus its rounded forms; 0 and 1 are always allowed. `ungrounded_numbers()` checks text against it.
- `ungrounded_gates()`: gate codes must be on this PAT's path.
- `filter_entities()`: extracted names must appear, words in order, in the user's own text.
- `time_left_problems()`: any "N hours left/remaining/until/before" phrase must be within 0.6 hours of the real time left.
- **How the checks are used:** each LLM node builds a `check(result) -> list[str]` from these functions and passes it to `pat_llm.invoke_structured(..., validate=check)`. Problems become retry feedback; after `MAX_RETRIES` the request fails with 502. There are no templates.

### Data and storage

- **Models (`models.py`):**
  - Snake_case internally, camelCase over HTTP (`CamelModel` alias generator).
  - Graph state holds plain dicts from `model_dump(mode="json")`, not model objects.
  - All datetimes are UTC-aware (`ensure_utc`).
  - `format_local` renders local 12-hour times with the zone.
- **MongoDB collections:** `pat_history`, `pat_requests`, `pat_gate_events`, `pat_interventions` (`pat_lessons` is reserved for M6).
  - The client uses `tz_aware=True`.
  - The seed command only replaces PAT collections, never checkpoints.
- **Without MongoDB:** `InMemoryPatRepository`, auto-seeded on first API use.
- **Synthetic generator (`data.py`):**
  - History is deterministic (`SEED = 42`).
  - In-flight IDs are random each seed, so old agent threads are never reused.
  - The first three in-flight PATs are fixed demo scenarios from `demo_scenarios()`: critical, at risk and on track.
- **Calibration targets** (checked in `tests/test_pat_predict.py`):
  - Terminations 0.3–4% (currently about 2.5%), with CG the top blocking gate.
  - Last-minute approvals (≤3 h before the event) 10–25% (currently about 18%).

### Endpoints

- `POST /pat/advise`
- `GET /pat` (`?status=all` for every PAT)
- `POST /pat`
- `POST /pat/{id}/events` (`gate_approved` | `reminder_sent`)
- `POST /pat/{id}/tick` (optional `asOf`; returns 409 while an escalation is pending)
- `POST /pat/{id}/resume`
- `POST /pat/monitor/run`
- `GET /pat/{id}/health`
- `GET /pat/{id}/notifications`
- `GET /pat/{id}/coverage`
- `GET /health` (in `chat.py`): LLM and MongoDB status; 200 ok, 503 unavailable

## Logging

- **Configuration:** `logging_config.py` is the only place logging is configured. `run.py` and `pat.seed` call `setup_logging()`; the API's lifespan applies it again inside uvicorn workers, and `run.py` passes the same config to uvicorn as `log_config`.
- **Never in modules:** don't call `basicConfig`, add handlers, set levels or set `propagate` in a module.
- **Loggers:** every module uses `logger = logging.getLogger(__name__)` (names like `pat.monitor_graph`, `llm_service`). Use `%s` arguments, not f-strings, in log calls.
- **Request ids:** the `log_requests` middleware in `chat.py` sets `logging_config.request_id_var` for each request, and the filter puts it on every line. Graph nodes inherit it, so there's no need to pass ids around.
- **Levels (the user wants everything at INFO, kept simple):**
  - INFO: everything else, including every LLM request and raw response in full. `call_with_retries` logs each attempt's messages and answer; `agent_reason` logs each turn, tool call and result, nudge and the notes.
  - WARNING: recoverable problems (rejected LLM answers, 4xx).
  - ERROR: failures.
  - Don't add DEBUG-only logs.
- **One line per entry:** pass free text through `llm_service.to_log_json()` so line breaks are escaped and searching by request id keeps working.
- **Never log secrets:** never log `MONGODB_URI` or any connection string.
- **New decision points:** when adding a node or decision, log what was decided and why at INFO, in the same style as the existing `Health for ...` and `Policy for ...` lines.
- **Tests:** test modules add a `NullHandler` to the root logger so expected warnings don't print. Assert on logs with `self.assertLogs("<logger name>", level)`.

## Testing

- **Chat tests** (`tests/test_chat_workflow.py`):
  - Clear `MONGODB_URI` before importing `chat`/`chat_graph`.
  - Patch `chat_graph._build_tool_selector`, `chat_graph.llm` and `chat_graph.confirmation_classifier`.
  - Compile a fresh graph with `InMemorySaver`.
- **PAT tests:**
  - `tests/pat_fakes.py` sets `MONGODB_URI=""` at import, so import it first.
  - It provides:
    - a fixed `NOW` (Tue 2026-11-24 15:00 UTC);
    - cached synthetic history;
    - `make_context()`, which returns an in-memory `PatContext` plus the three demo PATs as `critical`, `at_risk` and `on_track`.
  - Test files add `tests/` to `sys.path` so `import pat_fakes` works both with `discover` and with dotted test names.
- **`FakeLLM`** is patched in with `patch.object(pat.llm, "llm", FakeLLM(...))`.
  - It answers `with_structured_output` calls by **schema class name**. Dynamic schemas are named `RiskRanking`, `ActionChoices` and `InterventionChoice`.
  - It plays a scripted tool conversation for `bind_tools` (see `default_tool_script()`).
  - Override a handler with `FakeLLM({"HealthJudgement": fn})`. A handler may return a dict, a model, or an `Exception`, which is raised: `httpx.ConnectError` simulates an unreachable LLM (no retry), anything else a bad answer (retried).
  - `pat_fakes.human_json(messages)` finds the facts JSON, and `pat_fakes.feedback(messages)` returns the retry feedback (or `None` on the first attempt).
  - With no `tool_script`, the fake tool model calls `get_gate_status` once, then answers.
  - API tests patch `pat.llm.ensure_available` (and `chat.ensure_chat_llm_available` / `chat.check_llm` where relevant), because the real check calls Ollama.
- **API tests** call `pat.api.set_services(PatServices(...))` with in-memory parts, and reset it afterwards.
- **Live runs:** start `ollama serve`, optionally seed MongoDB, run uvicorn, then use the README examples. The server log shows each LLM request and response, and any output the guards rejected.

## How to make common changes

- **Add a monitor action:**
  1. Add it to `monitorActions` in `pat_config.json`. Available keys: `id`, `label`, `description`, `audience`, `cooldownHours`, and optionally `respectsCoverage`, `requiresConfirmation`, `requiresHealth`, `maxPerPat`. The LLM's `Literal` schema picks it up automatically.
  2. If it introduces a new `audience`, extend `Notification.audience` in `models.py` and `_recipient()` in `monitor_graph.py`.
- **Add an advisor action:** add it to `advisorActions` (`phase` is `before_submit` or `after_submit`).
- **Add an agent tool:**
  1. Write `fn(ctx: ToolContext) -> dict` in `pat/tools.py` and register it in `TOOL_FUNCTIONS`. Tools take no LLM arguments.
  2. Its output joins the evidence that LLM text is checked against.
  3. Update the tool list in `docs/pat_workflows.md`.
- **Add an LLM node:**
  1. Define a Pydantic output schema and call `pat_llm.invoke_structured(Schema, messages, "graph.node", validate=check)`. It returns a valid answer or raises; never catch the error or add a fallback.
  2. Build `check` from `guards` (grounded numbers and gates, time left, non-empty).
  3. Add a default handler in `tests/pat_fakes.default_handlers()` keyed by the schema class name.
  4. Wire the edges and update `docs/pat_workflows.md`.
- **Add a field to `MonitorState`:** also reset it in `start_tick`, because threads are reused across ticks.
- **Add a gate:**
  1. Update `pat_config.json` (`gates`, `gatePaths`) and `GateCode` in `models.py`.
  2. Update the per-gate tables in `data.py` (`BASE_EFFORT_HOURS`, `LOAD_WEIGHTS`, `DEFER_PROBABILITY`, `STALL_PROBABILITY`) and `_GATE` in `guards.py`.
  3. Reseed.
- **Add a risk driver:** add it to `candidate_risk_drivers()` in `predict.py` with a stable `id`. The detail text must use only computed numbers.
- **Change the synthetic generator:**
  1. Check `history_stats(generate_history())` against the calibration targets.
  2. Run the tests.
  3. Re-run `pat.seed` and restart the API: `PredictionModel` is built once at startup.
- **Change the LLM:** pass `--llm-provider` and `--llm-model` (or set `LLM_PROVIDER` and `LLM_MODEL`); both features follow. To change the default, edit `DEFAULT_PROVIDER` and `DEFAULT_MODEL` in `llm_service.py`. The code uses only `with_structured_output(method="json_schema")` and `bind_tools`.

## Gotchas

- **Restart after reseeding history:** `PredictionModel` is built from history when the API starts. In-flight data changes don't need a restart.
- **Demo PATs go stale:** they are generated relative to the current time. Run `pat.seed --in-flight-only` before a demo.
- **`pat_config.json` is re-read on every call,** so edits apply without a restart. Only the prediction model is cached.
- **Windows time zones:** `zoneinfo` needs the `tzdata` package. It is a Windows-only dependency in `pyproject.toml`; keep it.
- **Local model limits:** `qwen2.5:1.5b` takes about 1–6 seconds per call. An advisor run takes about 16 seconds and an agent tick about 15–20 seconds. The model sometimes chooses weak actions or misreads facts; the guards and policy exist for that, so don't remove them to make output "nicer".
- **Ollama context:** Ollama's default context is about 4k tokens, so keep prompts compact. Facts are JSON with short keys.
- **Interrupted threads:** `pending_interrupt()` inspects the thread. `/tick` refuses to start while an escalation question is open.
- **Small-model failures are expected:**
  - With `qwen2.5:1.5b`, some ticks return 502 for invented numbers, and chat tool selection often answers "unsupported" (`toolName=None`).
  - (`llama3.2` used to fail the critical demo PAT by writing "25 hours left" for 25 hours *pending*.)
  - That's the no-fallback rule working. Don't loosen the checks to make a small model pass.

## Status

- **Done (2026-11):** M1–M5 of the plan: models, storage, synthetic data, prediction, advisor, agent, stored notifications, demo scenarios, tests and docs.
- **Done (2026-12):**
  - Startup without `.env` (hidden prompt for the connection string).
  - No fallbacks (503/502, `/health`).
  - Central logging with request ids.
  - Postman collection.
  - One configurable LLM for chat and PAT, default `qwen2.5:1.5b`.
- **Not started:** M6 (free-text reply interpretation, learning loop using `pat_lessons`, backtest script) and Teams delivery (`TeamsNotifier` implementing `Notifier`).
