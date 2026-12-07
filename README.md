# langc-course

A FastAPI service built on LangGraph with two features:

1. **Chat command API** (`/chat`): turns a natural-language request from a web app screen into a confirmed UI command, such as "delete my draft XSSD1231". The server never runs the action itself; it returns an `executeCommand` for the front end to run.
2. **PAT AI Intelligence prototype** (`/pat`): decision support for PAT (Public Appearance Tool) approvals.
   - **Submission Advisor:** predicts and explains a PAT's chance of approval before it is submitted.
   - **Approval Intelligence Agent:** monitors in-flight PATs and decides whether to intervene.

All PAT data is **synthetic**. Never load real PAT records into this project.

## Contents

- [How the PAT prototype works](#how-the-pat-prototype-works)
- [Repository layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Configuration](#configuration)
- [Running the API](#running-the-api)
- [Health and errors](#health-and-errors)
- [Logs](#logs)
- [Trying it out](#trying-it-out)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Status and limitations](#status-and-limitations)

## How the PAT prototype works

**Design rules:**

- **The LLM reasons and writes; code computes.** Every number comes from code, and every LLM answer is checked.
- **No fallbacks.** If the LLM is unreachable, LLM-backed requests fail at once with **503**. If an answer fails its checks, it is retried with feedback (up to 2 retries) and then the request fails with **502**. The API never substitutes code-written text for an LLM answer. See [Health and errors](#health-and-errors).

### Submission Advisor (`POST /pat/advise`)

| Step | Done by | What happens |
|---|---|---|
| Extract signals | LLM | Finds companies, countries and sensitive topics in the request text. Every name must appear in the text |
| Compute outlook | Code | Simulates the remaining approval gates thousands of times using synthetic history: chance of approval before the event, expected completion time, similar past PATs, candidate risk drivers |
| Assess risk | LLM | Ranks the risk drivers and explains each one |
| Recommend actions | LLM | Picks actions from a fixed catalogue in `pat/pat_config.json` |
| Summarise | LLM | Writes a short outlook for the submitter |

Every LLM step is checked: no numbers or gates that aren't in the computed facts, and no empty answers.

### Approval Intelligence Agent (`POST /pat/{id}/tick`)

One monitoring pass for one PAT. Each PAT has its own LangGraph thread (`pat:<id>`), so its history is checkpointed.

| Step | Done by | What happens |
|---|---|---|
| Load state | Code | Loads the PAT; marks it terminated if the event has passed |
| Agent reasoning | LLM + tools | The LLM chooses which tools to call: gate status, prediction, approver working hours, reminders, queue, earlier interventions. It must call at least one tool |
| Assess health | LLM | Rates the PAT on track, at risk or critical, and explains why. Code may override: the LLM may be one level more cautious than the statistics, never less |
| Choose intervention | LLM | Picks `none`, `notify_submitter`, `nudge_approval_group` or `escalate_to_backup` |
| Policy check | Code | No alerts for on-track PATs; critical PATs always get at least a submitter notification; escalation only for critical PATs; cooldowns between repeats; respects approver working hours; urgency floor |
| Confirm escalation | Human | Escalation pauses (`interrupt()`) until a person replies via `/pat/{id}/resume` |
| Draft message | LLM | Writes the notification. Code rejects invented numbers or a wrong "hours left" (retry, then 502) |
| Emit and record | Code | Logs the notification (Teams delivery is future work) and stores an audit record |

Flowcharts with the LLM nodes highlighted are in [docs/pat_workflows.md](docs/pat_workflows.md). The full design and milestone status are in [docs/pat_prototype_plan.md](docs/pat_prototype_plan.md).

### Synthetic data

`pat/data.py` generates about 5,000 historical PATs and 20 in-flight PATs. The data reproduces the patterns in the proposal:

- Control Group (CG) is the main bottleneck.
- About 18% of approvals land in the last 3 hours before the event.
- About 2.5% of PATs are terminated, mostly blocked at CG.

The first three in-flight PATs are fixed demo scenarios:

1. **Critical:** a media event in 3.5 hours with Control Group stuck for 25 hours.
2. A client webinar in 20 hours.
3. A conference four days out.

## Repository layout

| Path | Purpose |
|---|---|
| `chat.py` | FastAPI app: `/chat` endpoints; also mounts the `/pat` router |
| `chat_graph.py`, `chat_models.py`, `chat_response.py`, `tools_config.json` | Chat command graph, models and per-screen tool catalogue |
| `langgraph_workflow.mmd` | Chat graph flowchart |
| `pat/api.py` | `/pat` endpoints |
| `pat/advisor_graph.py` | Submission Advisor graph |
| `pat/monitor_graph.py` | Approval Intelligence Agent graph |
| `pat/predict.py` | Prediction engine (code only, no LLM) |
| `pat/tools.py` | Tools the agent can call |
| `pat/guards.py` | Checks applied to LLM output |
| `pat/llm.py` | The single place PAT code calls the LLM |
| `pat/data.py`, `pat/seed.py` | Synthetic data generator and MongoDB seeding command |
| `pat/repository.py` | MongoDB and in-memory storage |
| `pat/notify.py` | Notification interface (logging only for now) |
| `pat/pat_config.json` | Gates, working hours, thresholds, action catalogues |
| `tests/` | Offline unit tests for both features |
| `docs/` | PAT plan and workflow diagrams |
| `learn/` | Personal tutorial scripts, unrelated to the app |
| `AGENTS.md` | Full guide for AI coding agents: architecture, conventions, how to make common changes. `CLAUDE.md` imports it; `.github/copilot-instructions.md` points to it |
| `run.py`, `startup.py` | Starts the API; collects settings from options and asks for the MongoDB connection string |
| `logging_config.py` | Logging setup: console + rotating file, request ids, text or JSON |
| `llm_service.py` | LLM availability check, 503/502 error types, retry helper |
| `.claude/settings.json`, `.cursorignore`, `.aiexclude` | Keep AI tools away from `learn/` (and any stray `.env`) |

## Prerequisites

| Tool | Why | Mac | Windows |
|---|---|---|---|
| **uv** | Installs Python 3.13 and the dependencies, and runs everything | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (or `brew install uv`) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| **Ollama** | Runs the local LLM (default `qwen2.5:1.5b`) | Download from [ollama.com](https://ollama.com/download) or `brew install ollama` | Download the installer from [ollama.com](https://ollama.com/download) |
| **MongoDB** (optional) | Keeps PAT data and conversation checkpoints across restarts | MongoDB Atlas or a local MongoDB | MongoDB Atlas or a local MongoDB |
| **git** | Get the code | Included with Xcode Command Line Tools | [git-scm.com](https://git-scm.com/download/win) |

You don't need to install Python separately: `uv` downloads the version in `.python-version` (3.13).

Without MongoDB everything still works, but data is kept in memory and lost when the server stops.

## Setup

### Mac (Terminal)

```bash
git clone https://github.com/gauravrehan/langc-course.git
cd langc-course
git checkout feature/prototype      # the PAT prototype lives on this branch until it is merged
uv sync                             # creates .venv and installs dependencies
ollama pull qwen2.5:1.5b            # one-time model download (about 1 GB)
```

### Windows (PowerShell)

```powershell
git clone https://github.com/gauravrehan/langc-course.git
cd langc-course
git checkout feature/prototype
uv sync
ollama pull qwen2.5:1.5b
```

No configuration file is needed. Settings are given at startup (see [Configuration](#configuration)).

## Configuration

There is **no `.env` file**. All settings are given when you start the app.

**The only secret is the MongoDB connection string.** When you start the API or the seed command, it asks for the string with hidden input, so it is never written to disk or saved in your shell history. Press Enter to skip MongoDB and use in-memory storage. Keep the connection string in your password manager and paste it when asked.

If `MONGODB_URI` is already set as an environment variable (for example by a password manager CLI such as `op run`), it is used without asking.

Everything else is a command-line option of `run.py`:

| Option | Environment variable | Default | Used for |
|---|---|---|---|
| (asked at startup) | `MONGODB_URI` | in-memory | PAT data and LangGraph checkpoints |
| `--in-memory` | | off | Skip MongoDB without being asked |
| `--mongodb-database` | `MONGODB_DATABASE` | `langgraph_chat` | Database name |
| `--mongodb-timeout-ms` | `MONGODB_TIMEOUT_MS` | `5000` | MongoDB connection timeout |
| `--llm-provider` | `LLM_PROVIDER` | `ollama` | LLM provider for **both** chat and PAT. Any provider supported by LangChain's `init_chat_model` |
| `--llm-model` | `LLM_MODEL` | `qwen2.5:1.5b` | Model for **both** chat and PAT. For Ollama, `ollama pull` it first |
| `--host`, `--port`, `--reload` | | `127.0.0.1`, `8000`, off | Server address; restart on code changes |
| `--log-level` | `LOG_LEVEL` | `INFO` | `INFO` (everything, including full LLM prompts and answers), `WARNING` or `ERROR` (problems only) |
| `--log-file`, `--no-log-file` | `LOG_FILE` | `logs/app.log` | Log file (rotates at 5 MB, keeps 5 files); `--no-log-file` logs to the console only |
| `--log-format` | `LOG_FORMAT` | `text` | `text` or `json` (one JSON object per line) |
| | `LLM_TIMEOUT_S` | `120` | Seconds to wait for one LLM answer before failing with 503 |
| | `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama runs |

Chat and PAT always use the same model. The default is defined once, in `llm_service.py` (`DEFAULT_PROVIDER`, `DEFAULT_MODEL`). For example, to use a larger local model: `ollama pull qwen2.5:3b`, then `uv run python run.py --llm-model qwen2.5:3b`.

Don't put the connection string in a command, such as `MONGODB_URI=... uv run ...`: the command line is saved in your shell history.

With MongoDB, the PAT data lives in the `pat_history`, `pat_requests`, `pat_gate_events` and `pat_interventions` collections. The checkpoint collections are separate and never touched by the seed command.

## Running the API

Use three terminal windows, all in the project folder. The commands are the same on Mac and Windows.

**1. Start Ollama.** Skip this step if the Ollama desktop app is already running. On Windows it usually starts automatically after installation.

```bash
ollama serve
```

**2. Load the synthetic PAT data.** This step needs MongoDB, and it asks for the connection string. Without MongoDB, skip this step: the API seeds in-memory data automatically.

```bash
uv run python -m pat.seed                    # first time: 5,000 historical + 20 in-flight PATs
uv run python -m pat.seed --in-flight-only   # before each demo: fresh in-flight PATs
```

In-flight PATs are generated relative to the current time, so after a day or two their events have passed. Re-run with `--in-flight-only` before you demo.

**3. Start the API.**

```bash
uv run python run.py --reload              # asks for the MongoDB connection string (hidden)
uv run python run.py --reload --in-memory  # no MongoDB, no question
uv run python run.py --reload --llm-model qwen2.5:3b   # another model, for chat and PAT
```

`uv run uvicorn chat:app --reload` also still works; it uses in-memory storage unless `MONGODB_URI` is set in the environment.

The API is at <http://localhost:8000>. Open **<http://localhost:8000/docs>** for interactive documentation where you can call every endpoint from the browser.

## Health and errors

`GET /health` reports whether the app can do its work:

```json
{
  "status": "unavailable",
  "components": {
    "llm": [{"usedBy": ["chat", "pat"], "provider": "ollama", "model": "qwen2.5:1.5b",
             "status": "unavailable", "detail": "Ollama is not reachable at http://localhost:11434 ... Start it with `ollama serve`."}],
    "mongodb": {"status": "ok", "detail": "MongoDB responded to ping."}
  }
}
```

The endpoint returns **200** when everything is usable and **503** when Ollama is down, the model isn't installed, or a configured MongoDB doesn't respond. MongoDB shows `not_configured` when running in memory, which is fine.

LLM-backed endpoints are `POST /pat/advise`, `/pat/{id}/tick`, `/pat/{id}/resume`, `/pat/monitor/run`, `POST /chat` and `/chat/{id}/message`. They fail with these responses instead of falling back:

| Status | `error` | When | What to do |
|---|---|---|---|
| **503** | `llm_unavailable` | Ollama is down or unreachable, the model isn't installed, or a call timed out (`LLM_TIMEOUT_S`, default 120 s). Checked before any work starts, so it returns in milliseconds and nothing is changed | Start Ollama (`ollama serve`) or `ollama pull` the configured model (default `qwen2.5:1.5b`); see `/health` |
| **502** | `llm_invalid_output` | The LLM answered, but its answer failed the checks three times (first try + 2 retries). The response names the `step` and lists the `problems` | Try again. If it keeps failing, a stronger model will help (see [Status and limitations](#status-and-limitations)) |

On a 502 or 503, nothing is sent or recorded for that PAT. The next tick starts cleanly.

In `POST /pat/monitor/run`, a 502-type failure for one PAT shows as `"status": "failed"` for that PAT, and the other PATs still run. An unreachable LLM fails the whole run with 503.

Endpoints that don't use the LLM (`GET /pat`, `/pat/{id}/health`, events, notifications, coverage) keep working while the LLM is down.

## Logs

The app logs to the console and to `logs/app.log`. That folder is ignored by git; the file rotates at 5 MB and keeps 5 old files. Example:

```text
2026-12-06 19:16:11,755 INFO    [d60803f467ba] chat: Request started: POST /pat/PAT-5D15A4/tick
2026-12-06 19:16:11,784 INFO    [d60803f467ba] pat.monitor_graph: Tick PAT-5D15A4 as of 2026-12-07T00:16+00:00: blocking gate CG, 8.5 h to event, 80% on-time probability, group covered now=False, reminders=0
2026-12-06 19:16:23,276 INFO    [d60803f467ba] pat.monitor_graph: Agent for PAT-5D15A4 called tools ['get_gate_status'] in 11.5s (2 LLM turns, 0 nudges)
2026-12-06 19:16:29,620 INFO    [d60803f467ba] llm_service: LLM call [monitor.assess_health] ok in 6.3s (attempt 1 of 3)
2026-12-06 19:16:29,622 INFO    [d60803f467ba] pat.monitor_graph: Health for PAT-5D15A4: at_risk (statistics: on_track, LLM: at_risk); termination risk 20%
2026-12-06 19:16:35,727 INFO    [d60803f467ba] pat.monitor_graph: Policy for PAT-5D15A4: proposed none -> none (outcome no_action, urgency medium)
2026-12-06 19:16:35,749 INFO    [d60803f467ba] chat: Request finished: POST /pat/PAT-5D15A4/tick -> 200 in 23993 ms
```

**Tracing one request:** the value in brackets is the **request id**. It's on every line the request produced, including inside the LangGraph steps and LLM calls. It's also returned in the `X-Request-ID` response header and in every error body (`requestId`). To see everything about one request:

```bash
grep d60803f467ba logs/app.log                          # Mac
Select-String d60803f467ba logs\app.log                 # Windows PowerShell
```

You can also send your own `X-Request-ID` header (for example from Postman) to tag a request.

**What's logged:** everything is logged at INFO, so the default level shows it all:

- **App activity:** startup settings (never the MongoDB connection string), every request with status and duration, and PAT service start-up.
- **Agent and advisor decisions:** each step's facts and decisions (tools called, health from statistics vs LLM, proposed action, policy outcome and why), advisor results, and notifications.
- **Every LLM interaction, in full:**
  - The exact messages sent on each attempt, including the retry feedback.
  - The model's raw answer, accepted or rejected.
  - Each agent turn: the model's reply and tool calls with arguments, each tool result, each nudge, and the agent's final notes.
  - Each call's duration and attempt count.
- **Warnings and errors:** rejected answers and 4xx responses are WARNING. An unavailable LLM, a step that failed after all retries, 5xx responses and unexpected errors (with traceback) are ERROR.

Because prompts and answers are logged in full, the log grows quickly (the file rotates at 5 MB and keeps 5) and contains request text. That's fine for synthetic data; review it before using real data. Use `--log-level WARNING` to keep only problems. For a log tool, add `--log-format json`.

## Trying it out

The simplest way is the interactive docs at <http://localhost:8000/docs>. A Postman collection and command-line examples follow.

### Postman

1. In Postman, choose **Import** and select `postman/langc-course.postman_collection.json`.
2. The collection variable `baseUrl` is `http://127.0.0.1:8000`. Change it there if you run on another port.
3. Run **0. Health → Health check** to confirm Ollama is up, then **2. PATs → List in-flight PATs**. It saves the first PAT's id (normally the critical demo PAT) as `patId`, which the agent and inspect requests use.

The collection has 30 requests in six folders: Health, Submission Advisor, PATs, Approval Intelligence Agent, Inspect, and Chat command API. The bodies are filled in, and IDs and times are handled for you:

- **Captured IDs:** "Submit a new PAT" saves `newPatId`, and "Start chat session" saves `sessionId`.
- **Event times:** set automatically relative to now (`eventIn6h`, `eventIn30h`, `eventIn10d`, `asOfPlus2h`, `asOfPlus10h`).

Each request's description explains what to expect, including the expected 409/404 responses:

- A Resume request returns 409 when the agent didn't ask to escalate.
- A tick returns 409 while an escalation question is open.

LLM calls take 20–40 seconds with the local model. "Monitor run" takes several minutes, so raise Postman's request timeout if it gives up.

The command-line equivalents follow.

With the local model, expect each advisor call to take about 35 seconds and each agent tick about 20 to 30 seconds.

### PAT endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/pat/advise` | Submission Advisor outlook for a draft PAT |
| GET | `/pat` | In-flight PATs, soonest event first (`?status=all` for every PAT) |
| POST | `/pat` | Submit a new PAT |
| POST | `/pat/{id}/events` | Record a workflow event: `{"type": "gate_approved"}` or `{"type": "reminder_sent"}` |
| POST | `/pat/{id}/tick` | Run the agent once. Optional `{"asOf": "<ISO time>"}` to simulate a later time |
| POST | `/pat/{id}/resume` | Answer an escalation question: `{"message": "yes"}` |
| POST | `/pat/monitor/run` | Run the agent for every in-flight PAT |
| GET | `/pat/{id}/health` | Current outlook plus the agent's decision history |
| GET | `/pat/{id}/notifications` | Notifications produced for this PAT |
| GET | `/pat/{id}/coverage` | Whether the blocking approval group is working now |
| GET | `/health` | LLM and MongoDB status (200 ok, 503 unavailable) |

### Mac (Terminal)

```bash
# List in-flight PATs; copy an id from the output
curl localhost:8000/pat

# Run the agent on one PAT
curl -X POST localhost:8000/pat/PAT-XXXXXX/tick -H 'content-type: application/json' -d '{}'

# If the response has "status": "awaiting_confirmation", answer it
curl -X POST localhost:8000/pat/PAT-XXXXXX/resume -H 'content-type: application/json' -d '{"message": "yes"}'

# See the agent's decisions and notifications
curl localhost:8000/pat/PAT-XXXXXX/health
curl localhost:8000/pat/PAT-XXXXXX/notifications

# Submission Advisor for an event 30 hours from now
EVENT=$(date -u -v+30H +%Y-%m-%dT%H:%M:%SZ)
curl -X POST localhost:8000/pat/advise -H 'content-type: application/json' -d "{
  \"title\": \"Rates outlook - TV interview\",
  \"description\": \"Speaking at a television interview about emerging market debt. Will reference Contoso Bank. Discussion includes the outlook for Brazil.\",
  \"eventType\": \"media\", \"region\": \"AMER\", \"city\": \"New York\",
  \"eventTime\": \"$EVENT\"
}"
```

### Windows (PowerShell)

Use `Invoke-RestMethod`. In Windows PowerShell, `curl` is an alias with different syntax.

```powershell
# List in-flight PATs
Invoke-RestMethod http://localhost:8000/pat | Format-Table id, title, hoursToEvent, pendingGate

# Run the agent on one PAT
Invoke-RestMethod -Method Post -Uri http://localhost:8000/pat/PAT-XXXXXX/tick -ContentType 'application/json' -Body '{}' | ConvertTo-Json -Depth 10

# Answer an escalation question
Invoke-RestMethod -Method Post -Uri http://localhost:8000/pat/PAT-XXXXXX/resume -ContentType 'application/json' -Body '{"message": "yes"}'

# Decisions and notifications
Invoke-RestMethod http://localhost:8000/pat/PAT-XXXXXX/health | ConvertTo-Json -Depth 10
Invoke-RestMethod http://localhost:8000/pat/PAT-XXXXXX/notifications | ConvertTo-Json -Depth 10

# Submission Advisor for an event 30 hours from now
$body = @{
  title       = "Rates outlook - TV interview"
  description = "Speaking at a television interview about emerging market debt. Will reference Contoso Bank. Discussion includes the outlook for Brazil."
  eventType   = "media"
  region      = "AMER"
  city        = "New York"
  eventTime   = (Get-Date).ToUniversalTime().AddHours(30).ToString("o")
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/pat/advise -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 10
```

### Chat command API

Start a session, then reply until the response contains an `executeCommand`.

Mac:

```bash
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"query": "Delete my draft id XSSD1231.", "screenName": "Home"}'
# copy sessionId from the response, then confirm:
curl -X POST localhost:8000/chat/<sessionId>/message -H 'content-type: application/json' -d '{"message": "yes"}'
```

Windows:

```powershell
$start = Invoke-RestMethod -Method Post -Uri http://localhost:8000/chat -ContentType 'application/json' -Body '{"query": "Delete my draft id XSSD1231.", "screenName": "Home"}'
$start
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/chat/$($start.sessionId)/message" -ContentType 'application/json' -Body '{"message": "yes"}'
```

## Testing

The tests run offline. They need neither Ollama nor MongoDB: a fake LLM gives scripted answers, and storage is in memory. The commands are the same on Mac and Windows.

```bash
uv run python -m unittest discover -s tests                     # everything (81 tests, about 12 seconds)
uv run python -m unittest tests.test_pat_monitor                # one file
uv run python -m unittest tests.test_pat_monitor.MonitorGraphTests.test_confirmed_escalation_sends_notification_to_backup   # one test
```

| File | Covers |
|---|---|
| `tests/test_chat_workflow.py` | Chat graph: tool selection, parameter collection, confirmation, retries |
| `tests/test_pat_predict.py` | Synthetic data patterns, prediction engine, working-hours maths, guard checks |
| `tests/test_pat_advisor.py` | Advisor flow; invented names and numbers retried, then 502; unreachable LLM fails at once |
| `tests/test_pat_monitor.py` | Agent tool loop (must call a tool), escalation confirm/reject/unclear, policy overrides, cooldowns, retries and failures, recovery after a failed run, termination |
| `tests/test_pat_api.py` | End-to-end HTTP calls, 503 when the LLM is down, 502 on invalid answers, `/health` |
| `tests/test_llm_service.py` | Ollama health check, error classification, retry helper |
| `tests/pat_fakes.py` | Shared fixtures and `FakeLLM`, which answers by schema name and can script tool calls |

To test against the **real** LLM, follow [Running the API](#running-the-api) and use the examples in [Trying it out](#trying-it-out). The server log shows each LLM request and response, plus any output the guards rejected.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `/pat` returns 503 "No PAT history found" | MongoDB is configured but empty | `uv run python -m pat.seed` |
| Log says "MONGODB_URI is not configured" | You pressed Enter at the prompt, used `--in-memory`, or started with plain `uvicorn` | Start with `uv run python run.py` and paste the connection string. The app still runs, using memory |
| No connection-string prompt appears | Not an interactive terminal, or `MONGODB_URI` is already set | Run it in a normal terminal window; check `echo $MONGODB_URI` (Mac) or `$env:MONGODB_URI` (Windows) |
| 503 `llm_unavailable`, or `/health` says the LLM is unavailable | Ollama isn't running, or the model isn't downloaded | `ollama serve`, and `ollama pull` the configured model (default `qwen2.5:1.5b`); no API restart needed |
| Need to know what happened in a request | | Take the `requestId` from the error body (or the `X-Request-ID` header) and search `logs/app.log` for it. The LLM's prompts and raw answers are in the same lines |
| 502 `llm_invalid_output` | The model's answer kept failing a check (the response lists the problems) | Retry. Small local models fail checks more often; a larger model (`--llm-model qwen2.5:3b`) or a hosted one reduces this |
| `/pat` lists no PATs, or ticks say "terminated" | Demo PATs are stale | `uv run python -m pat.seed --in-flight-only` |
| `/pat/{id}/tick` returns 409 | An escalation is waiting for an answer | Answer it with `/pat/{id}/resume` |
| MongoDB timeout on startup | Network or IP allow-list (Atlas) | Check the Atlas network access list, or unset `MONGODB_URI` to run in memory |
| Windows: `curl` errors about parameters | PowerShell's `curl` alias | Use `Invoke-RestMethod` or `curl.exe` |
| Windows: `ZoneInfoNotFoundError` | Missing time-zone data | Run `uv sync` again; `tzdata` is installed automatically on Windows |
| Port 8000 in use | Another server is running | `uv run python run.py --reload --port 8001` |

## Status and limitations

- **Built:**
  - Milestones M1 to M5 of the plan: synthetic data, prediction engine, Submission Advisor, Approval Intelligence Agent, stored notifications and demo scenarios.
  - Hardening: no fallbacks (503/502 with `/health`), central logging with request ids, startup without a `.env` file, and one configurable LLM for chat and PAT.
- **Not built yet:**
  - M6: interpreting free-text replies from approvers, learning from closed PATs, a backtest report.
  - Teams delivery: notifications are logged and stored only.
- **Local model quality:** the default `qwen2.5:1.5b` was chosen to fit 8 GB Macs (about 1 GB). In testing (December 2026):
  - **PAT:** it was about twice as fast as `llama3.2` (advisor 16 s, ticks 15–20 s) and handled the critical demo PAT correctly. One tick in four still returned 502 for an invented number.
  - **Chat:** it often fails to recognise the requested action. It recognised 1 of 4 clear requests and answered "unsupported" for the rest.
  - **Fix:** a larger model (`--llm-model qwen2.5:3b`) or a hosted one (`--llm-provider`, `--llm-model`) should fix most of these. Because there are no fallbacks, a wrong answer becomes a 502 or an "unsupported" response, never a made-up result.
- **Synthetic data only:** terminations are about 2.5% (the proposal's real figure is about 1%), so the model has enough failure cases to learn from.
- **Branch:** the prototype is on `feature/prototype` and will be merged into `main` once it's stable.
