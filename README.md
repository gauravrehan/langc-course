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
- [Trying it out](#trying-it-out)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Status and limitations](#status-and-limitations)

## How the PAT prototype works

**Design rule: the LLM reasons and writes; code computes every number and checks every LLM output.**

### Submission Advisor (`POST /pat/advise`)

| Step | Done by | What happens |
|---|---|---|
| Extract signals | LLM | Finds companies, countries and sensitive topics in the request text |
| Validate signals | Code | Keeps only names that actually appear in the text |
| Compute outlook | Code | Simulates the remaining approval gates thousands of times using synthetic history: chance of approval before the event, expected completion time, similar past PATs, candidate risk drivers |
| Assess risk | LLM | Ranks the risk drivers and explains each one |
| Recommend actions | LLM | Picks actions from a fixed catalogue in `pat/pat_config.json` |
| Summarise | LLM | Writes a short outlook for the submitter |
| Validate output | Code | Rejects any number not in the facts; retries once, then falls back to a template |

### Approval Intelligence Agent (`POST /pat/{id}/tick`)

One monitoring pass for one PAT. Each PAT has its own LangGraph thread (`pat:<id>`), so its history is checkpointed.

| Step | Done by | What happens |
|---|---|---|
| Load state | Code | Loads the PAT; marks it terminated if the event has passed |
| Agent reasoning | LLM + tools | The LLM chooses which tools to call: gate status, prediction, approver working hours, reminders, queue, earlier interventions. If tool calling fails, code runs all tools instead |
| Assess health | LLM | Rates the PAT on track, at risk or critical, and explains why. Code may override: the LLM may be one level more cautious than the statistics, never less |
| Choose intervention | LLM | Picks `none`, `notify_submitter`, `nudge_approval_group` or `escalate_to_backup` |
| Policy check | Code | No alerts for on-track PATs; critical PATs always get at least a submitter notification; escalation only for critical PATs; cooldowns between repeats; respects approver working hours; urgency floor |
| Confirm escalation | Human | Escalation pauses (`interrupt()`) until a person replies via `/pat/{id}/resume` |
| Draft message | LLM | Writes the notification. Code rejects invented numbers or a wrong "hours left", and uses a template instead |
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
| `.claude/settings.json`, `.cursorignore`, `.aiexclude` | Keep AI tools away from `learn/` (and any stray `.env`) |

## Prerequisites

| Tool | Why | Mac | Windows |
|---|---|---|---|
| **uv** | Installs Python 3.13 and the dependencies, and runs everything | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (or `brew install uv`) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| **Ollama** | Runs the local LLM (`llama3.2`) | Download from [ollama.com](https://ollama.com/download) or `brew install ollama` | Download the installer from [ollama.com](https://ollama.com/download) |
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
ollama pull llama3.2                # one-time model download (about 2 GB)
```

### Windows (PowerShell)

```powershell
git clone https://github.com/gauravrehan/langc-course.git
cd langc-course
git checkout feature/prototype
uv sync
ollama pull llama3.2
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
| `--llm-provider` | `PAT_LLM_PROVIDER` | `ollama` | Any provider supported by LangChain's `init_chat_model` |
| `--llm-model` | `PAT_LLM_MODEL` | `llama3.2:latest` | Model name for that provider |
| `--host`, `--port`, `--reload` | | `127.0.0.1`, `8000`, off | Server address; restart on code changes |

The chat feature always uses `llama3.2` on Ollama; it is set in `chat_graph.py`.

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
```

`uv run uvicorn chat:app --reload` also still works; it uses in-memory storage unless `MONGODB_URI` is set in the environment.

The API is at <http://localhost:8000>. Open **<http://localhost:8000/docs>** for interactive documentation where you can call every endpoint from the browser.

## Trying it out

The simplest way is the interactive docs at <http://localhost:8000/docs>. The command-line equivalents follow.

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
uv run python -m unittest discover -s tests                     # everything (59 tests, about 10 seconds)
uv run python -m unittest tests.test_pat_monitor                # one file
uv run python -m unittest tests.test_pat_monitor.MonitorGraphTests.test_confirmed_escalation_sends_notification_to_backup   # one test
```

| File | Covers |
|---|---|
| `tests/test_chat_workflow.py` | Chat graph: tool selection, parameter collection, confirmation, retries |
| `tests/test_pat_predict.py` | Synthetic data patterns, prediction engine, working-hours maths, guard checks |
| `tests/test_pat_advisor.py` | Advisor flow, rejection of invented names and numbers, retry and template fallback, behaviour when the LLM is down |
| `tests/test_pat_monitor.py` | Agent tool loop and fallback, escalation confirm/reject/unclear, policy overrides, cooldowns, termination |
| `tests/test_pat_api.py` | End-to-end HTTP calls to the `/pat` endpoints |
| `tests/pat_fakes.py` | Shared fixtures and `FakeLLM`, which answers by schema name and can script tool calls |

To test against the **real** LLM, follow [Running the API](#running-the-api) and use the examples in [Trying it out](#trying-it-out). The server log shows each LLM request and response, plus any output the guards rejected.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `/pat` returns 503 "No PAT history found" | MongoDB is configured but empty | `uv run python -m pat.seed` |
| Log says "MONGODB_URI is not configured" | You pressed Enter at the prompt, used `--in-memory`, or started with plain `uvicorn` | Start with `uv run python run.py` and paste the connection string. The app still runs, using memory |
| No connection-string prompt appears | Not an interactive terminal, or `MONGODB_URI` is already set | Run it in a normal terminal window; check `echo $MONGODB_URI` (Mac) or `$env:MONGODB_URI` (Windows) |
| LLM connection errors, or every message comes from the template | Ollama isn't running, or the model isn't downloaded | `ollama serve` and `ollama pull llama3.2` |
| `/pat` lists no PATs, or ticks say "terminated" | Demo PATs are stale | `uv run python -m pat.seed --in-flight-only` |
| `/pat/{id}/tick` returns 409 | An escalation is waiting for an answer | Answer it with `/pat/{id}/resume` |
| MongoDB timeout on startup | Network or IP allow-list (Atlas) | Check the Atlas network access list, or unset `MONGODB_URI` to run in memory |
| Windows: `curl` errors about parameters | PowerShell's `curl` alias | Use `Invoke-RestMethod` or `curl.exe` |
| Windows: `ZoneInfoNotFoundError` | Missing time-zone data | Run `uv sync` again; `tzdata` is installed automatically on Windows |
| Port 8000 in use | Another server is running | `uv run python run.py --reload --port 8001` |

## Status and limitations

- **Built:** milestones M1 to M5 of the plan: synthetic data, prediction engine, Submission Advisor, Approval Intelligence Agent, stored notifications and demo scenarios.
- **Not built yet:**
  - M6: interpreting free-text replies from approvers, learning from closed PATs, a backtest report.
  - Teams delivery: notifications are logged and stored only.
- **Local model quality:** `llama3.2` (3B) sometimes picks weak actions or writes misleading sentences. The guards and policy rules catch wrong numbers and unsafe actions, but the wording can still be clumsy. Setting `PAT_LLM_PROVIDER` and `PAT_LLM_MODEL` to a stronger model should improve it.
- **Synthetic data only:** terminations are about 2.5% (the proposal's real figure is about 1%), so the model has enough failure cases to learn from.
- **Branch:** the prototype is on `feature/prototype` and will be merged into `main` once it's stable.
