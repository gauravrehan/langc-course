# PAT AI Intelligence: prototype plan

## Status

Last updated 2026-12-06, branch `feature/prototype`. This document describes the prototype as built. Section 15 logs how it changed from the original plan.

| Milestone | Status |
|---|---|
| M1 Models, repository, synthetic data, seed | Done |
| M2 Prediction engine and agent tools | Done |
| M3 Submission Advisor graph and `/pat/advise` | Done |
| M4 Approval Intelligence Agent graph, tick/events/health/resume | Done |
| M5 Notifications (stored + logged), monitor run, demo scenarios | Done |
| Hardening: no fallbacks, `/health`, logging, startup without `.env`, one configurable LLM | Done |
| M6 Reply interpretation, learning loop, backtest script | Not started |
| Teams delivery | Future |

## 1. Goal and scope

Build a working prototype of the two capabilities in the PAT AI Intelligence proposal, inside this repo and alongside the existing chat API:

- **Submission Advisor**: before a PAT is submitted, predict the approval outlook, explain the risks and recommend actions.
- **Approval Intelligence Agent**: after submission, monitor the PAT, reason about its risk, choose an intervention and draft a notification message.

**Design rules:**

- **LLM nodes reason and write; code computes.** LLM nodes do the understanding, reasoning, decisions and writing. Code computes the numbers (probabilities, durations, countdowns, gate states) and checks every LLM output before it is used.
- **No fallbacks.** If the LLM is unreachable, the request fails with 503. If an answer keeps failing its checks after retries, the request fails with 502. Code never substitutes its own text for an LLM answer.

**In scope:** synthetic data stored in MongoDB, a prediction engine, two LangGraph graphs, REST endpoints, channel-neutral notification payloads, health check, logging, and offline tests.

**Out of scope:** real PAT data, Teams or email delivery (left as an extension point, see section 8), authentication, and a front-end UI.

### Decisions

| Topic | Decision |
|---|---|
| Code layout | New `pat/` package, plus shared modules at the repo root (`llm_service.py`, `logging_config.py`, `startup.py`, `run.py`) |
| Storage | MongoDB for PAT data. Without a connection string, in-memory storage, used by tests and offline runs |
| Secrets | No `.env` file. The MongoDB connection string is entered at startup through a hidden prompt, or taken from the environment |
| Delivery | No Teams integration yet. The agent produces a notification payload and stores it; a `Notifier` interface leaves room for Teams later |
| LLM | One model for chat and PAT, set with `--llm-provider` / `--llm-model`. Default: Ollama `qwen2.5:1.5b` (fits 8 GB RAM). A hosted model is planned later |
| Failures | No fallbacks: 503 when the LLM is unavailable, 502 after retries when an answer fails its checks |

## 2. Code layout

```
run.py               # API launcher: startup options, hidden MongoDB prompt, logging, uvicorn
startup.py           # shared startup options and configure()
llm_service.py       # the configured LLM (create_chat_model), availability check, 503/502 errors, retry helper
logging_config.py    # console + rotating logs/app.log, request ids, text/JSON
chat.py              # FastAPI app: /chat, /health, error handlers, request logging; mounts /pat
pat/
  models.py          # Pydantic: PatRequest, GateEvent, Outlook, HealthAssessment, InterventionRecord, Notification, ...
  repository.py      # PatRepository interface; MongoPatRepository + InMemoryPatRepository
  data.py            # synthetic history and in-flight generator, demo scenarios
  seed.py            # CLI: generate synthetic data and load it into MongoDB
  clock.py           # coverage hours, time buckets, business-hour arithmetic
  config.py          # loads pat_config.json
  predict.py         # gate-duration model, Monte Carlo outlook, similar PATs, risk drivers (no LLM)
  tools.py           # agent tools bound to one PAT and time
  llm.py             # PAT access to the configured LLM (invoke_structured, bind_tools)
  guards.py          # checks on LLM text: numbers, gates, entities, time left
  advisor_graph.py   # Submission Advisor StateGraph
  monitor_graph.py   # Approval Intelligence Agent StateGraph
  notify.py          # Notifier interface; LogNotifier for now
  runtime.py         # PatContext passed as LangGraph runtime context
  api.py             # FastAPI APIRouter: /pat/...
  pat_config.json    # gates, gate paths, regions, coverage hours, thresholds, action catalogues
tests/               # test_pat_predict, test_pat_advisor, test_pat_monitor, test_pat_api, test_llm_service, pat_fakes
docs/                # this plan, pat_workflows.md (flowcharts)
postman/             # Postman collection for every endpoint
```

`chat.py` mounts the PAT router. The monitor graph reuses the checkpointer from `chat_graph.py`.

## 3. Storage (MongoDB)

Same database as the checkpointer (`MONGODB_DATABASE`), with separate collections:

| Collection | Contents |
|---|---|
| `pat_history` | Synthetic historical PATs with their full gate journeys (used for prediction and similar-case lookup) |
| `pat_requests` | In-flight PATs submitted through the API |
| `pat_gate_events` | Workflow events (submitted, gate approved, reminder sent, terminated, approved) |
| `pat_interventions` | Agent decisions: assessment, tool calls, proposed and final action, policy notes, outcome, notification |
| `pat_lessons` | Reserved for the learning loop (M6) |

- **Repository:** `repository.py` defines a `PatRepository` interface. `MongoPatRepository` is used when a connection string is given; otherwise `InMemoryPatRepository`, which the API seeds automatically on first use.
- **Tests:** always use the in-memory repository, so they stay offline.
- **Seeding:** `uv run python -m pat.seed` asks for the connection string, generates the synthetic data and loads it. It replaces the PAT collections only, never the checkpoint collections. `--in-flight-only` refreshes the demo PATs.
- **Indexes:** `pat_history` on `(event_type, region)` and `submitted_at`; `pat_gate_events` on `(pat_id, timestamp)`; `pat_interventions` on `(pat_id, created_at)`.
- **Prediction data:** the prediction engine loads `pat_history` into memory once when the API starts. Restart after reseeding history.

## 4. Data model (synthetic)

- **PatRequest:** title, description (free text), event type (media / conference / client / internal), region, city, event time, speaker role, submitter, securities, sovereign entities, cross-region flag. An in-flight `Pat` adds id, submit time, status and gates.
- **Gate journey:** ordered gates (RM, SA, CG, plus CC for media), each with a status, start and end time, and reminders sent.
- **Generator patterns:**
  - CG is slow under high queue load.
  - Weekends and after-hours are slow.
  - Media events and sovereign entities add review time.
  - About 20% of PATs are submitted late.
  - Reviewers defer far-off PATs and rush urgent ones, and a few PATs are missed in the queue (stalled).
  - Result: about 2.5% terminations (about 70% blocked at CG) and about 18% last-minute approvals.
- **Volume:**
  - About 5,000 historical PATs (fixed seed, reproducible).
  - 20 in-flight PATs. The first three are fixed demo scenarios: critical, at risk and on track.

## 5. Prediction engine (`predict.py`, code only, no LLM)

- **Gate durations:**
  - Grouped by gate, event type, time bucket, queue load and complexity, falling back to coarser groups when data is thin.
  - Matched on hours-to-event at gate start.
  - Terminated PATs are kept as censored samples.
  - A gate that has run longer than almost all similar cases is treated as stalled.
- **Outlook:** Monte Carlo over the remaining gates gives the chance of finishing before the event, the P50 and P90 ETA, and a confidence level. It is seeded per PAT and time, so results are reproducible.
- **Similar PATs:** a weighted feature distance gives the nearest neighbours, with their on-time rate, last-minute rate, median approval time and slowest gate.
- **Live facts:** current queue load per gate, blocking gate, time remaining, approver coverage, and candidate risk drivers.
- **Agent access:** these are wrapped as tools in `tools.py` so the agent can call them.

## 6. Graph A: Submission Advisor

```
extract_signals      LLM  securities, sovereign entities, sensitive topics
                          check: every name appears in the request text
compute_outlook      code probability, ETA, expected journey, similar PATs, candidate risk drivers
assess_risk          LLM  rank the computed risk drivers + explain each
                          check: numbers and gates come from the facts, not empty
recommend_actions    LLM  pick from the action catalogue (before / after submit) with reasons
                          check: grounded, at least one action
summarise            LLM  "AI Summary" paragraph
                          check: grounded, not empty
respond              code AdvisorResponse + suggested monitoring preferences
```

It is a single pass with no interrupts, run with `POST /pat/advise`. Each LLM check failure is retried with feedback (up to 2 retries), then the request fails with 502.

## 7. Graph B: Approval Intelligence Agent (one thread per PAT, `thread_id = "pat:<id>"`)

```
load_state           code current PAT; terminate if the event has passed; key facts
agent_reason         LLM + tools (ReAct loop, max 4 tool steps, must call at least one tool):
                       get_gate_status, predict_remaining_time, get_reminder_history,
                       get_similar_cases, get_group_coverage, get_queue_status,
                       get_intervention_history
assess_health        LLM  health (on_track/at_risk/critical) + explanation
                          check: grounded, correct "hours left"
                          rule: may be one level more severe than the statistics, never less
choose_intervention  LLM  action from the allowlist, urgency, reason (check: grounded)
policy_check         code no alerts when on track; critical always notifies; escalation only when
                          critical; cooldowns; coverage hours; urgency floor
  ├─ no action / suppressed → record
  ├─ escalate               → confirm_escalation: interrupt() for a person
  │                             → classify_escalation_reply (LLM) → draft_message | record | ask again
  └─ notify / nudge         → draft_message
draft_message        LLM  title, body, next steps (check: grounded, correct "hours left")
emit_notification    code Notification payload to the Notifier (LogNotifier for now)
record               code store InterventionRecord (audit trail)
```

How it gets triggered:

- `POST /pat/{id}/tick` runs one monitoring pass.
- `POST /pat/{id}/resume` answers an escalation question.
- `POST /pat/monitor/run` runs a pass over every in-flight PAT. A PAT that fails is reported as `failed` and the others continue.
- `POST /pat/{id}/events` feeds in workflow changes (gate approved, reminder sent).

A failed run records nothing and sends nothing, and the next tick starts cleanly. Flowcharts are in `docs/pat_workflows.md`.

**Reply interpretation (M6, not built):** `POST /pat/{id}/reply` would use the LLM to classify a free-text approver or submitter reply into an intent (OOO, needs info, will review by X, approved elsewhere).

## 8. Notifications (future delivery integration)

- **The payload:** `Notification` is a channel-neutral model: PAT id, audience, recipient, urgency, title, body, health, termination risk, time remaining, blocking gate, recommended steps, reminder count, and links.
- **The interface:** `Notifier` has one method, `send(notification)`. The only implementation for now is `LogNotifier`, which logs it.
- **Storage:** every notification is saved with its intervention in `pat_interventions` and can be read with `GET /pat/{id}/notifications`.
- **Future:** a `TeamsNotifier` maps `Notification` to an Adaptive Card and posts it through a webhook or bot. Other channels plug in the same way, with no graph changes.

## 9. Learning loop (M6, not built)

When a PAT reaches a final state, an LLM node would write a structured post-mortem: root cause, the gate that blocked it, which intervention helped, and a lesson. These would be stored in `pat_lessons` and offered to the agent for similar PATs.

## 10. API summary

| Method | Path | Purpose |
|---|---|---|
| POST | `/pat/advise` | Submission Advisor outlook |
| GET | `/pat` | In-flight PATs (`?status=all` for every PAT) |
| POST | `/pat` | Submit a PAT |
| POST | `/pat/{id}/events` | Workflow state change |
| POST | `/pat/{id}/tick` | Run the agent once (optional `asOf`) |
| POST | `/pat/{id}/resume` | Confirm or cancel an escalation (interrupt) |
| POST | `/pat/monitor/run` | Run the agent over all in-flight PATs |
| GET | `/pat/{id}/health` | Outlook, blocker, countdown, decision history, pending question |
| GET | `/pat/{id}/notifications` | Notification payloads produced for this PAT |
| GET | `/pat/{id}/coverage` | Whether the blocking approval group is working now |
| GET | `/health` | LLM and MongoDB status (200 ok, 503 unavailable) |

LLM-backed endpoints return 503 `llm_unavailable` or 502 `llm_invalid_output`. Error bodies include a `requestId` for finding the request in the logs.

## 11. Guardrails

- **Grounding:** numbers, gate names and entities in LLM output must come from the given facts, and any "hours left" phrase must match the real time left.
- **Retry, then fail:** a rejected answer is retried with feedback up to 2 times, then the request fails with 502. There are no templates or defaults.
- **Fail fast:** an unreachable LLM or missing model returns 503 before any work starts. Calls time out after `LLM_TIMEOUT_S` (default 120 s).
- **Allowlist:** the LLM chooses actions only from `pat_config.json`. It can never approve a PAT or change a gate.
- **Code rules:** the health severity rule and `policy_check` apply deterministic rules to valid LLM decisions. These are rules, not fallbacks.
- **Human in the loop:** escalations go through `interrupt()`.
- **Bounded loops:** the ReAct loop has a step limit, and the agent must call at least one tool.
- **Audit trail:** every decision is stored with the assessment, the tool calls, the proposed and final action and the policy notes. Every step is logged with the request id.

## 12. LLM setup

- **One model for both features:** `llm_service.create_chat_model()` builds the one configured model, used by chat (`chat_graph.py`) and PAT (`pat/llm.py`).
  - Choose it at startup with `--llm-provider` and `--llm-model`, or the `LLM_PROVIDER` and `LLM_MODEL` environment variables.
  - Default: Ollama `qwen2.5:1.5b`.
- **Calls:** structured outputs use `with_structured_output(..., method="json_schema")`, and the agent uses `bind_tools`. Every call goes through `llm_service.call_with_retries`.
- **Local-model limitation:** small models fail checks more often, which shows up as 502s; and `qwen2.5:1.5b` often doesn't recognise chat actions. A larger model (`qwen2.5:3b`) or a hosted one should fix this.

## 13. Testing (offline)

- **Setup:** tests clear `MONGODB_URI` before import and use `InMemoryPatRepository` and `InMemorySaver`. A fake LLM is patched into `pat.llm.llm`; API tests patch the availability check.
- **Prediction:** deterministic seed, plus checks that the outputs look right (late submissions get a lower probability, CG blocks under load).
- **Graphs and guardrails:**
  - An invented name or number is retried, then fails with 502.
  - An unreachable LLM fails at once.
  - The agent must call a tool.
  - Policy overrides work, and a duplicate notification is suppressed.
  - An escalation pauses at the interrupt.
  - A failed run leaves the next tick clean.
- **API:** 503 and 502 responses, `/health`, and request ids in headers, logs and error bodies.
- **Backtest script (M6, not built):** replay the history and report calibration (Brier score), how far ahead of termination alerts fire, and alert precision.

## 14. Milestones

| # | Deliverable | Done when |
|---|---|---|
| M1 | `models`, `repository` (Mongo + in-memory), `data`, `seed` | Synthetic history loads into MongoDB and reproduces the proposal's patterns; tests pass |
| M2 | `predict` + `tools` | Outlook, similar PATs and blocker computed; unit tests pass |
| M3 | Advisor graph + `/pat/advise` | Grounded advisor response end to end with the local LLM; fake-LLM tests pass |
| M4 | Agent graph + tick/events/health/resume | Agent reasons with tools, chooses an action, checks policy, handles the interrupt |
| M5 | `notify` + monitor run + demo scenarios | Demo shows PATs at different risk levels, with stored notifications |
| M6 (stretch) | Reply interpretation, learning loop, backtest | Lessons are reused; backtest metrics reported |
| Future | `TeamsNotifier` | Notifications delivered to Teams as Adaptive Cards |

## 15. Decision log (changes from the original plan)

- **2026-11, synthetic data:** it models deferred reviews, last-minute rushes and stalled PATs. Terminations are about 2.5%, higher than the proposal's 1%, so the model has enough failure cases to learn from.
- **2026-11, prediction:** gate-duration groups gained a complexity flag (sovereign entities or 3+ securities), and terminated PATs are kept as censored samples. Without them, stuck PATs looked safe.
- **2026-11, guardrails:** a critical PAT always notifies at least the submitter, urgency has a floor by health, and any "N hours left" phrase must match the real time left.
- **2026-11, agent facts:** the agent's facts start with plain-English key facts, because a small local model confused "hours pending" with "hours left".
- **2026-11, endpoints:** `GET /pat` and `GET /pat/{id}/coverage` were added.
- **2026-12, no `.env` file:** the MongoDB connection string is entered through a hidden prompt at startup; `python-dotenv` was removed.
- **2026-12, no fallbacks:** every template, default and "run all tools" fallback was removed, in PAT and chat.
  - The original plan had them; at the user's request, failures are now surfaced instead: 503 for an unavailable LLM, 502 after retries.
  - `GET /health` was added.
  - The original `validate_signals` and `validate_output` nodes became retry checks inside the LLM nodes.
- **2026-12, logging:** central logging with request ids, a rotating log file, and INFO lines for every decision.
- **2026-12, one LLM setting:** the chat feature's hard-coded model was removed, and both features use one configured model.
  - The default changed from `llama3.2` (about 2 GB RAM) to `qwen2.5:1.5b` (about 1 GB), to fit an 8 GB Mac.
  - Trade-off: faster and better on the critical demo PAT, but weaker at chat tool selection.
