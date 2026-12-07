# PAT LangGraph workflows

Two graphs in `pat/`. Edges match the compiled graphs (`builder.compile().get_graph()`); keep this file in sync when edges change.

Legend:

- **Purple, bold border**: node calls the LLM. Each LLM call is checked by code. A rejected answer is retried with feedback (up to 2 retries).
- **Grey**: code only (no LLM).
- **Dotted border**: code rules applied to LLM decisions.
- **Orange**: human-in-the-loop `interrupt()`.
- **Red**: request fails. There are **no fallbacks**:
  - An unreachable LLM fails with **503** (checked before the graph starts).
  - An answer that still fails its checks after retries fails with **502**.

## Submission Advisor (`pat/advisor_graph.py`)

Single pass, no checkpointer. Endpoint: `POST /pat/advise`.

```mermaid
flowchart TD
    START([START]) --> precheck{"LLM reachable?<br/><i>/health check in the API</i>"}
    precheck -->|No| fail503["503 llm_unavailable"]
    precheck -->|Yes| extract_signals

    extract_signals["extract_signals<br/><i>LLM: securities, sovereigns, topics</i><br/>check: every name appears in the request text"]
    compute_outlook["compute_outlook<br/><i>Monte Carlo probability, ETA, journey,<br/>similar PATs, candidate risk drivers</i>"]
    assess_risk["assess_risk<br/><i>LLM: rank risk drivers + explain each</i><br/>check: numbers and gates come from the facts"]
    recommend_actions["recommend_actions<br/><i>LLM: pick actions from catalogue + reasons</i><br/>check: grounded, at least one action"]
    summarise["summarise<br/><i>LLM: AI summary paragraph</i><br/>check: grounded, not empty"]
    respond["respond<br/><i>AdvisorResponse + suggested monitoring</i>"]
    fail502["502 llm_invalid_output<br/><i>names the failing step</i>"]

    extract_signals --> compute_outlook
    compute_outlook --> assess_risk
    assess_risk --> recommend_actions
    recommend_actions --> summarise
    summarise --> respond
    respond --> END([END])
    extract_signals -.->|still invalid after 2 retries| fail502
    assess_risk -.-> fail502
    recommend_actions -.-> fail502
    summarise -.-> fail502

    classDef llm fill:#e9e3ff,stroke:#5b3fd6,stroke-width:3px,color:#1d1240
    classDef code fill:#f4f4f5,stroke:#9ca3af,color:#111827
    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#450a0a
    class extract_signals,assess_risk,recommend_actions,summarise llm
    class compute_outlook,respond,precheck code
    class fail503,fail502 fail
```

## Approval Intelligence Agent (`pat/monitor_graph.py`)

One checkpointed thread per PAT (`thread_id = "pat:<id>"`). Endpoints: `POST /pat/{id}/tick`, `POST /pat/{id}/resume`, `POST /pat/monitor/run`.

A failed run leaves no intervention record and sends nothing, and the next tick on the same thread starts cleanly.

```mermaid
flowchart TD
    START([START]) --> precheck{"LLM reachable?"}
    precheck -->|No| fail503["503 llm_unavailable"]
    precheck -->|Yes| load_state

    load_state["load_state<br/><i>load PAT, terminate if event passed,<br/>compute key facts</i>"]

    subgraph react ["agent_reason (ReAct loop, max 4 tool steps)"]
        direction LR
        agent_llm["LLM with bound tools<br/><i>decides which tool to call next;<br/>must call at least one</i>"]
        tools["Tools (code)<br/>get_gate_status · predict_remaining_time<br/>get_reminder_history · get_similar_cases<br/>get_group_coverage · get_queue_status<br/>get_intervention_history"]
        agent_llm -->|tool call| tools
        tools -->|tool result| agent_llm
    end

    assess_health["assess_health<br/><i>LLM: health + explanation</i><br/>check: grounded, correct hours left<br/>rule: may be 1 level more severe, never less"]
    choose_intervention["choose_intervention<br/><i>LLM: action from allowlist, urgency, reason</i><br/>check: grounded reason"]
    policy_check["policy_check<br/><i>on-track: no alerts · critical: at least notify<br/>escalate only if critical · cooldowns ·<br/>coverage hours · urgency floor</i>"]
    confirm_escalation["confirm_escalation<br/><i>interrupt(): ask a person to approve</i>"]
    classify_escalation_reply["classify_escalation_reply<br/><i>LLM: confirmed / rejected / unclear</i>"]
    draft_message["draft_message<br/><i>LLM: title, body, next steps</i><br/>check: grounded, correct hours left"]
    emit_notification["emit_notification<br/><i>Notifier (LogNotifier now, Teams later)</i>"]
    record["record<br/><i>store InterventionRecord (audit trail)</i>"]
    fail502["502 llm_invalid_output<br/><i>names the failing step</i>"]

    load_state -->|PAT closed or terminated| END([END])
    load_state -->|In progress| agent_llm
    agent_llm -->|Final notes| assess_health
    assess_health --> choose_intervention
    choose_intervention --> policy_check
    policy_check -->|No action or suppressed| record
    policy_check -->|Escalation needs approval| confirm_escalation
    policy_check -->|Notify submitter / nudge group| draft_message
    confirm_escalation -->|Resume with reply| classify_escalation_reply
    classify_escalation_reply -->|Confirmed| draft_message
    classify_escalation_reply -->|Rejected or too many unclear| record
    classify_escalation_reply -->|Unclear: ask again| confirm_escalation
    draft_message --> emit_notification
    emit_notification --> record
    record --> END2([END])
    agent_llm -.->|no tool call after 2 nudges| fail502
    assess_health -.->|still invalid after 2 retries| fail502
    choose_intervention -.-> fail502
    classify_escalation_reply -.-> fail502
    draft_message -.-> fail502

    classDef llm fill:#e9e3ff,stroke:#5b3fd6,stroke-width:3px,color:#1d1240
    classDef code fill:#f4f4f5,stroke:#9ca3af,color:#111827
    classDef guard fill:#f4f4f5,stroke:#6b7280,stroke-dasharray:5 3,color:#111827
    classDef human fill:#ffedd5,stroke:#c2410c,stroke-width:2px,color:#431407
    classDef fail fill:#fee2e2,stroke:#b91c1c,color:#450a0a
    class agent_llm,assess_health,choose_intervention,classify_escalation_reply,draft_message llm
    class load_state,tools,emit_notification,record,precheck code
    class policy_check guard
    class confirm_escalation human
    class fail503,fail502 fail
```

`agent_reason` is one LangGraph node; the subgraph shows the loop inside it. The "LLM reachable?" check runs in the API endpoint before the graph starts. It isn't a graph node.

In `POST /pat/monitor/run`, a 502-type failure for one PAT is reported as `"status": "failed"` for that PAT and the run continues. An unreachable LLM fails the whole run with 503.

## LLM call sites

| Graph | Node | LLM call | Output schema | Check (a failure triggers a retry with feedback) |
|---|---|---|---|---|
| Advisor | `extract_signals` | `invoke_structured` | `SignalExtraction` | Every name appears in the request text |
| Advisor | `assess_risk` | `invoke_structured` | `RiskRanking` (ids are a `Literal` of computed drivers) | At least one driver; each "why" grounded and not empty |
| Advisor | `recommend_actions` | `invoke_structured` | `ActionChoices` (ids are a `Literal` of the catalogue) | At least one action; each reason grounded and not empty |
| Advisor | `summarise` | `invoke_structured` | `AdvisorSummary` | Grounded and not empty |
| Agent | `agent_reason` | `bind_tools` + `invoke` loop | Tool calls, then notes | At least one valid tool call; unknown tools get an error message back; step limit |
| Agent | `assess_health` | `invoke_structured` | `HealthJudgement` | Explanation grounded; "hours left" correct |
| Agent | `choose_intervention` | `invoke_structured` | `InterventionChoice` (action is a `Literal` of the allowlist) | Reason grounded, then `policy_check` rules |
| Agent | `classify_escalation_reply` | `invoke_structured` | `EscalationReply` | Format only |
| Agent | `draft_message` | `invoke_structured` | `DraftMessage` | Title and body present; grounded; "hours left" correct |

Every PAT call goes through `pat/llm.py`, and every retry through `llm_service.call_with_retries`. The chat graph uses the same helper for tool selection, parameter extraction and confirmation classification.
