"""Submission Advisor: predicts and explains a PAT's approval outlook before it is submitted.

    extract_signals (LLM) -> compute_outlook -> assess_risk (LLM)
      -> recommend_actions (LLM) -> summarise (LLM) -> respond

LLM nodes read the request text and the computed facts; code computes every
number and checks every LLM answer. A rejected answer is retried with
feedback; if it keeps failing, the request fails (no fallbacks).
"""

import json
import logging
from datetime import UTC, datetime
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, create_model
from typing_extensions import TypedDict

from pat import llm as pat_llm
from pat.clock import format_local
from pat.config import gate_display_name, load_config
from pat.guards import allowed_numbers, filter_entities, grounding_problems
from pat.models import (
    AdvisorResponse,
    ExtractedSignals,
    Outlook,
    PatRequest,
    RecommendedAction,
    RiskDriver,
    SimilarSummary,
)
from pat.predict import candidate_risk_drivers, current_loads
from pat.runtime import PatContext

MAX_RECOMMENDED_ACTIONS = 6

logger = logging.getLogger(__name__)


class AdvisorState(TypedDict, total=False):
    request: dict[str, Any]
    as_of: str
    signals: dict[str, Any]
    outlook: dict[str, Any]
    similar: dict[str, Any]
    candidates: list[dict[str, Any]]
    facts: dict[str, Any]
    risk_drivers: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    summary: str
    response: dict[str, Any]


# --------------------------------------------------------------------------
# LLM output schemas
# --------------------------------------------------------------------------


class SignalExtraction(BaseModel):
    securities: list[str] = Field(
        default_factory=list,
        description="Companies, issuers or securities named in the text, exactly as written.",
    )
    sovereign_entities: list[str] = Field(
        default_factory=list,
        description="Countries or sovereign issuers named in the text, exactly as written.",
    )
    sensitive_topics: list[str] = Field(
        default_factory=list,
        description="Short phrases from the text that a compliance reviewer would look at closely.",
    )


class AdvisorSummary(BaseModel):
    summary: str = Field(description="Three or four sentences for the submitter.")


def _risk_ranking_schema(driver_ids: list[str]) -> type[BaseModel]:
    ranked = create_model(
        "RankedDriver",
        id=(Literal[tuple(driver_ids)], Field(description="A driver id from the list.")),
        why=(str, Field(description="One sentence on why it matters for this PAT, using only the given facts.")),
    )
    return create_model("RiskRanking", drivers=(list[ranked], Field(description="Most important first.")))


def _action_choice_schema(action_ids: list[str]) -> type[BaseModel]:
    choice = create_model(
        "ActionChoice",
        id=(Literal[tuple(action_ids)], Field(description="An action id from the catalogue.")),
        reason=(str, Field(description="One sentence tying the action to this PAT's facts.")),
    )
    return create_model("ActionChoices", actions=(list[choice], Field(description="Two to five actions.")))


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _request(state: AdvisorState) -> PatRequest:
    return PatRequest.model_validate(state["request"])


def _as_of(state: AdvisorState) -> datetime:
    return datetime.fromisoformat(state["as_of"])


def _request_text(request: PatRequest) -> str:
    return f"{request.title}\n{request.description}"


def _allowed_gates(state: AdvisorState) -> set[str]:
    return {step["gate"] for step in state["outlook"]["journey"]}


def _facts_json(state: AdvisorState) -> str:
    return json.dumps(state["facts"], indent=1, default=str)


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------


def extract_signals(state: AdvisorState) -> dict[str, Any]:
    """LLM lists names from the request text; every name must appear in that text."""
    request = _request(state)
    text = _request_text(request)

    def check(result: SignalExtraction) -> list[str]:
        names = result.securities + result.sovereign_entities + result.sensitive_topics
        _, invented = filter_entities(names, text)
        if invented:
            return ["these items are not written in the request text: " + ", ".join(invented)]
        return []

    result = pat_llm.invoke_structured(
        SignalExtraction,
        [
            (
                "system",
                "You read public appearance requests for a compliance approval workflow. "
                "Extract three lists, copying names exactly as written in the text:\n"
                "- securities: companies, banks or issuers (for example 'Acme Corp').\n"
                "- sovereign_entities: countries or governments (for example 'France').\n"
                "- sensitive_topics: subject phrases a reviewer would check, not company or country names.\n"
                "Never put a company in sensitive_topics. Do not infer names that are not written. "
                "Return empty lists when nothing applies.",
            ),
            ("human", text),
        ],
        "advisor.extract_signals",
        check,
    )
    signals = ExtractedSignals(
        securities=_dedupe(result.securities),
        sovereign_entities=_dedupe(result.sovereign_entities),
        sensitive_topics=_dedupe(result.sensitive_topics),
    )
    logger.info(
        "Advisor signals: %d securities, %d sovereign entities, %d sensitive topics",
        len(signals.securities), len(signals.sovereign_entities), len(signals.sensitive_topics),
    )
    return {"signals": signals.model_dump(mode="json")}


def _dedupe(items: list[str]) -> list[str]:
    seen: list[str] = []
    for item in (item.strip() for item in items):
        if item and item not in seen:
            seen.append(item)
    return seen


def compute_outlook(state: AdvisorState, runtime: Runtime[PatContext]) -> dict[str, Any]:
    config = load_config()
    request = _request(state)
    as_of = _as_of(state)
    signals = ExtractedSignals.model_validate(state["signals"])
    # Entities the submitter entered plus validated ones found in the text.
    enriched = request.model_copy(update={
        "securities": sorted(set(request.securities) | set(signals.securities)),
        "sovereign_entities": sorted(set(request.sovereign_entities) | set(signals.sovereign_entities)),
    })
    ctx = runtime.context
    loads = current_loads(ctx.repo.list_pats("in_progress"), config)
    outlook = ctx.model.outlook(enriched, as_of, loads)
    similar = ctx.model.similar(enriched, as_of)
    candidates = candidate_risk_drivers(enriched, as_of, outlook, loads, similar, signals, config)
    facts = {
        "event": {
            "type": request.event_type,
            "region": request.region,
            "city": request.city,
            "localTime": format_local(request.event_time, request.region, config),
            "hoursToEvent": outlook.hours_to_event,
        },
        "outlook": {
            "probabilityOnTimePct": outlook.probability_pct,
            "hoursToCompleteP50": outlook.hours_to_complete_p50,
            "hoursToCompleteP90": outlook.hours_to_complete_p90,
            "estimatedCompletion": format_local(outlook.p50_eta, request.region, config),
            "confidence": outlook.confidence,
        },
        "journey": [
            {"gate": step.gate, "name": step.display_name, "expectedHoursP50": step.expected_hours_p50}
            for step in outlook.journey
        ],
        "similarPats": similar.model_dump(mode="json", by_alias=True, exclude={"examples"}),
        "riskDrivers": [driver.model_dump(include={"id", "label", "detail", "impact"}) for driver in candidates],
    }
    logger.info(
        "Advisor outlook for %s %s event in %.1f h: %d%% on time (%s confidence), "
        "P50 %.1f h, similar PATs on time %d%%, %d risk drivers: %s",
        request.region, request.event_type, outlook.hours_to_event, outlook.probability_pct,
        outlook.confidence, outlook.hours_to_complete_p50, similar.on_time_rate_pct,
        len(candidates), [driver.id for driver in candidates],
    )
    return {
        "outlook": outlook.model_dump(mode="json"),
        "similar": similar.model_dump(mode="json"),
        "candidates": [driver.model_dump(mode="json") for driver in candidates],
        "facts": facts,
    }


def assess_risk(state: AdvisorState) -> dict[str, Any]:
    """LLM ranks the code-computed risk drivers and explains each one."""
    candidates = [RiskDriver.model_validate(item) for item in state["candidates"]]
    if not candidates:
        return {"risk_drivers": []}
    impact_order = {"high": 0, "medium": 1, "low": 2}
    by_id = {driver.id: driver for driver in candidates}
    allowed = allowed_numbers(state["facts"])
    gates = _allowed_gates(state)

    def check(result: BaseModel) -> list[str]:
        if not result.drivers:
            return ["rank at least one risk driver"]
        problems = []
        for item in result.drivers:
            why = item.why.strip()
            if not why:
                problems.append(f"the explanation for {item.id} is empty")
            for problem in grounding_problems(why, allowed, gates):
                problems.append(f"the explanation for {item.id} has {problem}")
        return problems

    result = pat_llm.invoke_structured(
        _risk_ranking_schema(list(by_id)),
        [
            (
                "system",
                "You are a compliance workflow analyst. Rank the risk drivers by how much they "
                "threaten approval before the event. For each, write one sentence explaining why. "
                "Use only numbers and facts from the JSON. Do not invent numbers.",
            ),
            ("human", _facts_json(state)),
        ],
        "advisor.assess_risk",
        check,
    )
    ranked: list[RiskDriver] = []
    for item in result.drivers:
        if item.id not in {seen.id for seen in ranked}:
            ranked.append(by_id[item.id].model_copy(update={"why": item.why.strip()}))
    # Drivers the LLM didn't rank are still facts: list them after the ranked ones.
    seen_ids = {driver.id for driver in ranked}
    ranked += sorted(
        (driver for driver in candidates if driver.id not in seen_ids),
        key=lambda driver: impact_order[driver.impact],
    )
    return {"risk_drivers": [driver.model_dump(mode="json") for driver in ranked]}


def recommend_actions(state: AdvisorState) -> dict[str, Any]:
    """LLM picks actions from the catalogue and explains each one."""
    catalogue = {action["id"]: action for action in load_config()["advisorActions"]}
    facts = dict(state["facts"])
    facts["rankedDrivers"] = [driver["id"] for driver in state["risk_drivers"]]
    allowed = allowed_numbers(state["facts"])
    gates = _allowed_gates(state)

    def check(result: BaseModel) -> list[str]:
        if not result.actions:
            return ["choose at least one action"]
        problems = []
        for item in result.actions:
            reason = item.reason.strip()
            if not reason:
                problems.append(f"the reason for {item.id} is empty")
            for problem in grounding_problems(reason, allowed, gates):
                problems.append(f"the reason for {item.id} has {problem}")
        return problems

    result = pat_llm.invoke_structured(
        _action_choice_schema(list(catalogue)),
        [
            (
                "system",
                "You advise a research analyst submitting a public appearance request. Choose the "
                "actions from the catalogue that best reduce this PAT's approval risk, most useful "
                "first. Give a one-sentence reason for each based on the facts. Do not invent numbers.\n\n"
                "Catalogue:\n" + json.dumps(list(catalogue.values()), indent=1),
            ),
            ("human", json.dumps(facts, indent=1, default=str)),
        ],
        "advisor.recommend_actions",
        check,
    )
    chosen: list[RecommendedAction] = []
    for item in result.actions:
        if item.id in {action.id for action in chosen}:
            continue
        action = catalogue[item.id]
        chosen.append(RecommendedAction(id=item.id, phase=action["phase"], label=action["label"], reason=item.reason.strip()))
    logger.info("Advisor recommended actions: %s", [action.id for action in chosen[:MAX_RECOMMENDED_ACTIONS]])
    return {"actions": [action.model_dump(mode="json") for action in chosen[:MAX_RECOMMENDED_ACTIONS]]}


def summarise(state: AdvisorState) -> dict[str, Any]:
    facts = dict(state["facts"])
    facts["topRiskDrivers"] = [
        {"label": driver["label"], "detail": driver["detail"]} for driver in state["risk_drivers"][:3]
    ]
    allowed = allowed_numbers(state["facts"])
    gates = _allowed_gates(state)

    def check(result: AdvisorSummary) -> list[str]:
        summary = result.summary.strip()
        if not summary:
            return ["the summary is empty"]
        return grounding_problems(summary, allowed, gates)

    result = pat_llm.invoke_structured(
        AdvisorSummary,
        [
            (
                "system",
                "Write a short approval outlook for the analyst who is about to submit this public "
                "appearance request: how likely approval before the event is, the expected timing, which "
                "review is likely to take longest, and the main risk. Three or four plain sentences. "
                "Use only numbers that appear in the JSON, written the same way. Do not invent numbers or reviews.",
            ),
            ("human", json.dumps(facts, indent=1, default=str)),
        ],
        "advisor.summarise",
        check,
    )
    return {"summary": result.summary.strip()}


def _suggested_monitoring(state: AdvisorState) -> list[str]:
    config = load_config()
    outlook = Outlook.model_validate(state["outlook"])
    slowest = max(
        (step for step in outlook.journey if step.expected_hours_p50 is not None),
        key=lambda step: step.expected_hours_p50,
        default=None,
    )
    suggestions = []
    if slowest:
        suggestions.append(f"Notify me if {gate_display_name(slowest.gate, config)} review is delayed")
    suggestions.append("Notify me if the PAT becomes high risk")
    suggestions.append("Notify me if the PAT is still not approved 5 hours before the event")
    if outlook.probability < config["healthBands"]["onTrack"]:
        suggestions.append("Notify me if termination risk increases")
    return suggestions


def respond(state: AdvisorState) -> dict[str, Any]:
    response = AdvisorResponse(
        as_of=_as_of(state),
        outlook=Outlook.model_validate(state["outlook"]),
        similar=SimilarSummary.model_validate(state["similar"]),
        signals=ExtractedSignals.model_validate(state["signals"]),
        risk_drivers=[RiskDriver.model_validate(item) for item in state["risk_drivers"]],
        recommended_actions=[RecommendedAction.model_validate(item) for item in state["actions"]],
        summary=state["summary"],
        suggested_monitoring=_suggested_monitoring(state),
    )
    return {"response": response.model_dump(mode="json")}


builder = StateGraph(AdvisorState, context_schema=PatContext)
builder.add_node("extract_signals", extract_signals)
builder.add_node("compute_outlook", compute_outlook)
builder.add_node("assess_risk", assess_risk)
builder.add_node("recommend_actions", recommend_actions)
builder.add_node("summarise", summarise)
builder.add_node("respond", respond)
builder.add_edge(START, "extract_signals")
builder.add_edge("extract_signals", "compute_outlook")
builder.add_edge("compute_outlook", "assess_risk")
builder.add_edge("assess_risk", "recommend_actions")
builder.add_edge("recommend_actions", "summarise")
builder.add_edge("summarise", "respond")
builder.add_edge("respond", END)


def run_advisor(graph: Any, context: PatContext, request: PatRequest, as_of: datetime | None = None) -> AdvisorResponse:
    as_of = as_of or datetime.now(UTC)
    result = graph.invoke(
        {"request": request.model_dump(mode="json"), "as_of": as_of.isoformat()},
        context=context,
    )
    return AdvisorResponse.model_validate(result["response"])

