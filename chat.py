import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

import chat_graph
from chat_graph import (
    CHAT_LLM_MODEL,
    CHAT_LLM_PROVIDER,
    ensure_chat_llm_available,
    get_chat_state,
    resume_chat,
    start_chat,
)
from chat_models import ChatMessageRequest, ChatRequest
from chat_response import ChatResponse
from llm_service import LLMOutputError, LLMUnavailableError, check_llm
from logging_config import request_id_var, setup_logging
from pat import llm as pat_llm
from pat.api import router as pat_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Configure logging when the server starts and log what it is connected to."""
    settings = setup_logging()
    llm_status = check_llm(pat_llm.PROVIDER, pat_llm.MODEL)
    logger.info(
        "API starting: checkpointer=%s; PAT LLM=%s/%s (%s); chat LLM=%s/%s; logs: level=%s file=%s format=%s",
        chat_graph.CHECKPOINTER_KIND, pat_llm.PROVIDER, pat_llm.MODEL, llm_status["status"],
        CHAT_LLM_PROVIDER, CHAT_LLM_MODEL, settings["level"], settings["file"], settings["format"],
    )
    if llm_status["status"] == "unavailable":
        logger.warning("LLM-backed endpoints will return 503 until this is fixed: %s", llm_status["detail"])
    yield
    logger.info("API stopping")


app = FastAPI(title="LangGraph Chat Companion API", lifespan=lifespan)
app.include_router(pat_router)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One log line per request with its id, status and duration; id returned in X-Request-ID."""
    request_id = request.headers.get("x-request-id") or uuid4().hex[:12]
    request_id_var.set(request_id)
    started = time.perf_counter()
    logger.info("Request started: %s %s", request.method, request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            "Request failed: %s %s after %.0f ms", request.method, request.url.path,
            (time.perf_counter() - started) * 1000,
        )
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000
    level = logging.ERROR if response.status_code >= 500 else logging.WARNING if response.status_code >= 400 else logging.INFO
    logger.log(
        level, "Request finished: %s %s -> %d in %.0f ms",
        request.method, request.url.path, response.status_code, elapsed_ms,
    )
    response.headers["X-Request-ID"] = request_id
    return response


# There are no fallbacks. These handlers turn LLM failures into clear HTTP errors.
@app.exception_handler(LLMUnavailableError)
def llm_unavailable_handler(_request: Request, error: LLMUnavailableError) -> JSONResponse:
    logger.warning("Responding 503 llm_unavailable: %s", error.detail)
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": "30"},
        content={
            "error": "llm_unavailable",
            "detail": error.detail,
            "health": "/health",
            "requestId": request_id_var.get(),
        },
    )


@app.exception_handler(LLMOutputError)
def llm_output_handler(_request: Request, error: LLMOutputError) -> JSONResponse:
    logger.warning("Responding 502 llm_invalid_output for step %s: %s", error.step, "; ".join(error.problems))
    return JSONResponse(
        status_code=502,
        content={
            "error": "llm_invalid_output",
            "detail": f"The LLM's answer for step {error.step} failed its checks after retries.",
            "step": error.step,
            "problems": error.problems,
            "requestId": request_id_var.get(),
        },
    )


@app.exception_handler(Exception)
def unexpected_error_handler(_request: Request, _error: Exception) -> JSONResponse:
    # The traceback was already logged by log_requests; point the caller at it.
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "detail": "Unexpected server error. Search the logs for the request id.",
            "requestId": request_id_var.get(),
        },
    )


def _mongodb_status() -> dict[str, Any]:
    if not os.getenv("MONGODB_URI"):
        return {"status": "not_configured", "detail": "No connection string given; using in-memory storage."}
    client = getattr(chat_graph, "mongo_client", None)
    if client is None:
        return {"status": "not_configured", "detail": "MongoDB client not created."}
    try:
        client.admin.command("ping")
    except Exception as error:  # noqa: BLE001 - any failure means unreachable
        return {"status": "unavailable", "detail": f"MongoDB ping failed: {type(error).__name__}"}
    return {"status": "ok", "detail": "MongoDB responded to ping."}


# Sample execution:
#   GET /health
# Returns 200 when every dependency is usable, otherwise 503 with the failing component:
#   {"status": "unavailable",
#    "components": {"llm": [{"usedBy": ["chat", "pat"], "provider": "ollama", "model": "llama3.2:latest",
#                            "status": "unavailable", "detail": "Ollama is not reachable at ..."}],
#                   "mongodb": {"status": "ok", "detail": "MongoDB responded to ping."}}}
@app.get("/health")
def health() -> JSONResponse:
    llms: dict[tuple[str, str], dict[str, Any]] = {}
    for user, provider, model in (
        ("chat", CHAT_LLM_PROVIDER, CHAT_LLM_MODEL),
        ("pat", pat_llm.PROVIDER, pat_llm.MODEL),
    ):
        key = (provider, model)
        if key not in llms:
            llms[key] = {"usedBy": [], **check_llm(provider, model)}
        llms[key]["usedBy"].append(user)
    components = {"llm": list(llms.values()), "mongodb": _mongodb_status()}
    healthy = all(item["status"] != "unavailable" for item in components["llm"]) and (
        components["mongodb"]["status"] != "unavailable"
    )
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "ok" if healthy else "unavailable", "components": components},
    )


def _response_status(interrupt_kind: str) -> str:
    # Keep internal graph node names separate from the public API status values.
    if interrupt_kind == "confirm_action":
        return "confirm"
    return interrupt_kind


# Sample execution:
#   GET /
# Sample response:
#   {"message": "Hello, World!"}
@app.get("/")
def hello_world() -> dict[str, str]:
    return {"message": "Hello, World!"}


def _to_response(session_id: UUID, result: dict) -> ChatResponse:
    values = result
    interrupts = values.get("__interrupt__", ())
    if interrupts:
        interrupt_data = interrupts[0].value
        kind = interrupt_data["kind"]
        return ChatResponse(
            sessionId=session_id,
            status=_response_status(kind),
            serverResponse=interrupt_data["message"],
            pendingAction=interrupt_data.get("action"),
            pendingParameters=interrupt_data.get("parameters"),
            missingParameters=interrupt_data.get("missingParameters"),
            availableTools=values.get("available_tools"),
        )

    command = values.get("execute_command")
    return ChatResponse(
        sessionId=session_id,
        status=values.get("status", "unsupported"),
        serverResponse=values.get("message", ""),
        executeCommand=command,
        availableTools=values.get("available_tools"),
    )


# Sample execution:
#   POST /chat
#   Content-Type: application/json
#   {"query": "Delete my draft id XSSD1231.",
#    "screenName": "Home",
#    "userContext": {"userId": "u-123"},
#    "screenContext": {"page": "drafts"}}
# Sample response (before execution, awaiting confirmation):
#   {"sessionId": "<server-generated-uuid>",
#    "serverResponse": "Do you want to delete draft XSSD1231? Reply yes or no.",
#    "status": "confirm",
#    "pendingAction": "delete_draft",
#    "pendingParameters": {"draftId": "XSSD1231"},
#    "executeCommand": null}
# For an unmatched query on a configured screen, the response also includes
# availableTools with the actions configured for that screen.
# Example request: {"query": "resubmit drafts", "screenName": "Home"}
# Example response includes:
#   "availableTools": [{"toolName": "delete_draft",
#                        "displayName": "Delete Draft",
#                        "description": "Delete a draft from the application.",
#                        "requiredParameters": [{"name": "draftId",
#                                                "type": "string",
#                                                "pattern": "^[A-Za-z0-9]+$",
#                                                "description": "The alphanumeric identifier of the draft to delete."}],
#                        "uiFunction": "delete_draft"}]
@app.post("/chat", response_model=ChatResponse)
def start_chat_endpoint(request: ChatRequest) -> ChatResponse:
    ensure_chat_llm_available()
    session_id = uuid4()
    result = start_chat(
        str(session_id),
        request.query,
        request.screenName,
        request.userContext,
        request.screenContext,
    )
    response = _to_response(session_id, result)
    logger.info(
        "Chat session %s started on screen %r: status=%s action=%s",
        session_id, request.screenName, response.status, response.pendingAction,
    )
    return response


# Sample execution to provide a missing draft ID:
#   POST /chat/<session-id>/message
#   Content-Type: application/json
#   {"message": "XSSD1231"}
# Sample execution to approve the deletion:
#   POST /chat/<session-id>/message
#   Content-Type: application/json
#   {"message": "Yes, delete it"}
# Sample response after approval:
#   {"sessionId": "<same-session-uuid>",
#    "serverResponse": "Confirmed. Run the requested action in the web application.",
#    "status": "ready_to_execute",
#    "pendingAction": null,
#    "pendingParameters": null,
#    "executeCommand": {"tool": "delete_draft",
#                        "functionName": "delete_draft",
#                        "parameters": {"draftId": "XSSD1231"}}}
# A "No" response returns status "cancelled" and no executeCommand.
@app.post("/chat/{session_id}/message", response_model=ChatResponse)
def continue_chat_endpoint(
    session_id: UUID, request: ChatMessageRequest
) -> ChatResponse:
    current = get_chat_state(str(session_id))
    if not current.values or not current.next:
        raise HTTPException(status_code=404, detail="Active chat session not found")

    ensure_chat_llm_available()
    result = resume_chat(str(session_id), request.message)
    response = _to_response(session_id, result)
    logger.info("Chat session %s reply handled: status=%s", session_id, response.status)
    return response


# Sample execution:
#   GET /chat/<session-id>
# Sample response while waiting for the draft ID:
#   {"sessionId": "<same-session-uuid>",
#    "serverResponse": "Please provide the missing information: draftId: The alphanumeric identifier of the draft to delete.",
#    "status": "provide_draft_id",
#    "missingParameters": ["draftId"],
#    "pendingAction": null,
#    "pendingParameters": null,
#    "executeCommand": null}
# The response reflects the session's current prompt or completed result.
@app.get("/chat/{session_id}", response_model=ChatResponse)
def get_chat_endpoint(session_id: UUID) -> ChatResponse:
    current = get_chat_state(str(session_id))
    if not current.values:
        raise HTTPException(status_code=404, detail="Chat session not found")

    interrupts = current.tasks[0].interrupts if current.tasks else ()
    if interrupts:
        interrupt_data = interrupts[0].value
        return ChatResponse(
            sessionId=session_id,
            status=_response_status(interrupt_data["kind"]),
            serverResponse=interrupt_data["message"],
            pendingAction=interrupt_data.get("action"),
            pendingParameters=interrupt_data.get("parameters"),
            missingParameters=interrupt_data.get("missingParameters"),
        )

    return ChatResponse(
        sessionId=session_id,
        status=current.values.get("status", "unsupported"),
        serverResponse=current.values.get("message", ""),
        executeCommand=current.values.get("execute_command"),
        availableTools=current.values.get("available_tools"),
    )
