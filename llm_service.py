"""Shared LLM availability checks, error types and the retry helper.

There are no fallbacks. If the LLM can't be reached the request fails fast
with LLMUnavailableError (HTTP 503). If the LLM answers but the answer fails
a check, it is asked again with feedback; after MAX_RETRIES the request
fails with LLMOutputError (HTTP 502).
"""

import json
import logging
import os
import time
from typing import Any, Callable

import httpx
from langchain.chat_models import init_chat_model

logger = logging.getLogger(__name__)

# The one LLM used by both the chat feature and the PAT graphs. Override with
# --llm-provider / --llm-model on run.py (environment: LLM_PROVIDER / LLM_MODEL).
DEFAULT_PROVIDER = "ollama"
DEFAULT_MODEL = "qwen2.5:1.5b"

MAX_RETRIES = 2
# Seconds to wait for one LLM response before treating the LLM as unavailable.
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "120"))
# Seconds an availability check result is reused, so each request doesn't re-check.
CHECK_CACHE_S = 5.0
OLLAMA_CHECK_TIMEOUT_S = 2.0


class LLMUnavailableError(RuntimeError):
    """The LLM service can't be used: unreachable, model missing, or timed out."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class LLMOutputError(RuntimeError):
    """The LLM answered, but every attempt failed validation."""

    def __init__(self, step: str, problems: list[str]) -> None:
        super().__init__(f"{step}: {'; '.join(problems)}")
        self.step = step
        self.problems = problems


def ollama_base_url() -> str:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    if host.count(":") == 1:  # scheme only, no port
        host += ":11434"
    return host.rstrip("/")


def llm_provider() -> str:
    return os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER


def llm_model() -> str:
    return os.getenv("LLM_MODEL") or DEFAULT_MODEL


def create_chat_model() -> Any:
    """The configured LLM, with a timeout so a hung call fails instead of blocking."""
    provider = llm_provider()
    return init_chat_model(llm_model(), model_provider=provider, temperature=0, **chat_model_kwargs(provider))


def ensure_configured_llm_available() -> None:
    """Fail fast (LLMUnavailableError) before starting work that needs the LLM."""
    ensure_llm_available(llm_provider(), llm_model())


def chat_model_kwargs(provider: str) -> dict[str, Any]:
    """Extra init_chat_model arguments so a hung LLM call times out instead of blocking."""
    if provider == "ollama":
        return {"client_kwargs": {"timeout": LLM_TIMEOUT_S}}
    return {"timeout": LLM_TIMEOUT_S}


def _model_installed(model: str, names: list[str]) -> bool:
    wanted = {model, model if ":" in model else f"{model}:latest"}
    return any(name in wanted for name in names)


def check_llm(provider: str, model: str) -> dict[str, Any]:
    """Status of one LLM: {"status": "ok" | "unavailable" | "not_checked", ...}."""
    result: dict[str, Any] = {"provider": provider, "model": model}
    if provider != "ollama":
        return {**result, "status": "not_checked", "detail": "Only Ollama is checked; other providers are assumed reachable."}
    url = ollama_base_url()
    try:
        response = httpx.get(f"{url}/api/tags", timeout=OLLAMA_CHECK_TIMEOUT_S)
        response.raise_for_status()
        names = [item.get("name", "") for item in response.json().get("models", [])]
    except Exception as error:  # noqa: BLE001 - any failure means unreachable
        return {**result, "status": "unavailable", "detail": f"Ollama is not reachable at {url}: {error}. Start it with `ollama serve`."}
    if not _model_installed(model, names):
        return {**result, "status": "unavailable", "detail": f"Model {model} is not installed in Ollama. Run `ollama pull {model}`."}
    return {**result, "status": "ok", "detail": f"Ollama at {url} has {model}."}


_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def ensure_llm_available(provider: str, model: str) -> None:
    """Raise LLMUnavailableError unless the LLM is reachable. Results are cached briefly."""
    key = (provider, model)
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < CHECK_CACHE_S:
        status = cached[1]
    else:
        status = check_llm(provider, model)
        _cache[key] = (time.monotonic(), status)
        if status["status"] == "unavailable":
            logger.error("LLM %s/%s unavailable: %s", provider, model, status["detail"])
        else:
            logger.info("LLM %s/%s available", provider, model)
    if status["status"] == "unavailable":
        raise LLMUnavailableError(status["detail"])


def clear_check_cache() -> None:
    _cache.clear()


def is_unavailable_error(error: BaseException) -> bool:
    """Errors that mean the LLM service is down, as opposed to a bad answer."""
    if isinstance(error, (httpx.ConnectError, httpx.TimeoutException, ConnectionError, TimeoutError)):
        return True
    status = getattr(error, "status_code", None)  # ollama.ResponseError and HTTP client errors
    return isinstance(status, int) and (status == 404 or status >= 500)


def message_to_dict(message: Any) -> dict[str, Any]:
    """A (role, content) tuple or LangChain message as plain data for the log."""
    if isinstance(message, tuple) and len(message) == 2:
        return {"role": message[0], "content": message[1]}
    entry: dict[str, Any] = {"role": getattr(message, "type", type(message).__name__), "content": getattr(message, "content", message)}
    if getattr(message, "tool_calls", None):
        entry["tool_calls"] = [{"name": call.get("name"), "args": call.get("args")} for call in message.tool_calls]
    if getattr(message, "tool_call_id", None):
        entry["tool_call_id"] = message.tool_call_id
    return entry


def answer_to_data(answer: Any) -> Any:
    """The LLM's raw answer as plain data for the log."""
    if hasattr(answer, "model_dump"):
        return answer.model_dump()
    if hasattr(answer, "content") or isinstance(answer, tuple):
        return message_to_dict(answer)
    return answer


def to_log_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def call_with_retries(
    invoke: Callable[[list[Any]], Any],
    messages: list[Any],
    step: str,
    validate: Callable[[Any], list[str]] | None = None,
    max_retries: int = MAX_RETRIES,
) -> Any:
    """Call the LLM, check the answer, and retry with feedback. Never falls back.

    `validate` returns a list of problems (empty when the answer is acceptable).
    """
    problems: list[str] = []
    started = time.perf_counter()
    for attempt in range(max_retries + 1):
        attempt_started = time.perf_counter()
        logger.info(
            "LLM request [%s] attempt %d of %d: %s",
            step, attempt + 1, max_retries + 1, to_log_json([message_to_dict(m) for m in messages]),
        )
        try:
            result = invoke(messages)
        except LLMUnavailableError:
            raise
        except Exception as error:  # noqa: BLE001 - classified below
            if is_unavailable_error(error):
                logger.error(
                    "LLM call [%s] failed after %.1fs: service unavailable (%s: %s)",
                    step, time.perf_counter() - attempt_started, type(error).__name__, error,
                )
                raise LLMUnavailableError(f"LLM unavailable during {step}: {error}") from error
            problems = [f"the answer could not be read ({type(error).__name__}: {error})"]
            logger.info(
                "LLM response [%s] attempt %d: unreadable (%s)", step, attempt + 1,
                to_log_json(f"{type(error).__name__}: {error}"),
            )
        else:
            logger.info("LLM response [%s] attempt %d: %s", step, attempt + 1, to_log_json(answer_to_data(result)))
            problems = validate(result) if validate else []
            if not problems:
                logger.info(
                    "LLM call [%s] ok in %.1fs (attempt %d of %d)",
                    step, time.perf_counter() - started, attempt + 1, max_retries + 1,
                )
                return result
        logger.warning(
            "LLM answer rejected [%s] attempt %d of %d after %.1fs: %s",
            step, attempt + 1, max_retries + 1, time.perf_counter() - attempt_started, "; ".join(problems),
        )
        messages = list(messages) + [(
            "human",
            "Your previous answer was rejected because: " + "; ".join(problems)
            + ". Answer again and fix this. Follow every instruction above.",
        )]
    logger.error(
        "LLM call [%s] failed after %d attempts in %.1fs; last problems: %s",
        step, max_retries + 1, time.perf_counter() - started, "; ".join(problems),
    )
    raise LLMOutputError(step, problems)
