"""The LLM used by the PAT graphs.

Every LLM call goes through this module, so tests can patch `pat.llm.llm`
with a fake. The model is configurable through PAT_LLM_PROVIDER and
PAT_LLM_MODEL, so moving to another provider is a configuration change.

There are no fallbacks: an unreachable LLM raises LLMUnavailableError, and an
answer that keeps failing its checks raises LLMOutputError (see llm_service).
"""

import json
import logging
import os
from typing import Any, Callable, TypeVar

from langchain.chat_models import init_chat_model
from pydantic import BaseModel

from llm_service import call_with_retries, chat_model_kwargs, check_llm, ensure_llm_available

logger = logging.getLogger(__name__)

PROVIDER = os.getenv("PAT_LLM_PROVIDER", "ollama")
MODEL = os.getenv("PAT_LLM_MODEL", "llama3.2:latest")

llm = init_chat_model(MODEL, model_provider=PROVIDER, temperature=0, **chat_model_kwargs(PROVIDER))

Schema = TypeVar("Schema", bound=BaseModel)


def ensure_available() -> None:
    """Fail fast (LLMUnavailableError) before starting work that needs the LLM."""
    ensure_llm_available(PROVIDER, MODEL)


def status() -> dict[str, Any]:
    return check_llm(PROVIDER, MODEL)


def invoke_structured(
    schema: type[Schema],
    messages: list[tuple[str, str]],
    phase: str,
    validate: Callable[[Schema], list[str]] | None = None,
) -> Schema:
    """Structured LLM call with checks and retries. Never returns a fallback value.

    `validate` returns the problems with an answer (empty list when acceptable).
    Raises LLMUnavailableError or LLMOutputError.
    """
    logger.debug("LLM request [%s]: %s", phase, json.dumps(messages, default=str)[:4000])

    def invoke(current: list[Any]) -> Any:
        return llm.with_structured_output(schema, method="json_schema").invoke(current)

    def check(result: Any) -> list[str]:
        if isinstance(result, dict):
            try:
                result = schema.model_validate(result)
            except Exception as error:  # noqa: BLE001
                return [f"the answer did not match the required format: {error}"]
        if not isinstance(result, schema):
            return ["no answer in the required format"]
        return validate(result) if validate else []

    result = call_with_retries(invoke, messages, phase, check)
    if isinstance(result, dict):
        result = schema.model_validate(result)
    logger.debug("LLM response [%s]: %s", phase, result.model_dump_json())
    return result


def bind_tools(tools: list[Any]) -> Any:
    return llm.bind_tools(tools)
