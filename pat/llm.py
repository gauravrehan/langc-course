"""The LLM used by the PAT graphs.

Every LLM call goes through this module, so tests can patch `pat.llm.llm`
with a fake. The model is the one configured for the whole app
(--llm-provider / --llm-model, see llm_service), shared with the chat feature.

There are no fallbacks: an unreachable LLM raises LLMUnavailableError, and an
answer that keeps failing its checks raises LLMOutputError (see llm_service).
"""

import json
import logging
from typing import Any, Callable, TypeVar

from pydantic import BaseModel

from llm_service import (
    call_with_retries,
    check_llm,
    create_chat_model,
    ensure_configured_llm_available,
    llm_model,
    llm_provider,
)

logger = logging.getLogger(__name__)

llm = create_chat_model()

Schema = TypeVar("Schema", bound=BaseModel)


def ensure_available() -> None:
    """Fail fast (LLMUnavailableError) before starting work that needs the LLM."""
    ensure_configured_llm_available()


def status() -> dict[str, Any]:
    return check_llm(llm_provider(), llm_model())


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
