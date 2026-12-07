"""Offline tests for llm_service: availability checks, error classification, retries."""

import logging
from unittest import TestCase
from unittest.mock import patch

import httpx
import ollama

import llm_service
from llm_service import (
    LLMOutputError,
    LLMUnavailableError,
    call_with_retries,
    check_llm,
    ensure_llm_available,
    is_unavailable_error,
)

# Keep expected warnings out of test output; assertLogs still captures them.
logging.getLogger().addHandler(logging.NullHandler())


def _tags(*names):
    request = httpx.Request("GET", "http://localhost:11434/api/tags")
    return httpx.Response(200, json={"models": [{"name": name} for name in names]}, request=request)


class CheckLlmTests(TestCase):
    def setUp(self):
        llm_service.clear_check_cache()
        self.addCleanup(llm_service.clear_check_cache)

    def test_ok_when_model_installed(self):
        with patch.object(llm_service.httpx, "get", lambda *_, **__: _tags("qwen2.5:1.5b")):
            self.assertEqual(check_llm("ollama", "qwen2.5:1.5b")["status"], "ok")
        # An untagged model name matches the ":latest" tag.
        with patch.object(llm_service.httpx, "get", lambda *_, **__: _tags("phi3:latest")):
            self.assertEqual(check_llm("ollama", "phi3")["status"], "ok")

    def test_unavailable_when_model_missing(self):
        with patch.object(llm_service.httpx, "get", lambda *_, **__: _tags("mistral:latest")):
            status = check_llm("ollama", "qwen2.5:1.5b")
        self.assertEqual(status["status"], "unavailable")
        self.assertIn("ollama pull", status["detail"])

    def test_unavailable_when_unreachable_and_ensure_raises(self):
        def refuse(*_args, **_kwargs):
            raise httpx.ConnectError("Connection refused")

        with patch.object(llm_service.httpx, "get", refuse):
            self.assertEqual(check_llm("ollama", "qwen2.5:1.5b")["status"], "unavailable")
            with self.assertRaises(LLMUnavailableError):
                ensure_llm_available("ollama", "qwen2.5:1.5b")

    def test_other_providers_are_not_checked(self):
        self.assertEqual(check_llm("anthropic", "some-model")["status"], "not_checked")


class ErrorClassificationTests(TestCase):
    def test_service_errors_are_unavailable(self):
        self.assertTrue(is_unavailable_error(httpx.ConnectError("refused")))
        self.assertTrue(is_unavailable_error(httpx.ReadTimeout("slow")))
        self.assertTrue(is_unavailable_error(ollama.ResponseError("model not found", 404)))
        self.assertTrue(is_unavailable_error(ollama.ResponseError("server error", 500)))

    def test_bad_answers_are_not_unavailable(self):
        self.assertFalse(is_unavailable_error(ValueError("bad json")))
        self.assertFalse(is_unavailable_error(ollama.ResponseError("bad request", 400)))


class RetryTests(TestCase):
    def test_retries_with_feedback_then_succeeds(self):
        seen = []

        def invoke(messages):
            seen.append(messages)
            return "bad" if len(seen) == 1 else "good"

        with self.assertLogs("llm_service", "WARNING"):
            result = call_with_retries(invoke, [("human", "q")], "step", lambda r: [] if r == "good" else ["was bad"])
        self.assertEqual(result, "good")
        self.assertIn("was bad", seen[1][-1][1])

    def test_gives_up_after_max_retries(self):
        calls = []
        with self.assertLogs("llm_service", "WARNING"), self.assertRaises(LLMOutputError) as caught:
            call_with_retries(lambda m: calls.append(m) or "bad", [("human", "q")], "step", lambda _r: ["nope"])
        self.assertEqual(len(calls), 1 + llm_service.MAX_RETRIES)
        self.assertEqual(caught.exception.problems, ["nope"])

    def test_unavailable_error_is_not_retried(self):
        calls = []

        def invoke(messages):
            calls.append(messages)
            raise httpx.ConnectError("refused")

        with self.assertRaises(LLMUnavailableError):
            call_with_retries(invoke, [("human", "q")], "step")
        self.assertEqual(len(calls), 1)

    def test_every_attempt_logs_request_and_raw_answer_at_info(self):
        answers = iter(["first bad answer", "good answer"])
        with self.assertLogs("llm_service", "INFO") as captured:
            call_with_retries(
                lambda _m: next(answers), [("system", "rules"), ("human", "question")], "step",
                lambda r: [] if r == "good answer" else ["was bad"],
            )
        info = [record.getMessage() for record in captured.records if record.levelname == "INFO"]
        requests = [line for line in info if line.startswith("LLM request [step]")]
        responses = [line for line in info if line.startswith("LLM response [step]")]
        self.assertEqual(len(requests), 2)
        self.assertIn("question", requests[0])
        self.assertIn("was bad", requests[1])  # the retry feedback is in the second request
        self.assertIn("first bad answer", responses[0])  # rejected answers are logged too
        self.assertIn("good answer", responses[1])
