"""Offline tests for the Submission Advisor graph with a fake LLM."""

import sys
from datetime import timedelta
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).parent))
import pat_fakes  # noqa: E402
from llm_service import LLMOutputError, LLMUnavailableError  # noqa: E402
from pat import llm as pat_llm  # noqa: E402
from pat.advisor_graph import builder, run_advisor  # noqa: E402
from pat.models import PatRequest  # noqa: E402


def _request(hours_to_event: float = 10) -> PatRequest:
    return PatRequest(
        title="Bank capital rules - TV interview",
        description="Speaking at a television interview about bank capital rules. Will reference Contoso Bank.",
        event_type="media",
        region="AMER",
        city="New York",
        event_time=pat_fakes.NOW + timedelta(hours=hours_to_event),
    )


class AdvisorGraphTests(TestCase):
    def setUp(self):
        self.context, _ = pat_fakes.make_context()
        self.graph = builder.compile()

    def _run(self, fake, request=None):
        with patch.object(pat_llm, "llm", fake):
            return run_advisor(self.graph, self.context, request or _request(), pat_fakes.NOW)

    def test_happy_path_uses_llm_output_after_checks(self):
        fake = pat_fakes.FakeLLM()
        response = self._run(fake)

        self.assertEqual(response.signals.securities, ["Contoso Bank"])
        self.assertIn(f"{response.outlook.probability_pct}%", response.summary)
        self.assertEqual([action.id for action in response.recommended_actions], ["submit_now", "enable_monitoring"])
        ids = [driver.id for driver in response.risk_drivers]
        self.assertIn("short_lead_time", ids)
        self.assertIn("media_event", ids)
        self.assertTrue(response.suggested_monitoring)
        self.assertEqual(
            fake.calls,
            ["SignalExtraction", "RiskRanking", "ActionChoices", "AdvisorSummary"],
        )

    def test_llm_ranking_order_is_kept(self):
        seen = []

        def ranking(_schema, messages):
            ids = [driver["id"] for driver in pat_fakes.human_json(messages)["riskDrivers"]]
            seen.extend(ids)
            return {"drivers": [{"id": driver_id, "why": "This matters for timing."} for driver_id in reversed(ids)]}

        response = self._run(pat_fakes.FakeLLM({"RiskRanking": ranking}))
        self.assertGreater(len(seen), 1)
        self.assertEqual([driver.id for driver in response.risk_drivers], list(reversed(seen)))
        self.assertTrue(all(driver.why == "This matters for timing." for driver in response.risk_drivers))

    def test_drivers_the_llm_skips_are_still_returned(self):
        response = self._run(pat_fakes.FakeLLM({
            "RiskRanking": lambda *_: {"drivers": [{"id": "media_event", "why": "Extra review."}]},
        }))
        ids = [driver.id for driver in response.risk_drivers]
        self.assertEqual(ids[0], "media_event")
        self.assertIn("short_lead_time", ids)

    def test_invented_entity_is_retried_with_feedback(self):
        attempts = []

        def signals(_schema, messages):
            attempts.append(pat_fakes.feedback(messages))
            if len(attempts) == 1:
                return {"securities": ["Contoso Bank", "Initech"], "sovereign_entities": [], "sensitive_topics": []}
            return {"securities": ["Contoso Bank"], "sovereign_entities": [], "sensitive_topics": []}

        with self.assertLogs("llm_service", "WARNING"):
            response = self._run(pat_fakes.FakeLLM({"SignalExtraction": signals}))
        self.assertEqual(len(attempts), 2)
        self.assertIsNone(attempts[0])
        self.assertIn("Initech", attempts[1])
        self.assertEqual(response.signals.securities, ["Contoso Bank"])

    def test_invented_number_is_retried_then_accepted(self):
        attempts = []

        def summary(_schema, messages):
            attempts.append(pat_fakes.feedback(messages))
            if len(attempts) == 1:
                return {"summary": "This PAT has a 12345% chance of approval."}
            facts = pat_fakes.human_json(messages)
            return {"summary": f"About {facts['outlook']['probabilityOnTimePct']}% likely to be approved in time."}

        with self.assertLogs("llm_service", "WARNING"):
            response = self._run(pat_fakes.FakeLLM({"AdvisorSummary": summary}))
        self.assertEqual(len(attempts), 2)
        self.assertIn("12345", attempts[1])
        self.assertIn(f"{response.outlook.probability_pct}%", response.summary)

    def test_answer_that_keeps_failing_raises_output_error(self):
        fake = pat_fakes.FakeLLM({
            "AdvisorSummary": lambda *_: {"summary": "Approval in 999 hours via SA, RM and the XX gate."},
        })
        with self.assertLogs("llm_service", "WARNING"), self.assertRaises(LLMOutputError) as caught:
            self._run(fake)
        self.assertEqual(caught.exception.step, "advisor.summarise")
        self.assertIn("999", "; ".join(caught.exception.problems))
        self.assertEqual(fake.calls.count("AdvisorSummary"), 3)  # first try + 2 retries

    def test_ungrounded_reason_is_retried(self):
        answers = iter([
            {"actions": [{"id": "submit_now", "reason": "Gives 4242 extra hours."}]},
            {"actions": [{"id": "submit_now", "reason": "More lead time helps the reviews finish."}]},
        ])
        with self.assertLogs("llm_service", "WARNING"):
            response = self._run(pat_fakes.FakeLLM({"ActionChoices": lambda *_: next(answers)}))
        self.assertEqual(response.recommended_actions[0].reason, "More lead time helps the reviews finish.")

    def test_unreadable_answer_retries_then_fails(self):
        fake = pat_fakes.FakeLLM({"SignalExtraction": lambda *_: RuntimeError("malformed JSON")})
        with self.assertLogs("llm_service", "WARNING"), self.assertRaises(LLMOutputError) as caught:
            self._run(fake)
        self.assertEqual(caught.exception.step, "advisor.extract_signals")
        self.assertEqual(fake.calls.count("SignalExtraction"), 3)

    def test_unreachable_llm_fails_immediately_without_fallback(self):
        fake = pat_fakes.FakeLLM({"SignalExtraction": lambda *_: httpx.ConnectError("Connection refused")})
        with self.assertRaises(LLMUnavailableError):
            self._run(fake)
        self.assertEqual(fake.calls, ["SignalExtraction"])  # no retries, no other steps
