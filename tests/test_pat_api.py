"""Offline tests for the /pat endpoints with in-memory storage and a fake LLM."""

import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import pat_fakes  # noqa: E402  (clears MONGODB_URI before the app is imported)
from fastapi.testclient import TestClient  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

import chat  # noqa: E402
from pat import api as pat_api  # noqa: E402
from pat import llm as pat_llm  # noqa: E402
from pat.advisor_graph import builder as advisor_builder  # noqa: E402
from pat.monitor_graph import builder as monitor_builder  # noqa: E402
from llm_service import LLMUnavailableError  # noqa: E402

OK_LLM = {"provider": "ollama", "model": "llama3.2:latest", "status": "ok", "detail": "ok"}
DOWN_LLM = {**OK_LLM, "status": "unavailable", "detail": "Ollama is not reachable"}


class PatApiTests(TestCase):
    def setUp(self):
        self.context, self.pats = pat_fakes.make_context()
        pat_api.set_services(pat_api.PatServices(
            context=self.context,
            advisor=advisor_builder.compile(),
            monitor=monitor_builder.compile(checkpointer=InMemorySaver()),
        ))
        self.addCleanup(pat_api.set_services, None)
        self.fake = pat_fakes.FakeLLM(tool_script=pat_fakes.default_tool_script())
        for patcher in (
            patch.object(pat_llm, "llm", self.fake),
            # The real check calls Ollama; tests decide availability themselves.
            patch.object(pat_llm, "ensure_available", lambda: None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(chat.app)

    def _body(self, hours_to_event=30):
        return {
            "title": "Rates outlook - TV interview",
            "description": "Speaking at a television interview about the interest rate outlook. Will reference Contoso Bank.",
            "eventType": "media",
            "region": "AMER",
            "city": "New York",
            "eventTime": (datetime.now(UTC) + timedelta(hours=hours_to_event)).isoformat(),
        }

    def test_advise_returns_camel_case_outlook(self):
        response = self.client.post("/pat/advise", json=self._body())
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertIn("probabilityPct", data["outlook"])
        self.assertEqual(data["signals"]["securities"], ["Contoso Bank"])
        self.assertTrue(data["summary"])

    def test_advise_rejects_past_event(self):
        response = self.client.post("/pat/advise", json=self._body(hours_to_event=-1))
        self.assertEqual(response.status_code, 422)

    def test_submit_approve_gates_and_tick(self):
        created = self.client.post("/pat", json=self._body(hours_to_event=200)).json()
        pat_id = created["id"]
        self.assertEqual([gate["status"] for gate in created["gates"]], ["pending", "waiting", "waiting", "waiting"])

        approved = self.client.post(f"/pat/{pat_id}/events", json={"type": "gate_approved"}).json()
        self.assertEqual(approved["gates"][1]["status"], "pending")
        wrong_gate = self.client.post(f"/pat/{pat_id}/events", json={"type": "gate_approved", "gate": "CC"})
        self.assertEqual(wrong_gate.status_code, 409)

        tick = self.client.post(f"/pat/{pat_id}/tick", json={})
        self.assertEqual(tick.status_code, 200, tick.text)
        self.assertEqual(tick.json()["status"], "completed")

        health = self.client.get(f"/pat/{pat_id}/health").json()
        self.assertEqual(health["blockingGate"], "SA")
        self.assertEqual(len(health["history"]), 1)

        listed = self.client.get("/pat").json()
        self.assertIn(pat_id, [row["id"] for row in listed])

    def test_escalation_flow_over_http(self):
        self.fake.handlers["HealthJudgement"] = lambda *_: {"health": "critical", "explanation": "CG review is pending."}
        self.fake.handlers["InterventionChoice"] = lambda *_: {"action": "escalate_to_backup", "urgency": "high", "reason": "Critical."}
        pat_id = self.pats["critical"].id
        as_of = pat_fakes.NOW.isoformat()

        tick = self.client.post(f"/pat/{pat_id}/tick", json={"asOf": as_of}).json()
        self.assertEqual(tick["status"], "awaiting_confirmation")
        self.assertEqual(self.client.post(f"/pat/{pat_id}/tick", json={"asOf": as_of}).status_code, 409)

        resumed = self.client.post(f"/pat/{pat_id}/resume", json={"message": "yes"}).json()
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["intervention"]["outcome"], "sent")

        notifications = self.client.get(f"/pat/{pat_id}/notifications").json()
        self.assertEqual(len(notifications), 1)
        self.assertEqual(notifications[0]["recipient"], "research-pat-cg-leads")
        self.assertEqual(self.client.post(f"/pat/{pat_id}/resume", json={"message": "yes"}).status_code, 409)

    def test_unknown_pat_returns_404(self):
        self.assertEqual(self.client.post("/pat/PAT-NOPE/tick", json={}).status_code, 404)
        self.assertEqual(self.client.get("/pat/PAT-NOPE/health").status_code, 404)

    def _llm_down(self):
        def fail():
            raise LLMUnavailableError("Ollama is not reachable at http://localhost:11434")

        patcher = patch.object(pat_llm, "ensure_available", fail)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_llm_down_fails_fast_with_503(self):
        self._llm_down()
        pat_id = self.pats["critical"].id
        for method, path, body in (
            ("post", "/pat/advise", self._body()),
            ("post", f"/pat/{pat_id}/tick", {}),
            ("post", "/pat/monitor/run", {}),
        ):
            response = getattr(self.client, method)(path, json=body)
            self.assertEqual(response.status_code, 503, path)
            self.assertEqual(response.json()["error"], "llm_unavailable")
            self.assertIn("Retry-After", response.headers)
        self.assertEqual(self.fake.calls, [])  # failed before any LLM work
        self.assertEqual(self.context.repo.list_interventions(pat_id), [])

    def test_non_llm_endpoints_work_while_llm_is_down(self):
        self._llm_down()
        self.assertEqual(self.client.get("/pat").status_code, 200)
        self.assertEqual(self.client.get(f"/pat/{self.pats['critical'].id}/health").status_code, 200)

    def test_chat_fails_fast_with_503_when_llm_is_down(self):
        def fail():
            raise LLMUnavailableError("Ollama is not reachable")

        with patch.object(chat, "ensure_chat_llm_available", fail):
            response = self.client.post("/chat", json={"query": "Delete my draft", "screenName": "Home"})
        self.assertEqual(response.status_code, 503)

    def test_invalid_llm_output_returns_502_with_step(self):
        self.fake.handlers["AdvisorSummary"] = lambda *_: {"summary": "Approval in 999 hours."}
        with self.assertLogs("llm_service", "WARNING"):
            response = self.client.post("/pat/advise", json=self._body())
        self.assertEqual(response.status_code, 502)
        data = response.json()
        self.assertEqual(data["error"], "llm_invalid_output")
        self.assertEqual(data["step"], "advisor.summarise")
        self.assertTrue(data["problems"])

    def test_monitor_run_reports_failed_pats_and_continues(self):
        self.fake.handlers["HealthJudgement"] = lambda *_: {"health": "critical", "explanation": "Only 4242 hours left."}
        with self.assertLogs("llm_service", "WARNING"):
            response = self.client.post("/pat/monitor/run", json={"asOf": pat_fakes.NOW.isoformat()})
        self.assertEqual(response.status_code, 200)
        statuses = {row["status"] for row in response.json()}
        self.assertEqual(statuses, {"failed"})

    def test_health_reports_ok_and_unavailable(self):
        with patch.object(chat, "check_llm", lambda *_: OK_LLM):
            ok = self.client.get("/health")
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["status"], "ok")
        self.assertEqual(ok.json()["components"]["llm"][0]["usedBy"], ["chat", "pat"])
        self.assertEqual(ok.json()["components"]["mongodb"]["status"], "not_configured")

        with patch.object(chat, "check_llm", lambda *_: DOWN_LLM):
            down = self.client.get("/health")
        self.assertEqual(down.status_code, 503)
        self.assertEqual(down.json()["status"], "unavailable")
        self.assertEqual(down.json()["components"]["llm"][0]["status"], "unavailable")

    def test_request_id_is_returned_and_logged(self):
        from logging_config import RequestIdFilter

        with self.assertLogs("chat", "INFO") as captured:
            for handler in logging.getLogger("chat").handlers:
                handler.addFilter(RequestIdFilter())
            response = self.client.get("/pat", headers={"X-Request-ID": "test-req-1"})
        self.assertEqual(response.headers["X-Request-ID"], "test-req-1")
        finished = [record for record in captured.records if "Request finished" in record.getMessage()]
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0].request_id, "test-req-1")
        self.assertIn("GET /pat -> 200", finished[0].getMessage())

    def test_error_bodies_include_the_request_id(self):
        self.fake.handlers["AdvisorSummary"] = lambda *_: {"summary": "Approval in 999 hours."}
        with self.assertLogs("llm_service", "WARNING"):
            response = self.client.post("/pat/advise", json=self._body(), headers={"X-Request-ID": "trace-me"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["requestId"], "trace-me")
