"""Tests for the deterministic parts of triage: evidence and verification.

No network and no model calls: runs are faked with SimpleNamespace.
Run with:  .venv/bin/python -m pytest -q
"""

from types import SimpleNamespace

from triage import build_evidence, check_decision, verify

TRACE = "00000000-0000-4000-8000-000000000001"
SERVICE_DOWN = "ServiceUnavailable('503 Service Unavailable: order service timed out')"


def root(status="success", latency=3.0, answer="ai: Please try again later."):
    return SimpleNamespace(id=TRACE, name="bookstore-agent", run_type="chain", status=status,
                           latency_seconds=latency, parent_run_ids=[], error_preview=None,
                           inputs_preview="user: Where is my order?", outputs_preview=answer)


def tool(n, order="A100", error=None, latency=0.01):
    return SimpleNamespace(id=f"tool-{n}", name="lookup_order", run_type="tool",
                           status="error" if error else "success", latency_seconds=latency,
                           parent_run_ids=[TRACE], error_preview=error, inputs_preview=order,
                           outputs_preview="" if error else "shipped")


def kinds(evidence):
    return [e["kind"] for e in evidence]


def by_kind(evidence, kind, call=None):
    return next(e["id"] for e in evidence if e["kind"] == kind and (call is None or e["call"] == call))


def state(evidence, outcome="DIAGNOSE", cause="no_retry_on_transient_error", cited=(), reply="Diagnosis."):
    decision = {"outcome": outcome, "cause": cause, "evidence": list(cited), "question": None, "reply": reply}
    return {"ticket": "Customers are told to try again later.", "evidence": evidence, "decision": decision}


def test_one_temporary_failure_is_failed_once():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN)])
    assert "tool_error_transient" in kinds(evidence)
    assert "failed_once" in kinds(evidence)


def test_failures_then_success_is_recovered_after_retry():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN), tool(2, error=SERVICE_DOWN), tool(3)])
    assert "recovered_after_retry" in kinds(evidence)
    assert "failed_once" not in kinds(evidence)


def test_failing_every_attempt_is_failed_every_attempt():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN), tool(2, error=SERVICE_DOWN)])
    assert "failed_every_attempt" in kinds(evidence)


def test_a_coding_crash_is_not_a_temporary_error():
    crash = "TypeError(\"string indices must be integers, not 'str'\")"
    evidence = build_evidence([root(status="error"), tool(1, error=crash)])
    assert "tool_error" in kinds(evidence)
    assert "tool_error_transient" not in kinds(evidence)


def test_complete_diagnosis_is_accepted():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN)])
    cited = [by_kind(evidence, "tool_error_transient"), by_kind(evidence, "failed_once")]
    assert check_decision(state(evidence, cited=cited)["decision"], evidence) == []


def test_diagnosis_missing_an_evidence_kind_is_rejected():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN)])
    cited = [by_kind(evidence, "tool_error_transient")]  # no failed_once
    assert check_decision(state(evidence, cited=cited)["decision"], evidence)


def test_evidence_from_different_tool_calls_cannot_combine():
    # A100 failed once with a crash; A101 hit a 503 and recovered.
    crash = "TypeError('bad index')"
    runs = [root(), tool(1, "A100", crash), tool(2, "A101", SERVICE_DOWN), tool(3, "A101")]
    evidence = build_evidence(runs)
    cited = [by_kind(evidence, "tool_error_transient", "lookup_order(A101)"),
             by_kind(evidence, "failed_once", "lookup_order(A100)")]
    problems = check_decision(state(evidence, cited=cited)["decision"], evidence)
    assert any("from one tool call" in p for p in problems)


def test_rejected_diagnosis_never_reaches_the_report():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN), tool(2, error=SERVICE_DOWN), tool(3)])
    cited = [by_kind(evidence, "tool_error_transient")]
    result = verify(state(evidence, cited=cited, reply="Your agent never retries."))
    assert result["outcome"] == "ESCALATE"
    assert result["cause"] is None
    assert "never retries" not in result["report"]
    assert "failed these checks" in result["report"]


def test_citing_evidence_that_does_not_exist_is_rejected():
    evidence = build_evidence([root(), tool(1)])
    result = verify(state(evidence, outcome="NO_ISSUE_FOUND", cause=None, cited=["E99"]))
    assert result["outcome"] == "ESCALATE"


def test_no_issue_is_rejected_when_the_trace_shows_a_problem():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN)])  # one failure, never retried
    result = verify(state(evidence, outcome="NO_ISSUE_FOUND", cause=None, cited=[by_kind(evidence, "final_answer")]))
    assert result["outcome"] == "ESCALATE"
    assert any("contradicts the trace" in p for p in result["verification"])


def test_no_issue_is_accepted_on_a_healthy_trace():
    evidence = build_evidence([root(answer="ai: Order A100 has shipped."), tool(1)])
    result = verify(state(evidence, outcome="NO_ISSUE_FOUND", cause=None,
                          cited=[by_kind(evidence, "final_answer")], reply="The agent answered correctly."))
    assert result["outcome"] == "NO_ISSUE_FOUND"
    assert result["report"] == "The agent answered correctly."


def test_no_issue_without_a_trace_is_rejected():
    result = verify(state([], outcome="NO_ISSUE_FOUND", cause=None, cited=[]))
    assert result["outcome"] == "ESCALATE"


def test_every_escalation_report_is_written_by_python():
    evidence = build_evidence([root(status="error"), tool(1, error="TypeError('bad index')")])
    result = verify(state(evidence, outcome="ESCALATE", cause=None, cited=[], reply="Looks like a bug."))
    assert result["report"].startswith("Escalated to engineering")
    assert "not verified" in result["report"]  # the model's notes are labelled as such
