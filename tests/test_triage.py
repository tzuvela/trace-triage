"""Tests for the deterministic parts of triage: evidence and verification.

No network and no model calls: runs are faked with SimpleNamespace.
Run with:  .venv/bin/python -m pytest -q
"""

from types import SimpleNamespace

import triage
from triage import Decision, after_decide, after_verify, build_evidence, build_triage, check_decision, find_trace, verify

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


def verify_twice(s):
    """A rejected decision goes back to decide once; the same decision again is escalated."""
    first = verify(s)
    assert "outcome" not in first and first["objections"]
    return verify({**s, **first})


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
    result = verify_twice(state(evidence, cited=cited, reply="Your agent never retries."))
    assert result["outcome"] == "ESCALATE"
    assert result["cause"] is None
    assert "never retries" not in result["report"]
    assert "failed these checks" in result["report"]


def test_citing_evidence_that_does_not_exist_is_rejected():
    evidence = build_evidence([root(), tool(1)])
    result = verify_twice(state(evidence, outcome="NO_ISSUE_FOUND", cause=None, cited=["E99"]))
    assert result["outcome"] == "ESCALATE"


def test_no_issue_is_rejected_when_the_trace_shows_a_problem():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN)])  # one failure, never retried
    result = verify_twice(state(evidence, outcome="NO_ISSUE_FOUND", cause=None, cited=[by_kind(evidence, "final_answer")]))
    assert result["outcome"] == "ESCALATE"
    assert any("contradicts the trace" in p for p in result["verification"])


def test_no_issue_is_accepted_on_a_healthy_trace():
    evidence = build_evidence([root(answer="ai: Order A100 has shipped."), tool(1)])
    result = verify(state(evidence, outcome="NO_ISSUE_FOUND", cause=None,
                          cited=[by_kind(evidence, "final_answer")], reply="The agent answered correctly."))
    assert result["outcome"] == "NO_ISSUE_FOUND"
    assert result["report"] == "The agent answered correctly."


def test_no_issue_without_a_trace_is_rejected():
    result = verify_twice(state([], outcome="NO_ISSUE_FOUND", cause=None, cited=[]))
    assert result["outcome"] == "ESCALATE"


def test_every_escalation_report_is_written_by_python():
    evidence = build_evidence([root(status="error"), tool(1, error="TypeError('bad index')")])
    result = verify(state(evidence, outcome="ESCALATE", cause=None, cited=[], reply="Looks like a bug."))
    assert result["report"].startswith("Escalated to engineering")
    assert "not verified" in result["report"]  # the model's notes are labelled as such


# --- One more decision after a rejection ------------------------------------

def test_a_first_rejection_goes_back_to_decide_with_the_reasons():
    evidence = build_evidence([root(), tool(1, error=SERVICE_DOWN), tool(2)])  # recovered
    first = verify(state(evidence, cited=[by_kind(evidence, "tool_error_transient")]))
    assert any("from one tool call" in p for p in first["objections"])
    assert after_verify(first) == "decide"


def test_a_corrected_second_decision_is_accepted():
    evidence = build_evidence([root(answer="ai: Order A100 has shipped."), tool(1, error=SERVICE_DOWN), tool(2)])
    s = state(evidence, outcome="NO_ISSUE_FOUND", cause=None, cited=[by_kind(evidence, "final_answer")],
              reply="The agent retried and answered.")
    result = verify({**s, "objections": ["an earlier diagnosis was rejected"]})
    assert result["outcome"] == "NO_ISSUE_FOUND"
    assert after_verify(result) == "__end__"


def test_a_second_decision_cannot_ask_the_customer():
    s = state([], outcome="ASK", cause=None)
    assert after_decide(s) == "ask_customer"
    assert after_decide({**s, "objections": ["an earlier decision was rejected"]}) == "verify"


def test_the_graph_retries_once_and_the_model_sees_why(monkeypatch):
    """The whole graph, with LangSmith and the model replaced by scripted fakes."""
    runs = [root(answer="ai: Order A100 has shipped."), tool(1, error=SERVICE_DOWN), tool(2)]
    evidence = build_evidence(runs)
    # The model believes the ticket over the trace, then corrects itself.
    first = Decision(outcome="DIAGNOSE", cause="no_retry_on_transient_error",
                     evidence=[by_kind(evidence, "tool_error_transient")], question=None,
                     reply="Your agent never retries.")
    second = Decision(outcome="NO_ISSUE_FOUND", cause=None, evidence=[by_kind(evidence, "final_answer")],
                      question=None, reply="The agent retried and answered.")
    prompts, answers = [], [first, second]

    class FakeModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            prompts.append(messages[-1][1])
            return answers.pop(0)

    async def fake_fetch_runs(trace_id):
        return runs

    monkeypatch.setattr(triage, "fetch_runs", fake_fetch_runs)
    monkeypatch.setattr(triage, "init_chat_model", lambda model: FakeModel())

    result = build_triage().invoke({"ticket": f"Users were told to try again later: {TRACE}"},
                                   {"configurable": {"thread_id": "test"}})
    assert result["outcome"] == "NO_ISSUE_FOUND"
    assert "never retries" not in result["report"]
    assert len(prompts) == 2 and "failed these checks" in prompts[1]


def test_a_pasted_langsmith_link_gives_the_trace_id_not_the_organisation_id():
    org, project, trace = (f"{n}{n * 7}-{n * 4}-{n * 4}-{n * 4}-{n * 12}" for n in "abc")
    new_style = f"Slow reply: https://eu.smith.langchain.com/o/{org}/projects/p/{project}/trace/{trace}/run/{trace}"
    old_style = f"Slow reply: https://eu.smith.langchain.com/o/{org}/projects/p/{project}/r/{trace}?trace_id={trace}"
    assert find_trace({"ticket": new_style})["trace_id"] == trace
    assert find_trace({"ticket": old_style})["trace_id"] == trace
    assert find_trace({"ticket": f"Example: {trace}"})["trace_id"] == trace
    assert find_trace({"ticket": "No example, sorry."})["trace_id"] is None


def test_a_failed_trace_read_becomes_evidence_and_escalates(monkeypatch):
    async def refused(trace_id):
        raise PermissionError("403 Forbidden")
    monkeypatch.setattr(triage, "fetch_runs", refused)
    evidence = triage.collect_evidence({"trace_id": TRACE})["evidence"]
    assert kinds(evidence) == ["trace_unreadable"] and "PermissionError: 403 Forbidden" in evidence[0]["text"]
    result = verify_twice(state(evidence, outcome="NO_ISSUE_FOUND", cause=None, cited=["E1"]))
    assert result["outcome"] == "ESCALATE" and "PermissionError" in result["report"]
