"""The support playbook: the causes triage is allowed to diagnose.

Each cause says what it looks like and which kinds of evidence must ALL be
cited for it. A support engineer extends this file, not the prompt.

Evidence kinds come from `build_evidence` in triage.py:
run_summary, run_crashed, tool_result, tool_error, tool_error_transient, tool_slow,
tool_attempts, failed_once, failed_every_attempt, recovered_after_retry, final_answer;
and from `collect_evidence`, when LangSmith can't be read: trace_unreadable
"""

SLOW_TOOL_SECONDS = 3

# Evidence kinds that mean something went wrong. "No issue found" can't be
# claimed while the trace shows any of them.
PROBLEM_KINDS = {"run_crashed", "tool_error", "failed_once", "failed_every_attempt", "tool_slow", "trace_unreadable"}

PLAYBOOK = {
    "no_retry_on_transient_error": {
        "looks_like": "A tool failed with a temporary error (503, timeout) and the agent gave up "
        "after a single attempt, telling the customer to try again later.",
        "evidence": ["tool_error_transient", "failed_once"],
        "fix": "Retry the tool inside the graph (a RetryPolicy on the tools node) before the model sees the error.",
    },
    "upstream_service_down": {
        "looks_like": "A tool failed on every one of several attempts. The agent's apology was right; "
        "the service it depends on is down.",
        "evidence": ["tool_error_transient", "failed_every_attempt"],
        "fix": "Not an agent bug. Escalate to the team that owns the service and check its status.",
    },
    "slow_tool": {
        "looks_like": f"A tool call took more than {SLOW_TOOL_SECONDS} seconds and most of the run's time.",
        "evidence": ["tool_slow"],
        "fix": "Check the service's latency; add a timeout or cache the lookup.",
    },
}


def as_text() -> str:
    """The playbook as the model reads it."""
    return "\n".join(
        f"- {name}: {cause['looks_like']} Cite evidence of every kind: {', '.join(cause['evidence'])}."
        for name, cause in PLAYBOOK.items()
    )
