"""Trace Triage: turn a vague support ticket into one of four outcomes.

    START -> find_trace --(trace ID found)--> collect_evidence -> decide --> verify -> END
                 |                                                  |   ^      |
                 `--(no ID yet)--> ask_customer <--(outcome ASK)----'   `------'
                                        `--> find_trace          (rejected: decide again, once)

Python measures (collect_evidence, verify). The model interprets (decide).
If verify rejects a decision, the model sees why and decides once more;
the second decision faces the same checks, or is escalated.
LangGraph orchestrates, and pauses for the customer with interrupt().
"""

import asyncio
import os
import re
from collections import Counter
from typing import Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langsmith import Client
from pydantic import BaseModel, Field

import playbook

load_dotenv()

PATIENT_PROJECT = "bookstore-agent"  # the LangSmith project the customer's agent traces to
MODEL = os.getenv("TRIAGE_MODEL", "openai:gpt-4.1-mini")
TRACE_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
FIRST_QUESTION = "Could you send the ID or link of one conversation where this happened?"

RULES = f"""You are a support engineer triaging a ticket about a customer's LangGraph agent.
You are given the ticket and numbered evidence measured from one of its traces.

Choose one outcome:
- DIAGNOSE: a cause from the playbook explains the problem. Name it and cite the evidence IDs that show it.
- NO_ISSUE_FOUND: the trace does not show the problem the customer reports. Cite the evidence that shows it worked.
- ASK: you need one specific fact from the customer to decide. Write that one question.
- ESCALATE: the trace shows a problem that no playbook cause explains, or there is no trace to check.
  Write a handover packet for engineering: facts (with evidence IDs), hypotheses, what was checked, what is still needed.

Only use causes from this playbook:
{playbook.as_text()}

Cite only evidence IDs from the list. Do not state facts that are not in the evidence."""


class Decision(BaseModel):
    outcome: Literal["DIAGNOSE", "NO_ISSUE_FOUND", "ASK", "ESCALATE"]
    cause: Optional[str] = Field(description="Playbook cause name, only for DIAGNOSE")
    evidence: list[str] = Field(description="IDs of the evidence items you rely on, e.g. ['E2', 'E3']")
    question: Optional[str] = Field(description="The one question to ask, only for ASK")
    reply: str = Field(description="The reply to the customer, or the handover packet for ESCALATE")


class Triage(TypedDict, total=False):
    ticket: str
    trace_id: Optional[str]
    evidence: list[dict]
    decision: dict
    questions_asked: int
    outcome: str             # final, after verify
    cause: Optional[str]     # set only when verify accepted a diagnosis
    objections: list[str]    # why verify rejected the first decision; decide sees them once
    verification: list[str]  # why verify rejected the model's decision, if it did
    report: str              # what goes out: the model's reply, or a packet built in Python


# --- Evidence: plain Python over the trace ----------------------------------

async def fetch_runs(trace_id: str) -> list:
    """All runs in one trace.

    Traces arrive in LangSmith a few runs at a time, and nothing in the
    response says whether all have arrived. So read until the root run is
    there, every run has finished, and two reads in a row agree. That makes
    a complete trace very likely, not certain.
    """
    client = Client()
    project = await client.aread_project(project_name=PATIENT_PROJECT)
    previous = None
    for _ in range(15):
        response = await client.traces.list_runs(
            trace_id,
            project_id=str(project.id),
            selects=["ID", "NAME", "RUN_TYPE", "STATUS", "START_TIME", "LATENCY_SECONDS",
                     "ERROR_PREVIEW", "INPUTS_PREVIEW", "OUTPUTS_PREVIEW", "PARENT_RUN_IDS"],
        )
        runs = sorted(response.items, key=lambda run: run.start_time)
        finished = any(not run.parent_run_ids for run in runs) and all(
            run.status in ("success", "error") for run in runs)
        seen = {str(run.id) for run in runs} if finished else None
        if seen and seen == previous:
            return runs
        previous = seen
        await asyncio.sleep(2)
    # Fail closed: a trace that never settled may be missing the runs that matter.
    raise TimeoutError(f"trace {trace_id} was missing or still incomplete in LangSmith")


def build_evidence(runs: list) -> list[dict]:
    """Turn runs into numbered facts, each pointing at the run it came from."""
    evidence = []

    def add(kind, run, text, call=None):
        evidence.append({"id": f"E{len(evidence) + 1}", "kind": kind, "run_id": str(run.id),
                         "text": text, "call": call})

    def first_line(text):
        return (text or "").split("Traceback")[0].strip()

    root = next((run for run in runs if not run.parent_run_ids), None)
    if root is None:
        return evidence
    tools = [run for run in runs if run.run_type == "tool"]
    model_calls = sum(run.run_type == "llm" for run in runs)
    add("run_summary", root, f"The run took {root.latency_seconds:.1f}s and ended with status '{root.status}' "
        f"after {model_calls} model calls and {len(tools)} tool calls.")
    if root.status == "error":
        add("run_crashed", root, f"The run crashed: {first_line(root.error_preview)}")

    for run in tools:
        call = f"{run.name}({run.inputs_preview})"
        if run.status == "error":
            error = first_line(run.error_preview)
            temporary = any(sign in error for sign in ("503", "429", "Timeout", "timed out"))
            add("tool_error_transient" if temporary else "tool_error", run, f"{call} failed: {error}", call)
        else:
            add("tool_result", run, f"{call} returned: {run.outputs_preview}", call)
        if run.latency_seconds > playbook.SLOW_TOOL_SECONDS:
            add("tool_slow", run, f"{call} took {run.latency_seconds:.1f}s of the run's {root.latency_seconds:.1f}s.", call)

    # Attempts are grouped by tool name and arguments: a retry repeats the same
    # request. This is a heuristic: two separate requests with identical arguments
    # count as attempts of one, and a long argument preview could be truncated.
    tries = Counter((run.name, run.inputs_preview) for run in tools)
    failures = Counter((run.name, run.inputs_preview) for run in tools if run.status == "error")
    for (name, args), count in tries.items():
        failed = failures[(name, args)]
        if failed == 0:
            kind = "tool_attempts"
        elif failed == count == 1:
            kind = "failed_once"
        elif failed == count:
            kind = "failed_every_attempt"
        else:
            kind = "recovered_after_retry"
        first = next(run for run in tools if (run.name, run.inputs_preview) == (name, args))
        add(kind, first, f"{name}({args}) was tried {count} time(s): {failed} failed, {count - failed} succeeded.",
            f"{name}({args})")

    if root.outputs_preview:
        add("final_answer", root, f"The agent's final answer: {root.outputs_preview}")
    return evidence


# --- Graph nodes -------------------------------------------------------------

def find_trace(state: Triage) -> dict:
    # A pasted LangSmith link holds several IDs (organisation, project, trace,
    # run), so prefer the one marked as the trace; otherwise take the first ID.
    ticket = state["ticket"]
    link = re.search(rf"(?:/trace/|trace_id=)({TRACE_ID.pattern})", ticket)
    if link:
        return {"trace_id": link.group(1)}
    match = TRACE_ID.search(ticket)
    return {"trace_id": match.group(0) if match else None}


def collect_evidence(state: Triage) -> dict:
    try:
        runs = asyncio.run(fetch_runs(state["trace_id"]))
    except TimeoutError:
        return {"evidence": []}  # nothing to stand on: verify will not let a diagnosis through
    except Exception as error:  # a wrong key, region or project, or the network: record why, don't guess
        reason = f"LangSmith could not be read: {type(error).__name__}: {str(error)[:200]}"
        return {"evidence": [{"id": "E1", "kind": "trace_unreadable", "call": None,
                              "run_id": state["trace_id"], "text": reason}]}
    return {"evidence": build_evidence(runs)}


def decide(state: Triage) -> dict:
    evidence = state.get("evidence") or []
    listing = "\n".join(f"{e['id']} [{e['kind']}] {e['text']}" for e in evidence) or "(no trace available)"
    retry = ""
    if state.get("objections"):
        previous = state["decision"]
        retry = (f"\n\nYour previous decision was {previous['outcome']} {previous['cause'] or ''} citing "
                 f"{', '.join(previous['evidence']) or 'nothing'}. It failed these checks:\n"
                 + "\n".join(f"- {p}" for p in state["objections"])
                 + "\nDecide again from the evidence.")
    llm = init_chat_model(MODEL).with_structured_output(Decision)
    decision = llm.invoke([
        ("system", RULES),
        ("user", f"Ticket:\n{state['ticket']}\n\nEvidence:\n{listing}{retry}"),
    ])
    return {"decision": decision.model_dump()}


def ask_customer(state: Triage) -> dict:
    # interrupt() pauses here. On resume this node runs again from the top,
    # so it must do nothing before the interrupt that can't safely repeat.
    question = (state.get("decision") or {}).get("question") or FIRST_QUESTION
    reply = interrupt(question)
    ticket = f"{state['ticket']}\n\nWe asked: {question}\nCustomer replied: {reply}"
    return {"ticket": ticket, "questions_asked": state.get("questions_asked", 0) + 1, "evidence": []}


def check_decision(decision: dict, evidence: list[dict]) -> list[str]:
    """Problems with the model's decision. An empty list means it passed."""
    by_id = {e["id"]: e for e in evidence}
    problems = [f"{i} is not in the evidence" for i in decision["evidence"] if i not in by_id]
    cited = [by_id[i] for i in decision["evidence"] if i in by_id]
    if decision["outcome"] == "NO_ISSUE_FOUND":
        shown = sorted(playbook.PROBLEM_KINDS & {e["kind"] for e in evidence})
        if shown:
            problems.append(f"'no issue' contradicts the trace, which shows {', '.join(shown)}")
        if not any(e["kind"] in ("final_answer", "tool_result") for e in cited):
            problems.append("'no issue' must cite the agent's answer or a successful tool result")
    if decision["outcome"] != "DIAGNOSE":
        return problems
    cause = playbook.PLAYBOOK.get(decision["cause"] or "")
    if cause is None:
        return problems + [f"'{decision['cause']}' is not a playbook cause"]
    # Every kind the cause needs must be cited, and from the same tool call:
    # a 503 on one call plus a single failed attempt on another proves nothing.
    needed = set(cause["evidence"])
    if not any(needed <= {e["kind"] for e in cited if e["call"] == call} for call in {e["call"] for e in cited}):
        problems.append(f"'{decision['cause']}' needs cited evidence of kind {sorted(needed)} from one tool call")
    return problems


def escalation_packet(state: Triage, problems: list[str]) -> str:
    """Written by Python, never by the model, so a rejected answer can't leak out."""
    lines = ["Escalated to engineering: triage could not confirm a cause."]
    if state.get("objections"):
        lines += ["", "The first proposed answer failed these checks:"] + [f"- {p}" for p in state["objections"]]
    if problems:
        which = "second" if state.get("objections") else "proposed"
        lines += ["", f"The {which} answer failed these checks:"] + [f"- {p}" for p in problems]
    if state["decision"]["outcome"] == "ASK":
        lines += ["", f"Still missing after one question: {state['decision']['question']}"]
    if state["decision"]["outcome"] == "ESCALATE" and not problems:
        lines += ["", "Triage notes (written by the model, not verified):", state["decision"]["reply"]]
    evidence = state.get("evidence") or []
    lines += ["", "Evidence collected:"]
    lines += [f"- {e['id']} [{e['kind']}] {e['text']} (run {e['run_id']})" for e in evidence] or [
        "- none: there was no trace, or it was missing or incomplete in LangSmith"]
    lines += ["", "Ticket:", state["ticket"]]
    return "\n".join(lines)


def verify(state: Triage) -> dict:
    """Deterministic checks. A decision that fails them goes back to decide once, with the reasons;
    if the second decision fails too, it is escalated with a packet written here."""
    decision = state["decision"]
    problems = check_decision(decision, state.get("evidence") or [])
    if problems and not state.get("objections"):
        return {"objections": problems}  # one more decision, with the reasons; no outcome yet
    # Every escalation is written by Python. ASK here means we already asked once.
    if problems or decision["outcome"] in ("ASK", "ESCALATE"):
        return {"outcome": "ESCALATE", "cause": None, "verification": problems,
                "report": escalation_packet(state, problems)}
    cause = decision["cause"] if decision["outcome"] == "DIAGNOSE" else None
    return {"outcome": decision["outcome"], "cause": cause, "verification": [], "report": decision["reply"]}


# --- Edges -------------------------------------------------------------------

def after_find_trace(state: Triage) -> str:
    if state["trace_id"]:
        return "collect_evidence"
    return "decide" if state.get("questions_asked") else "ask_customer"


def after_decide(state: Triage) -> str:
    asked = state.get("questions_asked", 0)
    # A second decision works from the same evidence: it can't open a conversation with the customer.
    if state["decision"]["outcome"] == "ASK" and not asked and not state.get("objections"):
        return "ask_customer"
    return "verify"


def after_verify(state: Triage) -> str:
    return END if state.get("outcome") else "decide"


def build_triage(checkpointer=True):
    """Compile the triage graph.

    Scripts need their own checkpointer so interrupt() can pause and resume.
    Under `langgraph dev` (Studio), pass False: the server brings its own.
    """
    graph = StateGraph(Triage)
    for node in (find_trace, collect_evidence, decide, ask_customer, verify):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "find_trace")
    graph.add_conditional_edges("find_trace", after_find_trace, ["collect_evidence", "ask_customer", "decide"])
    graph.add_edge("collect_evidence", "decide")
    graph.add_conditional_edges("decide", after_decide, ["ask_customer", "verify"])
    graph.add_edge("ask_customer", "find_trace")
    graph.add_conditional_edges("verify", after_verify, ["decide", END])
    # The checkpointer saves state at each step, which is what lets interrupt() pause and resume.
    return graph.compile(checkpointer=InMemorySaver() if checkpointer else None)


def show(result: dict) -> None:
    print(f"\nOutcome: {result['outcome']}" + (f" ({result['cause']})" if result["cause"] else ""))
    if not result["verification"]:
        print(f"Cited: {', '.join(result['decision']['evidence']) or 'nothing'}")
    print(f"\n{result['report']}")


if __name__ == "__main__":
    import sys
    import uuid

    from langgraph.types import Command
    from langsmith import tracing_context

    ticket = sys.argv[1] if len(sys.argv) > 1 else input("Ticket: ")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "run_name": "trace-triage"}
    app = build_triage()
    with tracing_context(project_name="trace-triage"):
        result = app.invoke({"ticket": ticket}, config)
        while "__interrupt__" in result:
            reply = input(f"\nTriage asks: {result['__interrupt__'][0].value}\nYour reply: ")
            result = app.invoke(Command(resume=reply), config)
    show(result)
