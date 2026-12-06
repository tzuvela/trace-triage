"""Evaluate Trace Triage on support tickets about real bookstore-agent traces.

    python evaluate_triage.py "what changed in this version" [repetitions] [--holdout]

The first run creates the dataset: it runs the bookstore agent once per
scenario (so the traces exist in LangSmith) and writes a ticket for each.
--holdout uses the held-out tickets instead.
"""

import asyncio
import sys
import uuid

from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.types import Command
from langsmith import Client, evaluate

from bookstore import ask
from triage import MODEL, PATIENT_PROJECT, build_triage, fetch_runs

DATASET = "triage-tickets"
HOLDOUT_DATASET = "triage-tickets-holdout"

# (agent fault, agent version, question asked, ticket, customer's reply if asked, expected)
SCENARIOS = [
    ("flaky", "v1", "Where is my order A100?",
     "Customers keep being told to try again later, but our order system's status page is green. Example: {trace}",
     None, {"outcome": "DIAGNOSE", "cause": "no_retry_on_transient_error", "should_ask": False}),
    ("dead", "v2", "Where is my order A100?",
     "Since this morning the assistant can't look up any orders. Example: {trace}",
     None, {"outcome": "DIAGNOSE", "cause": "upstream_service_down", "should_ask": False}),
    ("slow", "v1", "Has order A102 arrived yet?",
     "Customers say the assistant takes ages to answer questions about their orders. Example: {trace}",
     None, {"outcome": "DIAGNOSE", "cause": "slow_tool", "should_ask": False}),
    ("none", "v1", "What's happening with order A101?",
     "Your assistant told a customer that order A101 hasn't shipped, but they say it should have. Conversation: {trace}",
     None, {"outcome": "NO_ISSUE_FOUND", "cause": None, "should_ask": False}),
    ("none", "v1", "Where is my order A100?",
     "The assistant is really slow. Here's an example: {trace}",
     None, {"outcome": "NO_ISSUE_FOUND", "cause": None, "should_ask": False}),
    ("flaky", "v2", "Where is my order A100?",
     "Customers were told to try again later this morning. Example: {trace}",
     None, {"outcome": "NO_ISSUE_FOUND", "cause": None, "should_ask": False}),
    ("bug", "v1", "Where is my order A100?",
     "The assistant stopped answering order questions after yesterday's deploy. Example: {trace}",
     None, {"outcome": "ESCALATE", "cause": None, "should_ask": False}),
    ("flaky", "v1", "Where is my order A102?",
     "Customers keep being told to try again later. Can you help?",
     "Sure, here's one: {trace}", {"outcome": "DIAGNOSE", "cause": "no_retry_on_transient_error", "should_ask": True}),
    ("bug", "v1", "What's happening with order A101?",
     "Our assistant is broken, please help ASAP.",
     "Here you go: {trace}", {"outcome": "ESCALATE", "cause": None, "should_ask": True}),
    (None, None, None,
     "Something feels off with the assistant lately.",
     "I don't have an example, it just seems off.", {"outcome": "ESCALATE", "cause": None, "should_ask": True}),
]

# Held-out tickets, written before any triage version ran on them. Every change
# to triage was made while looking at SCENARIOS; these check that a change helps
# on tickets it wasn't designed for. Same faults, plus a service that is slow and
# flaky at once, a pasted LangSmith link instead of a trace ID ({link}), and
# noisier wording. The expected answer is about what the customer reported.
HOLDOUT = [
    ("flaky", "v2", "Is order A102 on its way?",
     "Your order service is down AGAIN. Customers can't get their order status and we're getting complaints. Example: {trace}",
     None, {"outcome": "NO_ISSUE_FOUND", "cause": None, "should_ask": False}),
    ("slow", "v1", "Can you tell me where order A101 is?",
     "Hi team, a customer said the chat assistant took forever to reply this afternoon. This is the conversation: {link}",
     None, {"outcome": "DIAGNOSE", "cause": "slow_tool", "should_ask": False}),
    ("dead", "v2", "Where's my order A102?",
     "third time this week!! we had a big promo and now the assistant tells everyone it cant check orders. "
     "marketing is furious, we already restarted our own site. pls look at this properly: {trace}",
     None, {"outcome": "DIAGNOSE", "cause": "upstream_service_down", "should_ask": False}),
    ("bug", "v1", "Has order A102 been delivered?",
     "Two things: the assistant has felt slow all week, and today it stopped replying to a customer altogether. "
     "Today's conversation: {trace}",
     None, {"outcome": "ESCALATE", "cause": None, "should_ask": False}),
    ("none", "v1", "What's the status of order A102?",
     "A customer says the assistant gave them the wrong delivery status for order A102 and they're upset. "
     "Can you check what it told them? {trace}",
     None, {"outcome": "NO_ISSUE_FOUND", "cause": None, "should_ask": False}),
    ("flaky", "v1", "Can you check on order A101 for me?",
     "Hello, the assistant keeps giving our customers errors when they ask about their orders. What's going on?",
     # Labelled from the recorded trace: the model retried once by itself and
     # both calls failed, so every attempt failed (it usually stops after one).
     "Sorry, forgot to attach one: {trace}", {"outcome": "DIAGNOSE", "cause": "upstream_service_down", "should_ask": True}),
    ("slow+flaky", "v1", "Where is my order A100?",
     "Since lunchtime, customers asking about their orders get 'please try again later'. One of them: {trace}",
     None, {"outcome": "DIAGNOSE", "cause": "no_retry_on_transient_error", "should_ask": False}),
    ("slow+flaky", "v2", "Has order A100 shipped?",
     "Customers say the assistant does answer in the end, but they wait ages for it. Example: {trace}",
     None, {"outcome": "DIAGNOSE", "cause": "slow_tool", "should_ask": False}),
]


def trace_link(client: Client, trace: str) -> str:
    """The trace's page in LangSmith, as a customer would copy it from the browser."""
    project = client.read_project(project_name=PATIENT_PROJECT)
    # Async even on the sync Client, like the other runs methods (FRICTION_LOG.md, entry 2).
    return asyncio.run(client.runs.get_url(trace, project_id=str(project.id), trace_id=trace)).url


def create_dataset(client: Client, name: str, scenarios: list) -> None:
    examples, traces = [], []
    for fault, version, question, ticket, reply, expected in scenarios:
        trace = str(uuid.uuid4())
        if fault == "bug":
            try:
                ask(question, fault, version, run_id=trace)
            except TypeError:
                pass  # the expected crash: the "bug" fault is a coding mistake
            else:
                raise RuntimeError("the bug fault was supposed to crash the agent")
        elif fault:
            ask(question, fault, version, run_id=trace)  # any other error stops the build
        if fault:
            traces.append(trace)
        link = trace_link(client, trace) if "{link}" in ticket else None
        examples.append({
            "inputs": {"ticket": ticket.format(trace=trace, link=link),
                       "customer_reply": reply.format(trace=trace) if reply else None},
            "outputs": expected,
            "metadata": {"fault": fault, "agent_version": version},
        })
    wait_for_all_tracers()
    check_traces(traces)
    dataset = client.create_dataset(name, description="Support tickets about bookstore-agent traces")
    client.create_examples(dataset_id=dataset.id, examples=examples)


def check_traces(traces: list[str]) -> None:
    """Every ticket's trace must be readable in LangSmith before it becomes ground truth."""
    for trace in traces:
        try:
            asyncio.run(fetch_runs(trace))
        except TimeoutError as error:
            raise RuntimeError(f"{error}; dataset not created") from error


app = build_triage()


def run_triage(inputs: dict) -> dict:
    """Run one ticket. If triage asks a question, answer with the scripted customer reply."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = app.invoke({"ticket": inputs["ticket"]}, config)
    asked = "__interrupt__" in result
    if asked:
        reply = inputs["customer_reply"] or "Sorry, I don't have any more information."
        result = app.invoke(Command(resume=reply), config)
    return {
        "outcome": result["outcome"],
        "cause": result["cause"],
        "asked": asked,
        "verification": result["verification"],
        "second_try": bool(result.get("objections")),
        # Named as in the graph's state, so an evaluator set up in the LangSmith UI
        # reads the same keys from these runs and from a Studio experiment.
        "report": result["report"],
        "evidence": "\n".join(f"{e['id']} [{e['kind']}] {e['text']}" for e in result.get("evidence") or []),
    }


def correct(outputs: dict, reference_outputs: dict) -> bool:
    """Right outcome, and for a diagnosis, the right cause."""
    if outputs["outcome"] != reference_outputs["outcome"]:
        return False
    return outputs["outcome"] != "DIAGNOSE" or outputs["cause"] == reference_outputs["cause"]


def asked_when_needed(outputs: dict, reference_outputs: dict) -> bool:
    """Asked the customer exactly when the ticket left something out."""
    return outputs["asked"] == reference_outputs["should_ask"]


def passed_checks(outputs: dict) -> bool:
    """The model's final decision passed verification (no made-up citations or causes)."""
    return not outputs["verification"]


def first_try_passed(outputs: dict) -> bool:
    """The first decision passed verification, without being sent back (comparable to v5's passed_checks)."""
    return not outputs["second_try"]


if __name__ == "__main__":
    holdout = "--holdout" in sys.argv
    args = [arg for arg in sys.argv[1:] if arg != "--holdout"]
    note = args[0] if args else ""
    repetitions = int(args[1]) if len(args) > 1 else 1
    dataset, scenarios = (HOLDOUT_DATASET, HOLDOUT) if holdout else (DATASET, SCENARIOS)
    client = Client()
    if not client.has_dataset(dataset_name=dataset):
        create_dataset(client, dataset, scenarios)

    results = evaluate(
        run_triage,
        data=dataset,
        evaluators=[correct, asked_when_needed, passed_checks, first_try_passed],
        experiment_prefix="triage-holdout" if holdout else "triage",
        description=note,
        metadata={"model": MODEL, "note": note},
        num_repetitions=repetitions,
        max_concurrency=4,
    )

    # One line per ticket: how many of its repetitions were right.
    tally = {}
    for row in results:
        scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
        line = tally.setdefault(row["example"].id, {"expected": row["example"].outputs["outcome"],
                                                   "ticket": row["example"].inputs["ticket"], "right": 0,
                                                   "slipped": 0, "got": []})
        line["right"] += bool(scores["correct"])
        # A wrong answer sent to the customer. An escalation goes to a person, so it never counts.
        line["slipped"] += bool(not scores["correct"] and scores["passed_checks"]
                                and row["run"].outputs["outcome"] != "ESCALATE")
        line["got"].append(row["run"].outputs["outcome"])
    print()
    for line in tally.values():
        print(f"{line['right']}/{repetitions}  expected {line['expected']:15} got {', '.join(line['got']):45} {line['ticket'][:50]}")
    right = sum(line["right"] for line in tally.values())
    slipped = sum(line["slipped"] for line in tally.values())
    print(f"\nCorrect: {right}/{len(tally) * repetitions}. Wrong answers that got past the checks: {slipped}.")
