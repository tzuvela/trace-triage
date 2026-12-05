"""Evaluate Trace Triage on support tickets about real bookstore-agent traces.

    python evaluate_triage.py "what changed in this version" [repetitions]

The first run creates the dataset: it runs the bookstore agent once per
scenario (so the traces exist in LangSmith) and writes a ticket for each.
"""

import asyncio
import sys
import uuid

from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.types import Command
from langsmith import Client, evaluate

from bookstore import ask
from triage import MODEL, build_triage, fetch_runs

DATASET = "triage-tickets"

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


def create_dataset(client: Client) -> None:
    examples, traces = [], []
    for fault, version, question, ticket, reply, expected in SCENARIOS:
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
        examples.append({
            "inputs": {"ticket": ticket.format(trace=trace),
                       "customer_reply": reply.format(trace=trace) if reply else None},
            "outputs": expected,
            "metadata": {"fault": fault, "agent_version": version},
        })
    wait_for_all_tracers()
    check_traces(traces)
    dataset = client.create_dataset(DATASET, description="Support tickets about bookstore-agent traces")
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
        "reply": result["report"],
        # So an LLM judge set up in the LangSmith UI can check the reply against the evidence.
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
    note = sys.argv[1] if len(sys.argv) > 1 else ""
    repetitions = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    client = Client()
    if not client.has_dataset(dataset_name=DATASET):
        create_dataset(client)

    results = evaluate(
        run_triage,
        data=DATASET,
        evaluators=[correct, asked_when_needed, passed_checks, first_try_passed],
        experiment_prefix="triage",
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
        line["slipped"] += bool(not scores["correct"] and scores["passed_checks"])
        line["got"].append(row["run"].outputs["outcome"])
    print()
    for line in tally.values():
        print(f"{line['right']}/{repetitions}  expected {line['expected']:15} got {', '.join(line['got']):45} {line['ticket'][:50]}")
    right = sum(line["right"] for line in tally.values())
    slipped = sum(line["slipped"] for line in tally.values())
    print(f"\nCorrect: {right}/{len(tally) * repetitions}. Wrong answers that got past the checks: {slipped}.")
