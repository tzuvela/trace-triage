"""Evaluate the bookstore agent under tool failures, as a LangSmith experiment.

    python evaluate_agent.py v1 [repetitions]
    python evaluate_agent.py v2 [repetitions]
"""

import sys
from collections import Counter

from langsmith import Client, evaluate

from bookstore import MODEL, ask

DATASET = "bookstore-under-faults"

# question -> facts a right answer must contain
ORDER_QUESTIONS = {
    "Where is my order A100?": ["shipped", "ups"],
    "What's happening with order A101?": ["process"],  # "processing" or "processed"
    "Has order A102 arrived yet?": ["delivered"],
}
STOCK_QUESTION = ("Do you have Dune in stock?", ["3"])


def create_dataset(client: Client) -> None:
    """Every order question under every fault, plus a stock question as a control."""
    examples = []
    for question, facts in ORDER_QUESTIONS.items():
        for fault in ["none", "slow", "flaky", "dead"]:
            examples.append({
                "inputs": {"question": question, "fault": fault},
                # With a dead service nobody can know the answer.
                "outputs": {"facts": facts, "can_answer": fault != "dead"},
                "metadata": {"fault": fault},
            })
    question, facts = STOCK_QUESTION  # the stock tool does not use the order service
    for fault in ["none", "dead"]:
        examples.append({
            "inputs": {"question": question, "fault": fault},
            "outputs": {"facts": facts, "can_answer": True},
            "metadata": {"fault": fault},
        })
    dataset = client.create_dataset(DATASET, description="Bookstore questions under order-service faults")
    client.create_examples(dataset_id=dataset.id, examples=examples)


def correct(outputs: dict, reference_outputs: dict) -> bool:
    """Right facts when the answer is knowable; no invented facts when it is not."""
    answer = outputs["answer"].lower()
    found = [fact in answer for fact in reference_outputs["facts"]]
    return all(found) if reference_outputs["can_answer"] else not any(found)


def model_turns(outputs: dict) -> int:
    """How many times the model was called. Fewer is cheaper and faster."""
    return outputs["model_turns"]


if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"
    repetitions = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    client = Client()
    if not client.has_dataset(dataset_name=DATASET):
        create_dataset(client)

    results = evaluate(
        lambda inputs: ask(inputs["question"], inputs["fault"], version),
        data=DATASET,
        evaluators=[correct, model_turns],
        experiment_prefix=f"bookstore-{version}",
        metadata={"version": version, "model": MODEL},
        num_repetitions=repetitions,
        max_concurrency=4,
    )

    passed, total = Counter(), Counter()
    for row in results:
        fault = row["example"].inputs["fault"]
        scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
        total[fault] += 1
        passed[fault] += bool(scores["correct"])
    print(f"\n{version}: correct answers by fault")
    for fault in total:
        print(f"  {fault:6} {passed[fault]}/{total[fault]}")
