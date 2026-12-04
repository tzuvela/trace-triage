# LangGraph Trace Triage

Work in progress.

## Stage 1: a bookstore agent, evaluated under tool failures

`bookstore.py` is a small LangGraph agent (`call_model ⇄ run_tools`) with a fake order service that can be made slow, flaky or dead. `evaluate_agent.py` runs it over a LangSmith dataset of 14 questions crossed with faults.

Three repetitions of each version, 42 answers each, `gpt-4.1-mini`:

| Fault | v1: tool errors go to the model | v2: LangGraph `RetryPolicy` and an error handler |
|---|---|---|
| none | 12/12 | 12/12 |
| slow | 9/9 | 9/9 |
| flaky | 0/9 | 9/9 |
| dead | 12/12 | 12/12 |

In v1 the model gives up after a single 503 and tells the customer to try again later, even though the service would have answered on the next call. v2 retries inside the graph, and only tells the model when the service is really down.

Repeating the runs also exposed a bug in the evaluator, not the agent: it looked for the word "processing", and a correct answer saying "being processed" failed. It now matches the stem "process", and the dataset examples were updated (LangSmith keeps the earlier version).

## Stage 2: Trace Triage

`triage.py` takes a vague support ticket about the bookstore agent and ends in one of four outcomes: **DIAGNOSE** (a cause from `playbook.py`, citing evidence), **NO_ISSUE_FOUND**, **ASK** (one question to the customer through `interrupt()`, then resume) or **ESCALATE** (a handover packet).

Python reads the trace from LangSmith and turns it into numbered evidence. The model picks the outcome. A deterministic `verify` step escalates any diagnosis whose citations don't establish every fact the playbook requires for that cause.

`evaluate_triage.py` runs 10 tickets about real traces of the agent. The first three versions were single runs during development; the current version was run three times:

| Version | Correct | Wrong answers that got past the checks |
|---|---|---|
| v1: evidence kinds only | 8/10 | 2 (a crash diagnosed as "no retry") |
| v2: temporary errors measured separately | 9/10 | 1 (a recovered run diagnosed as "no retry") |
| v3: retries classified; a diagnosis must cite every required kind | 9/10 | 0 |
| v4 (current): evidence from one tool call; escalation packet written in Python; 3 repetitions | 27/30 | 0 |

The remaining miss is the same ticket every time: the customer says users were told to "try again later", but the trace shows the agent retried and recovered. The model believes the ticket over the trace and proposes "no retry"; `verify` rejects it, because there is no single failed attempt to cite, and escalates with a packet written in Python. The rejected diagnosis never reaches the customer.

`verify` checks the structure of a decision (real evidence IDs, a playbook cause, the required facts from one tool call). It does not check every sentence of the reply; that is what an LLM judge in the LangSmith UI is for.

The deterministic parts are covered by tests: `.venv/bin/python -m pytest -q`.

Try it:

```bash
.venv/bin/python triage.py "Customers keep being told to try again later. Can you help?"
```

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # add your keys
.venv/bin/python bookstore.py flaky v1
.venv/bin/python evaluate_agent.py v2
.venv/bin/python evaluate_triage.py "what changed"
```

**Start with `HANDBOOK.md`**: how everything works, how to run it, and how to operate it in LangSmith Studio (`langgraph dev`).

`FRICTION_LOG.md` collects what was confusing along the way. 
