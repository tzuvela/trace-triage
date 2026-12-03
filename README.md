# LangGraph Trace Triage

Work in progress.

## Stage 1: a bookstore agent, evaluated under tool failures

`bookstore.py` is a small LangGraph agent (`call_model ⇄ run_tools`) with a fake order service that can be made slow, flaky or dead. `evaluate_agent.py` runs it over a LangSmith dataset of 14 questions crossed with faults.

| Fault | v1: tool errors go to the model | v2: LangGraph `RetryPolicy` and an error handler |
|---|---|---|
| none | 4/4 | 4/4 |
| slow | 3/3 | 3/3 |
| flaky | 0/3 | 3/3 |
| dead | 4/4 | 4/4 |

In v1 the model gives up after a single 503 and tells the customer to try again later, even though the service would have answered on the next call. v2 retries inside the graph, and only tells the model when the service is really down.

These are single runs; repeated runs are still to do.

## Stage 2: Trace Triage

`triage.py` takes a vague support ticket about the bookstore agent and ends in one of four outcomes: **DIAGNOSE** (a cause from `playbook.py`, citing evidence), **NO_ISSUE_FOUND**, **ASK** (one question to the customer through `interrupt()`, then resume) or **ESCALATE** (a handover packet).

Python reads the trace from LangSmith and turns it into numbered evidence. The model picks the outcome. A deterministic `verify` step escalates any diagnosis whose citations don't establish every fact the playbook requires for that cause.

`evaluate_triage.py` runs 10 tickets about real traces of the agent:

| Version | Correct | Wrong answers that passed the checks |
|---|---|---|
| v1: evidence kinds only | 8/10 | 2 (a crash diagnosed as "no retry") |
| v2: temporary errors measured separately | 9/10 | 1 (a recovered run diagnosed as "no retry") |
| v3: retries classified; a diagnosis must cite every required kind | 9/10 | 0 (the one miss was escalated by the checks) |

The remaining miss: the customer says users were told to "try again later", but the trace shows the agent retried and recovered. The model believes the ticket over the trace; the checks stop that reaching the customer. These are single runs on 10 tickets.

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
