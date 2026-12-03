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

## Stage 2 (planned)

A triage workflow that takes a vague support ticket and a trace, and either diagnoses the cause with cited run IDs, asks the customer one question (`interrupt()`), escalates, or reports no issue.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # add your keys
.venv/bin/python bookstore.py flaky v1
.venv/bin/python evaluate_agent.py v2
```

`FRICTION_LOG.md` collects what was confusing along the way. 
