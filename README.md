# LangGraph Trace Triage

A LangGraph support agent with reproducible faults, and a LangGraph workflow that triages support tickets about it from its LangSmith traces. Both are evaluated with LangSmith experiments.

Tested with Python 3.13, `langgraph` 1.2.24, `langchain` 1.5.2, `langchain-openai` 1.8.5, `langsmith` 0.16.3, `langgraph-cli` 0.4.45 and `gpt-4.1-mini`.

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

Python reads the trace from LangSmith and turns it into numbered evidence. The model picks the outcome. A deterministic `verify` step rejects any diagnosis whose citations don't establish every fact the playbook requires for that cause. A rejected decision goes back to the model once, with the reasons; if the second decision fails too, it is escalated.

`evaluate_triage.py` runs 10 tickets about real traces of the agent. The first three versions were single runs during development; later versions were run three times each:

| Version | Correct | Wrong answers that got past the checks |
|---|---|---|
| v1: evidence kinds only | 8/10 | 2 (a crash diagnosed as "no retry") |
| v2: temporary errors measured separately | 9/10 | 1 (a recovered run diagnosed as "no retry") |
| v3: retries classified; a diagnosis must cite every required kind | 9/10 | 0 |
| v4: evidence from one tool call; escalation packet written in Python; 3 repetitions | 27/30 | 0 |
| v5: checks for every outcome; every escalation written in Python; trace reads fail closed; 3 repetitions | 28/30 | 0 |
| v6 (current): a rejected decision goes back to the model once, with the checks' reasons; 3 repetitions | 30/30 | 0 |

How to read v5's 28/30: 28 decisions were right; the other 2 were **safe escalations, not correct answers**. Both are the same ticket: the customer says users were told to "try again later", but the trace shows the agent retried and recovered, so the right answer is "no issue found". The model sometimes believes the ticket over the trace and proposes "no retry"; `verify` rejects it, because there is no single failed attempt to cite, and escalated it with a packet written in Python. The system favours safety over coverage: a wrong diagnosis never reaches the customer.

How v6 reaches 30/30: `verify` now sends its objections back to the model once. On that ticket the first decision was "no retry" in all 3 repetitions, and the second was "no issue found". The model's first decision is no better (it passed the checks 0.87 of the time, against 0.90 in v5); the second try is what changed. Every answer that goes out still passes the same checks, so the second try can't let a wrong diagnosis through, and a second failure is escalated as before. It cost 13% more tokens and no extra time. In the LangSmith compare view, only that ticket changed and none got worse. This is 10 tickets, and the change was made after seeing which one failed: it shows the second try works here, not that it generalises.

`verify` checks the structure of every decision: real evidence IDs; for a diagnosis, a playbook cause with all its required facts from one tool call; for "no issue found", no problem in the trace and a cited answer or successful tool result. Every escalation is written by Python. It does not check every sentence of a reply; that is what an LLM judge in the LangSmith UI is for.

**Known limitation:** attempts are grouped by tool name and argument preview, because a retry repeats the same request. Two genuinely separate requests with identical arguments would count as attempts of one.

**Related LangSmith tools:** LangSmith Engine makes recommendations from a project's production traces, and the CLI's `langsmith investigate` groups a project's failed runs by error. Triage starts from one customer's ticket and judges behaviour, not just errors: a run that retried and recovered still shows 503 errors, but triage concludes the customer's conversation was fine. See HANDBOOK.md, section 9.

The deterministic parts are covered by 17 tests, including one that runs the whole graph with LangSmith and the model replaced by scripted fakes: `.venv/bin/python -m pytest -q`.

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

**To run it, follow `RUNBOOK.md`.** For how everything works, read `HANDBOOK.md`.

`FRICTION_LOG.md` collects what was confusing along the way.
