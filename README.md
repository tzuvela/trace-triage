# LangGraph Trace Triage

A LangGraph support agent with reproducible faults, and a LangGraph workflow that triages support tickets about it from its LangSmith traces. Both are evaluated with LangSmith experiments.

Tested with Python 3.13, `langgraph` 1.2.25, `langchain` 1.5.2, `langchain-openai` 1.8.5, `langsmith` 0.16.6, `langgraph-cli` 0.4.45 and `gpt-4.1-mini`.

## Results in LangSmith

The three datasets are shared publicly, with every experiment, run and score; no account needed. Experiment names are generated, so this is which is which:

- [Stage 1, `bookstore-under-faults`](https://eu.smith.langchain.com/public/e5e3fbf8-dc8f-458a-a1b7-5ee51873b4cd/d): the table below is `bookstore-v1-55f10688` against `bookstore-v2-d25d3f18`.
- [Development tickets, `triage-tickets`](https://eu.smith.langchain.com/public/d470432b-1572-4ca4-90b4-6ca9a6ff00bd/d): v5 is `triage-2594cb59`, v6 `triage-37b352b9`, the current version `triage-49ff5f86`. The judge's first version scored `triage-065b58a4`, its second `triage-6c3daf54`; `triage-3c9b2534` and `triage-5c0e6b0a` are set-up runs from while the judge was being configured (the second is the empty-reply trap in the friction log, entry 7).
- [Held-out tickets, `triage-tickets-holdout`](https://eu.smith.langchain.com/public/1e8c7e43-8080-406c-abb0-c03ddf014c6d/d): v5 is `triage-holdout-99e5e1dd`, v6 `triage-holdout-672ad9a0`, the current version `triage-holdout-dce14b1b`.

## Stage 1: a bookstore agent, evaluated under tool failures

`bookstore.py` is a small LangGraph agent (`call_model ⇄ run_tools`) with a fake order service that can be made slow, flaky, dead or buggy. `evaluate_agent.py` runs it over a LangSmith dataset of 14 questions crossed with faults.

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

`evaluate_triage.py` runs two sets of tickets about real traces of the agent. The **development** set (10 tickets) is what every change was made against. The **held-out** set (8 tickets, `--holdout`) was written and committed before any triage version ran on it, to check that a change helps on tickets it wasn't designed for. v1–v3 were single runs while building; later versions were run three times.

| Version | Development | Held-out | Wrong answers that got past the checks |
|---|---|---|---|
| v1: evidence kinds only | 8/10 | | 2 (a crash diagnosed as "no retry") |
| v2: temporary errors measured separately | 9/10 | | 1 (a recovered run diagnosed as "no retry") |
| v3: retries classified; a diagnosis must cite every required kind | 9/10 | | 0 |
| v4: evidence from one tool call; escalation packet written in Python | 27/30 | | 0 |
| v5: checks for every outcome; every escalation written in Python; trace reads fail closed | 28/30 | 18/24 | 0 |
| v6: a rejected decision goes back to the model once, with the checks' reasons | 30/30 | 21/24 | 0 |
| v6 with the link fix (current), run again | 29/30, then 30/30 | 22/24 | 0 |

"Wrong answers that got past the checks" are wrong diagnoses or "no issue found" replies that passed `verify` and would reach the customer. An escalation goes to a person, so it never counts.

**v5's miss.** All on one kind of ticket: the customer says users were told to "try again later", but the trace shows the agent retried and recovered, so the right answer is "no issue found". The model believed the ticket over the trace and proposed "no retry"; `verify` found no single failed attempt to cite, and escalated. Safe, but not correct.

**v6: one second try.** The first time `verify` rejects a decision, the model gets the reasons and decides once more; the same checks apply, and a second failure is escalated. I designed it after seeing that ticket fail, so I merged it only after the held-out test, with the rule fixed in advance (at least as many right, no ticket worse, no wrong answers past the checks): 21/24 against v5's 18/24, no ticket worse. The whole difference is one ticket, right 3 times out of 3 instead of 0, so the sample is small. Over all runs, v6 got the recovered-run tickets right 21 times out of 26 and v5 once out of 6, for 13–18% more tokens. Its failure mode: in 4 of its 5 escalations, the second answer switched to "service down", which the checks rejected because that cause had no evidence. A trace with evidence for two causes could let such a switch through.

**What the held-out tickets found.** A pasted LangSmith link gave `find_trace` the organisation ID; it now takes the ID after `/trace/`. The summary counted escalations the model chose itself as wrong answers; it now counts only answers that reach the customer. And one expected answer was wrong; it was corrected from the recorded trace before any run.

**What `verify` checks, and the judge.** `verify` checks the structure of a decision: real evidence IDs; for a diagnosis, a playbook cause with all its required facts from one tool call; for "no issue found", no problem in the trace and a cited answer or tool result. It doesn't check every sentence of the reply. `reply_grounded`, an LLM judge set up in the LangSmith UI (`RUNBOOK.md`, step 9), does: it found 26 of 30 replies grounded, and of its 4 rejections, 2 were right and 2 too strict. Its first version found 0 of 30, because it counted diagnoses and escalations as unsupported facts: the judge needed fixing, not the replies. Experiments started from Studio got 7/7 and 6/7 outcomes right, checked by hand, since LangSmith shows only the judge's scores for them. There the judge first misread the raw state's per-step run IDs as other conversations (2/7 grounded), until one sentence in its prompt explained them (6/7).

**Known limitation:** attempts are grouped by tool name and argument preview, because a retry repeats the same request. Two genuinely separate requests with identical arguments would count as attempts of one.

**Related LangSmith tools:** LangSmith Engine reviews an agent environment's traces, including any you flag for it, and recommends fixes to the agent; the CLI's `langsmith investigate` groups a project's failed runs by error. Triage starts from one customer's ticket, which may not name a trace, decides what to tell that customer, and judges behaviour, not just errors: a run that retried and recovered still shows 503 errors, but triage concludes the customer's conversation was fine.

The deterministic parts are covered by 19 tests, including one that runs the whole graph with LangSmith and the model replaced by scripted fakes: `.venv/bin/python -m pytest -q`.

## Design notes

- **Python measures, the model interprets, Python checks.** The triage graph is `find_trace` → `collect_evidence` → `decide` → `verify`, with `ask_customer` when there's no trace and one loop back from `verify` to `decide`. Only `decide` calls a model, with structured output. `find_trace` is a regular expression, `collect_evidence` turns the trace's runs into numbered facts, and `verify` is deterministic. Every escalation is written by Python, so a rejected answer can't reach the customer.
- **Why a model at all?** For a clean fault signature, a threshold would do. The model earns its place reading a vague ticket, deciding when to ask, and writing the reply.
- **Bounded loops.** At most one question to the customer (`interrupt()`, resumed with `Command(resume=...)`) and one second try after a rejection. On resume, a node runs again from the top, so `ask_customer` does nothing before its `interrupt()`.
- **Retries belong in the graph.** In the agent, a `RetryPolicy` on the tools node handles temporary errors (up to 3 attempts, the first included), so the model only hears about errors it can act on. The error handler returns `Command(goto="call_model")`, because a handler's update doesn't follow the node's edges (friction log, entry 1).
- **Fail closed on traces.** A fresh trace can arrive in pieces, so `fetch_runs` reads until the root run is there, every run has finished and two reads agree. If that never happens, there is no evidence, and `verify` won't accept a diagnosis or "no issue found" without it. If LangSmith can't be read at all (a wrong key, region or project, or the network), the reason becomes the evidence, and triage escalates with it instead of crashing.
- **The playbook is data.** `playbook.py` lists each cause and the evidence it needs; adding a cause doesn't touch the prompt.
- **Checkpointer.** The scripts use `InMemorySaver`; under `langgraph dev` the server brings its own, which is why `studio.py` compiles triage without one.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # add your keys
.venv/bin/python bookstore.py flaky v1
.venv/bin/python triage.py "Customers keep being told to try again later. Can you help?"   # no trace ID, so it asks for one
.venv/bin/python evaluate_agent.py v2
.venv/bin/python evaluate_triage.py "what changed"
```

**To run it, follow `RUNBOOK.md`.**

`FRICTION_LOG.md` collects what was confusing along the way.
