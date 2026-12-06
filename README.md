# LangGraph Trace Triage

A LangGraph support agent with reproducible faults, and a LangGraph workflow that triages support tickets about it from its LangSmith traces. Both are evaluated with LangSmith experiments.

Tested with Python 3.13, `langgraph` 1.2.25, `langchain` 1.5.2, `langchain-openai` 1.8.5, `langsmith` 0.16.6, `langgraph-cli` 0.4.45 and `gpt-4.1-mini`.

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

**v5's miss.** Its misses were all one kind of ticket: the customer says users were told to "try again later", but the trace shows the agent retried and recovered, so the right answer is "no issue found". The model believed the ticket over the trace and proposed "no retry"; `verify` rejected it, because there is no single failed attempt to cite, and escalated with a packet written in Python. Safe, but not correct.

**v6's second try.** The first time `verify` rejects a decision, it sends its reasons back to the model, which decides once more from the same evidence. The second decision faces the same checks; if it fails too, Python escalates as before. Because the change was designed after seeing that ticket fail, it was merged only after the held-out test, with the rule fixed in advance: at least as many right in total, no ticket worse, no wrong answers past the checks. v6 got 21/24 against v5's 18/24, with no ticket worse; the difference was a reworded version of the same trap. Across all runs, v6 got the recovered-run tickets right in 21 of 26 runs, v5 in 1 of 6. The second try costs 13–18% more tokens.

**What the second try can't fix.** Told why its answer failed, the model sometimes switches cause instead. In 4 of v6's 5 escalations of those tickets, the second answer was "service down" (where the first was recorded, it was "no retry"), rejected in turn because not every attempt had failed. The checks caught it because the new cause had no evidence. In a trace with evidence for two causes, a switch could pass; the two held-out tickets with a slow and flaky service didn't trigger it, because the first answer was right every time.

**What the held-out tickets found.** A bug in both versions: a ticket pasting a LangSmith trace link gave `find_trace` the organisation ID, the first ID in the link, so triage found no evidence and escalated. It now takes the ID after `/trace/`, and that ticket no longer counts as unseen. The summary also counted escalations the model chose itself as "wrong answers past the checks" (3 for v5 and v6); it now counts only answers that reach the customer, which changes no development result. And one expected answer was wrong: the model had retried once by itself, so every attempt failed. It was corrected from the recorded trace before any triage run.

`verify` checks the structure of every decision: real evidence IDs; for a diagnosis, a playbook cause with all its required facts from one tool call; for "no issue found", no problem in the trace and a cited answer or successful tool result. Every escalation is written by Python. It does not check every sentence of a reply. That is the job of `reply_grounded`, an LLM judge set up in the LangSmith UI, which scores every new experiment on `triage-tickets`. It found 26 of 30 replies grounded; reading its 4 rejections by hand, 2 were right (details not in the evidence) and 2 too strict. Its first version found 0 of 30, because it counted diagnoses and escalations as unsupported facts: the judge needed fixing, not the replies. Its most frequent real catch was "the customer's LangGraph agent", a phrase from triage's own instructions leaking into replies. An experiment started from Studio, on the 7 tickets with a trace, got 7/7 and then 6/7 right; there the judge first misread the raw state's run IDs as other conversations, and one sentence in its prompt fixed that. The judge's prompt and setup are in `RUNBOOK.md`, step 9.

**Known limitation:** attempts are grouped by tool name and argument preview, because a retry repeats the same request. Two genuinely separate requests with identical arguments would count as attempts of one.

**Related LangSmith tools:** LangSmith Engine reviews an agent environment's traces, including any you flag for it, and recommends fixes to the agent; the CLI's `langsmith investigate` groups a project's failed runs by error. Triage starts from one customer's ticket, which may not name a trace, decides what to tell that customer, and judges behaviour, not just errors: a run that retried and recovered still shows 503 errors, but triage concludes the customer's conversation was fine.

The deterministic parts are covered by 18 tests, including one that runs the whole graph with LangSmith and the model replaced by scripted fakes: `.venv/bin/python -m pytest -q`.

## Design notes

- **Python measures, the model interprets, Python checks.** The triage graph is `find_trace` → `collect_evidence` → `decide` → `verify`, with `ask_customer` when there's no trace and one loop back from `verify` to `decide`. Only `decide` calls a model, with structured output. `find_trace` is a regular expression, `collect_evidence` turns the trace's runs into numbered facts, and `verify` is deterministic. Every escalation is written by Python, so a rejected answer can't reach the customer.
- **Why a model at all?** For a clean fault signature, a threshold would do. The model earns its place reading a vague ticket, deciding when to ask, and writing the reply.
- **Bounded loops.** At most one question to the customer (`interrupt()`, resumed with `Command(resume=...)`) and one second try after a rejection. On resume, a node runs again from the top, so `ask_customer` does nothing before its `interrupt()`.
- **Retries belong in the graph.** In the agent, a `RetryPolicy` on the tools node handles temporary errors (up to 3 attempts, the first included), so the model only hears about errors it can act on. The error handler returns `Command(goto="call_model")`, because a handler's update doesn't follow the node's edges (friction log, entry 1).
- **Fail closed on traces.** A fresh trace can arrive in pieces, so `fetch_runs` reads until the root run is there, every run has finished and two reads agree. If that never happens, there is no evidence, and `verify` won't accept a diagnosis or "no issue found" without it.
- **The playbook is data.** `playbook.py` lists each cause and the evidence it needs; adding a cause doesn't touch the prompt.
- **Checkpointer.** The scripts use `InMemorySaver`; under `langgraph dev` the server brings its own, which is why `studio.py` compiles triage without one.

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

**To run it, follow `RUNBOOK.md`.**

`FRICTION_LOG.md` collects what was confusing along the way.
