# Handbook: how Trace Triage works, and how to run it

This is the guide to the whole project: what each file does, how a run flows through the graphs, how the evaluations work, and how to operate everything from the terminal and from LangSmith Studio. Read it top to bottom once; after that, use the section headings as a reference.

**Contents**

1. [The project in one page](#1-the-project-in-one-page)
2. [Setup](#2-setup)
3. [Stage 1: the bookstore agent](#3-stage-1-the-bookstore-agent)
4. [Stage 2: Trace Triage](#4-stage-2-trace-triage)
5. [Evaluation in LangSmith](#5-evaluation-in-langsmith)
6. [Operating LangSmith Studio](#6-operating-langsmith-studio)
7. [Troubleshooting](#7-troubleshooting)
8. [Glossary](#8-glossary)
9. [Design decisions](#9-design-decisions)

---

## 1. The project in one page

A customer sends a vague support ticket, such as *"Customers keep being told to try again later."* Trace Triage turns it into one of four outcomes, each backed by evidence from a LangSmith trace:

| Outcome | When |
|---|---|
| **DIAGNOSE** | A cause from the playbook explains the problem, and the cited evidence proves it. |
| **NO_ISSUE_FOUND** | The trace doesn't show the problem the customer reports. |
| **ASK** | Something is missing. The graph pauses and asks the customer one question. |
| **ESCALATE** | No playbook cause fits, the evidence fails the checks, or the customer can't supply what's missing. |

To have traces where the true cause is known, the project includes a small agent that can be broken on purpose. That gives two graphs:

```mermaid
flowchart LR
    A["Stage 1: bookstore agent<br/>bookstore.py"] -- "every run is traced" --> B["LangSmith<br/>project: bookstore-agent"]
    B -- "triage reads one trace" --> C["Stage 2: Trace Triage<br/>triage.py"]
    A -. "evaluated by" .-> E["LangSmith experiments"]
    C -. "evaluated by" .-> E
```

The design principle in one line: **Python measures, the model interprets, Python checks, LangGraph orchestrates, LangSmith observes and evaluates.**

### The files

| File | Lines | What it does |
|---|---|---|
| `bookstore.py` | ~160 | Stage 1: the agent graph, the fake order service and its faults, v1 and v2 |
| `evaluate_agent.py` | ~80 | Builds the `bookstore-under-faults` dataset and runs a Stage 1 experiment |
| `triage.py` | ~325 | Stage 2: the triage graph, the evidence reader and the checks |
| `playbook.py` | ~40 | The causes triage may diagnose, and the evidence each one needs |
| `evaluate_triage.py` | ~220 | Builds the two triage datasets (development and held-out) from real traces and runs a Stage 2 experiment |
| `studio.py`, `langgraph.json` | ~25 | What `langgraph dev` serves to LangSmith Studio |
| `FRICTION_LOG.md` | | What was confusing, with suggestions for the LangChain team |
| `RUNBOOK.md` | | Every command to run, in order, with the output to expect |

---

## 2. Setup

You need Python 3.11 or later, an OpenAI API key and a LangSmith API key for your EU workspace.

```bash
git clone https://github.com/tzuvela/trace-triage
cd trace-triage
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env`:

```
OPENAI_API_KEY=sk-...
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=bookstore-agent
```

`LANGSMITH_ENDPOINT` matters: your workspace is in the EU region. Without it, traces go to the US endpoint and nothing appears in your workspace.

Check it works:

```bash
.venv/bin/python bookstore.py flaky v1
```

You should see the run time, the number of model turns, and an answer saying the order service is unavailable.

**Changing the model.** Both graphs use `init_chat_model`, so the model is one setting. Set `AGENT_MODEL` and `TRIAGE_MODEL` in `.env`, for example `anthropic:claude-haiku-5-5` (that needs `langchain-anthropic` and an `ANTHROPIC_API_KEY`). The default is `openai:gpt-4.1-mini`, which every result in this repo used.

---

## 3. Stage 1: the bookstore agent

`bookstore.py` is a support assistant for a made-up bookstore. It answers questions about orders and stock with two tools.

### The graph

```mermaid
flowchart LR
    S([START]) --> M[call_model]
    M -- "model asked for a tool" --> T[run_tools]
    T --> M
    M -- "model gave an answer" --> E([END])
    T -. "v2: still failing after 3 tries" .-> H[tools_failed<br/>error handler]
    H -. "Command(goto=call_model)" .-> M
```

### State

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
```

The whole state is the message list. `add_messages` is a **reducer**: when a node returns `{"messages": [new_message]}`, LangGraph appends it instead of replacing the list. Without the reducer, each node would overwrite the conversation.

### Nodes and edges

- **`call_model`** sends the system prompt plus all messages to the model, which has the two tools bound. It returns the model's reply.
- **`run_tools`** runs every tool call in the last reply and returns one `ToolMessage` per call.
- **`route`** is the conditional edge after `call_model`. If the reply contains tool calls, go to `run_tools`; otherwise `END`.
- `run_tools` always goes back to `call_model`, which makes the loop.
- `recursion_limit: 16` in `ask()` is a safety net, so a broken tool can't loop forever.

### The fake order service and its faults

`OrderService` stands in for a real API. `build_agent(fault, version)` creates a new one for every run, so a flaky service's failure count starts at zero each time.

| Fault | What `lookup_order` does |
|---|---|
| `none` | Answers normally |
| `slow` | Sleeps 4 seconds, then answers |
| `flaky` | Fails twice with `503 Service Unavailable`, then answers |
| `dead` | Always fails with 503 |
| `bug` | Crashes with a `TypeError`, a coding mistake |
| `slow+flaky` | Both at once: every call sleeps 4 seconds, and the first two fail (used by the held-out tickets) |

### v1 against v2: the fix the evaluation found

- **v1:** a tool error is caught in `run_tools` and handed to the model as text: `"Error: 503 ..."`. The model decides what to do.
- **v2:** the error is re-raised. The node has a `RetryPolicy(max_attempts=3, retry_on=ServiceUnavailable)`, so LangGraph re-runs `run_tools` itself: up to 3 attempts in all, the first and 2 retries (`max_attempts` counts the first). If all fail, the `error_handler` (`tools_failed`) adds a note for the model and returns `Command(goto="call_model")`.

Why the `goto`: an error handler's output does **not** follow the node's normal edge. Without the `goto`, the graph ended and the internal note became the customer's answer (friction log, entry 1).

The split matches LangGraph's fault-tolerance guide: a retry policy for temporary errors, and an error handler that updates state and routes on with `Command` once retries are exhausted.

### Running it

```bash
.venv/bin/python bookstore.py flaky v1    # fault, then version
.venv/bin/python bookstore.py flaky v2
```

`ask(question, fault, version, run_id=...)` is what the evaluation scripts call. Passing a `run_id` sets the ID of the trace in LangSmith, so a support ticket can point at an exact trace.

---

## 4. Stage 2: Trace Triage

`triage.py` takes a ticket and ends in one of the four outcomes.

### The graph

```mermaid
flowchart LR
    S([START]) --> F[find_trace]
    F -- "trace ID found" --> C[collect_evidence]
    F -- "no ID, not asked yet" --> A[ask_customer<br/>interrupt]
    F -- "no ID after asking" --> D
    C --> D[decide<br/>model call]
    D -- "ASK, first time" --> A
    D -- "any other outcome" --> V[verify]
    A --> F
    V -- "first rejection: decide again, once" --> D
    V -- "accepted, or escalated" --> E([END])
```

Only `decide` calls a model. `find_trace`, `collect_evidence` and `verify` are plain Python, and `ask_customer` pauses for a person.

### State

```python
class Triage(TypedDict, total=False):
    ticket: str              # grows with the customer's reply after a question
    trace_id: Optional[str]  # found by find_trace
    evidence: list[dict]     # numbered facts from collect_evidence
    decision: dict           # the model's structured answer
    questions_asked: int     # 0 or 1
    objections: list[str]    # why verify rejected the first decision; decide sees them once
    outcome: str             # the final outcome, after verify
    cause: Optional[str]     # set only when verify accepted a diagnosis
    verification: list[str]  # why verify rejected the decision, if it did
    report: str              # what goes out: the model's reply, or a packet written in Python
```

No field has a reducer, so each node's return value replaces that field.

### The nodes

**`find_trace`** looks for a trace ID in the ticket with a regular expression. There's no model call here: don't use an LLM for what a regex does. A pasted LangSmith link holds several IDs (organisation, project, trace, run), so the ID after `/trace/` or `trace_id=` wins; otherwise it takes the first ID. The held-out tickets found that: before, a link gave it the organisation ID.

**`collect_evidence`** reads the trace from LangSmith and turns it into numbered facts. It uses `client.traces.list_runs()`, the new query API, which is async, hence the `asyncio.run`. A fresh trace can come back incomplete (friction log, entry 3), and nothing in the response says so. So it reads until the root run is present, every run has finished, and two reads in a row return the same runs. That makes a complete trace very likely, not certain: trace reads are *eventually consistent*. If the trace never settles (about 30 seconds), it **fails closed**: no evidence is collected, and `verify` won't accept a diagnosis or "no issue" without evidence, so the ticket is escalated. `build_evidence` then produces facts like these:

| Kind | Example |
|---|---|
| `run_summary` | The run took 4.1s and ended with status 'success' after 2 model calls and 1 tool call. |
| `run_crashed` | The run crashed: TypeError("string indices must be integers") |
| `tool_result` | lookup_order(A101) returned: processing, expected to ship 8 December |
| `tool_error_transient` | lookup_order(A100) failed: 503 Service Unavailable |
| `tool_error` | Any other tool failure, such as a crash |
| `tool_slow` | lookup_order(A102) took 4.0s of the run's 6.3s. |
| `failed_once` | Tried 1 time: 1 failed. That is, no retry. |
| `failed_every_attempt` | Tried 3 times: 3 failed. |
| `recovered_after_retry` | Tried 3 times: 2 failed, 1 succeeded. |
| `final_answer` | The agent's final answer: ... |

Each fact keeps the ID of the run it came from, so every claim can be clicked through to LangSmith. Facts about a tool also carry `call`, the tool name and arguments (for example `lookup_order(A100)`), so `verify` can tell which facts belong to the same call. This grouping is a deliberate heuristic: a retry repeats the same request, so attempts with the same tool and arguments are counted together. Its limits: two genuinely separate requests with identical arguments would also be counted as one request's attempts, and a very long argument could be truncated in the preview.

**`decide`** is the only model call. It gets the rules, the playbook, the ticket and the evidence list, and must return a `Decision` (structured output). On a second try it also gets its previous decision and the checks it failed:

```python
class Decision(BaseModel):
    outcome: Literal["DIAGNOSE", "NO_ISSUE_FOUND", "ASK", "ESCALATE"]
    cause: Optional[str]       # a playbook cause, for DIAGNOSE
    evidence: list[str]        # evidence IDs, e.g. ["E2", "E3"]
    question: Optional[str]    # for ASK
    reply: str                 # to the customer, or a handover packet
```

**`ask_customer`** calls `interrupt(question)`, and the graph pauses there (see below).

**`verify`** is deterministic. `check_decision` lists problems with the model's decision:
- it cites an evidence ID that doesn't exist;
- it names a cause that isn't in the playbook;
- it diagnoses a cause without citing **every** evidence kind that cause requires, **all from the same tool call**. A 503 on one call plus a single failed attempt on another proves nothing;
- it says NO_ISSUE_FOUND while the trace shows a problem (`playbook.PROBLEM_KINDS`: a crash, a tool error, an unretried or always-failing call, a slow tool), or without citing the agent's answer or a successful tool result.

**A rejected decision gets one more try.** The first time `check_decision` finds problems, `verify` sets no outcome; it returns the problems as `objections`, and `after_verify` sends the graph back to `decide`. The model sees its previous decision and why it failed, and decides again from the same evidence. The second decision faces exactly the same checks, so every answer that goes out still passes them: the second try can change which answer is accepted, never weaken the checks. A second decision can't ask the customer (`after_decide` sends it straight to `verify`), and there is no third try.

The outcome becomes ESCALATE when the second decision fails too, when the model still wants to ASK after one question, or when the model chose ESCALATE itself. **Every escalation report is written by Python**: the failed checks of both attempts, every piece of evidence with its run ID, and the ticket. If the model chose to escalate, its notes are attached and labelled "not verified". A rejected reply and cause are kept in `decision` for the record, but never shown as the answer. Otherwise `report` is the model's reply, and `cause` is set only for an accepted diagnosis.

ASK needs no extra check: the edges allow only one question, and if the model gives no question text, `ask_customer` uses a standard one.

`verify` checks the *structure* of a decision. It doesn't check every sentence of the reply; that's what an LLM judge in the LangSmith UI is for (section 5).

### The playbook

`playbook.py` lists the causes triage may diagnose. Each says what it looks like and which evidence kinds must all be cited:

| Cause | Must cite |
|---|---|
| `no_retry_on_transient_error` | `tool_error_transient` and `failed_once` |
| `upstream_service_down` | `tool_error_transient` and `failed_every_attempt` |
| `slow_tool` | `tool_slow` |

To teach triage a new cause, add an entry here, and if needed a new evidence kind in `build_evidence`. The prompt picks it up automatically.

### Pause and resume: how `interrupt()` works

```mermaid
sequenceDiagram
    participant Caller
    participant Graph
    participant Checkpointer
    Caller->>Graph: invoke({"ticket": ...}, thread_id)
    Graph->>Graph: find_trace finds no ID
    Graph->>Checkpointer: save state at ask_customer
    Graph-->>Caller: result["__interrupt__"] = the question
    Caller->>Caller: show the question, get the reply
    Caller->>Graph: invoke(Command(resume=reply), same thread_id)
    Graph->>Checkpointer: load state
    Graph->>Graph: ask_customer runs again from the top; interrupt() returns the reply
    Graph-->>Caller: final state with the outcome
```

Three things to remember:

1. **It needs a checkpointer and a `thread_id`.** The checkpointer saves the paused state under that thread. The scripts use `InMemorySaver`. Under `langgraph dev` the server provides its own, which is why `studio.py` builds the graph with `checkpointer=False`.
2. **The node runs again from the top on resume.** Anything before `interrupt()` happens twice, so `ask_customer` does nothing before it. This is also the mechanism behind a classic real bug: an agent that issues a refund before asking for approval refunds twice.
3. **It asks at most once.** `after_decide` only routes ASK to `ask_customer` when no question has been asked yet; after that, `verify` turns a second ASK into ESCALATE.

### Running it

```bash
.venv/bin/python triage.py "Customers keep being told to try again later. Example: <trace-id>"
.venv/bin/python triage.py "Our assistant is broken, please help ASAP."   # it will ask for a trace
```

To get a trace ID, run the agent and copy the trace's link from LangSmith (triage takes the ID after `/trace/`), or the ID alone, or get it from Studio (section 6). Triage reads traces from the project in `PATIENT_PROJECT` (`bookstore-agent`) and writes its own traces to `trace-triage`.

---

## 5. Evaluation in LangSmith

### The vocabulary

- **Dataset:** a set of **examples**, each with `inputs` and reference `outputs` (the expected answer).
- **Target:** the function being tested. It takes an example's inputs and returns outputs.
- **Evaluator:** a function that scores one run against its example. Here they are plain Python returning `True` or `False`.
- **Experiment:** one pass of a target over a dataset, with the scores. Experiments on the same dataset can be compared side by side in the LangSmith UI.

### Stage 1: `bookstore-under-faults`

14 examples: three order questions under each of four faults, plus a stock question as a control (healthy and dead).

| Evaluator | Scores |
|---|---|
| `correct` | The expected facts are in the answer. With a dead service, *no* order facts may appear (nothing invented). |
| `model_turns` | How many times the model was called |

```bash
.venv/bin/python evaluate_agent.py v1 3    # version, then repetitions (default 1)
.venv/bin/python evaluate_agent.py v2 3
```

The first run creates the dataset; later runs reuse it.

### Stage 2: `triage-tickets`

10 tickets, each about a real trace. On its first run, the script runs the bookstore agent once per scenario with a known fault, so the trace exists, then writes a ticket that points to it. The ground truth comes from the injected fault, not from triage's own code, so the evaluation isn't circular.

| Evaluator | Scores |
|---|---|
| `correct` | Right outcome, and for DIAGNOSE, the right cause |
| `asked_when_needed` | It asked the customer exactly when the ticket left something out |
| `passed_checks` | The model's final decision passed `verify`. This separates "the system was right" from "the model was right". |
| `first_try_passed` | The model's first decision passed `verify`, without a second try. Comparable to `passed_checks` in v5 and earlier, before there was a second try. |

```bash
.venv/bin/python evaluate_triage.py "what changed in this version" 3   # note, then repetitions
```

### Stage 2: `triage-tickets-holdout`

Every change to triage was made while looking at the 10 development tickets, so a change can fit them without being better. The 8 held-out tickets were written and committed before any triage version ran on them (git history shows the order), and are used only to test a change before it's merged. Same faults, plus a service that is slow and flaky at once (`fault="slow+flaky"`), a pasted LangSmith link instead of a bare trace ID, and noisier wording: a customer blaming the wrong thing, a rambling ticket, two complaints in one. Each trace was checked against its expected answer before any triage run; one label was corrected that way (see the comment in `HOLDOUT`).

```bash
.venv/bin/python evaluate_triage.py "what changed in this version" 3 --holdout
```

Once a held-out ticket has led to a fix, it no longer counts as unseen. The link ticket is one now.

The target (`run_triage`) handles the pause: if the graph returns `__interrupt__`, it resumes with the scripted customer reply stored in the example.

### Reading the results

Each run prints a link. In LangSmith: **Datasets & Experiments** → the dataset → the **Experiments** tab. Tick two experiments and click **Compare** to see them side by side, row by row. Click any row to open its full trace.

### Results so far

| Experiment | Runs | Result |
|---|---|---|
| Stage 1, v1 | 3 repetitions | 30/42: flaky 0/9, everything else correct |
| Stage 1, v2 | 3 repetitions | 42/42 |
| Triage v1 | 1 | 8/10; 2 wrong answers got past the checks |
| Triage v2 | 1 | 9/10; 1 wrong answer got past the checks |
| Triage v3 | 1 | 9/10; 0 wrong answers got past the checks |
| Triage v4 | 3 repetitions | 27/30; 0 wrong answers got past the checks |
| Triage v5 | 3 repetitions | 28/30; 0 wrong answers got past the checks |
| Triage v6 | 3 repetitions | 30/30; 0 wrong answers got past the checks |
| Triage v5, held-out | 3 repetitions | 18/24; 0 wrong answers got past the checks |
| Triage v6, held-out | 3 repetitions | 21/24; 0 wrong answers got past the checks |
| Triage v6 with the link fix (current) | 3 repetitions each | 29/30 and 30/30 development (two runs), 22/24 held-out; 0 wrong answers got past the checks |

All with `gpt-4.1-mini`. "Wrong answers that got past the checks" are wrong diagnoses or "no issue found" replies that passed `verify`; an escalation goes to a person, so it never counts. (Until the held-out run, the summary also counted escalations the model chose itself. No development result changes.)

In v5 the two development misses were the same ticket, the recovered run, and both were escalated: the right answer was "no issue found". v6 sends `verify`'s objections back to the model once. On the development set: `correct` 0.93 → 1.00, `passed_checks` 0.90 → 1.00, but `first_try_passed` 0.87: the model's first decision is no better, the second try made the difference. Because v6 was designed after seeing that ticket fail, it was merged only after the held-out test, with the rule fixed in advance: at least as many right in total, no ticket worse, no wrong answers past the checks. v5 18/24, v6 21/24, 0 of 8 tickets worse; the difference was a reworded recovered-run ticket. Across all runs, v6 got the recovered-run tickets right in 21 of 26 runs, v5 in 1 of 6. Cost: 13–18% more tokens.

The second try has a known failure: told why its answer failed, the model sometimes switches cause instead of fixing its evidence. In 4 of v6's 5 escalations of recovered-run tickets, the second answer was "service down" (where the first was recorded, it was "no retry"), rejected in turn. The checks caught it because the new cause had no evidence; a trace with evidence for two causes could let a switch through.

**Evaluators need checking too.** Repeating Stage 1 exposed a false negative: `correct` looked for the word "processing", and a correct answer saying "being processed" failed. It now matches "process". The four stored examples were updated, and LangSmith keeps the earlier dataset version.

### Tests

The deterministic parts (`build_evidence`, `check_decision`, `verify` and the routing after it) have 18 tests in `tests/test_triage.py`. They use faked runs, so they need no network or model. One runs the whole graph with LangSmith and the model replaced by scripted fakes: the first decision is rejected, and the test checks that the second prompt contains the reasons:

```bash
.venv/bin/python -m pytest -q
```

### Rebuilding the triage dataset

`triage-tickets` points at real traces in `bookstore-agent`, and LangSmith deletes traces after their retention period. On LangSmith Cloud that's 14 days for base traces and 180 days for extended ones (extended is the default tier). If the evidence comes back empty, build a **new** dataset: change `DATASET` (or `HOLDOUT_DATASET`) at the top of `evaluate_triage.py` (for example to `triage-tickets-2`) and run it again. It re-runs the agent for each scenario, checks every trace is readable, then writes the new dataset.

**Don't delete the old dataset:** deleting a dataset deletes its experiments too. Experiments on the new dataset won't be comparable with the old ones.

### Evaluating from the UI

Experiments can also be set up and scored from the LangSmith UI, not only from the SDK. The most reliable way, from the LangSmith docs on binding evaluators:

1. In LangSmith, open **Datasets & Experiments** → `triage-tickets` → the **Evaluators** tab.
2. Click **+ Evaluator** → **Create from scratch** → **LLM-as-a-Judge**.
3. Name it `reply_grounded`, and use this prompt. Note the **double** curly braces: LangSmith's default prompt format (mustache) only treats `{{name}}` as a variable. Single braces are just text, and there's then nothing to map.

   ```
   You check replies written by a support triage tool. The tool reads the trace of an AI agent's run and replies to a support ticket.

   Ticket: {{ticket}}

   Evidence from the trace:
   {{evidence}}

   Every fact in the evidence comes from the trace of the ticket's conversation. If a fact shows a run_id, that is the ID of one step inside that trace (a model call or a tool call), not a different conversation.

   Reply: {{reply}}

   A reply can contain three kinds of statement:
   1. Facts about the run: timings, statuses, errors, tool calls and their results, how many attempts, what the agent told the customer.
   2. Conclusions: a diagnosis (such as a named cause), "no issue found", or a recommendation.
   3. Actions: what happens next, such as an escalation to engineering or a question to the customer.

   Only facts about the run must be supported by the evidence. Do not mark a reply down for its conclusions or actions.
   Answer true if every fact about the run in the reply is in the evidence or follows directly from it. Answer false if the reply states a fact about the run that the evidence contradicts or does not contain, or if the reply is empty. In your reasoning, quote each unsupported fact.
   ```

4. Map the variables: click each one in the prompt and choose its source from the dropdown. `ticket` → the **input** `ticket`; `evidence` → the **output** `evidence`; `reply` → the **output** `report` (the message that goes out; the same key in SDK and Studio experiments, so one judge scores both). The panel shows a sample run to help; pick one from an experiment run after the `evidence` output was added, or `evidence` won't be in the list.
5. Under **Feedback Configuration**, rename the key from the default `correctness` to `reply_grounded` and choose **Boolean**. The default name would sit next to the SDK's `correct` and confuse anyone reading the experiment. The key is a property name in the **Advanced** JSON schema, in `properties` and in `required`; set its description to *"True if every fact about the run in the reply is supported by the evidence. Conclusions and actions don't count. False if the reply is empty."*
6. Save. From now on, the judge scores every new experiment on this dataset automatically.
7. Run `evaluate_triage.py "UI judge added" 3`, then compare the new experiment with the previous one in the UI. The judge's scores arrive a minute or two after the run finishes.

The judge needs a model key stored in LangSmith itself (**Settings → Workspace secrets → + Secret → OpenAI**); it can't read your `.env`.

**What the judge found, and how it was checked.** The first version asked *"Is every factual claim in the reply supported by the evidence?"* and scored **0 of 30** replies grounded. Its reasons showed why: it treated a diagnosis ("matches no_retry_on_transient_error"), an action ("escalated to engineering") and a conclusion ("no issue found") as unsupported facts. The question was wrong, not the replies. The prompt above separates facts about the run, which must be in the evidence, from conclusions and actions. With it, the judge scored **26 of 30** (`triage-6c3daf54`). All 4 rejections were read by hand: 2 were right (the reply called it a "LangGraph agent", which the evidence doesn't say, and applied the playbook's 3-second *tool* threshold to the whole run), and 2 were too strict (a causal "which led to" and "the agent gave up", both conclusions). Spot-checked acceptances were right. That is a small check, not a full one: not all 30 were read by hand. Aligning it properly means labelling more replies by hand and comparing, which is what LangSmith's Align Evals is for. Its most frequent real catch, "the customer's LangGraph agent", turned out to come from triage's own instructions (`RULES` starts "a ticket about a customer's LangGraph agent"): the judge found the prompt leaking into replies.

One more trap, in between: after the SDK output was renamed from `reply` to `report`, the judge's `{{reply}}` still pointed at the old key. Nothing failed. The judge saw an empty reply, found "no claims to assess", and scored all 30 runs as grounded (`triage-5c0e6b0a`). Hence the last rule in the prompt, and friction log entry 7.

The second UI route is Studio's **Run experiment** (section 6, walkthrough 4). What was confusing in this setup is friction log entry 7.

---

## 6. Operating LangSmith Studio

Studio is LangSmith's UI for LangGraph graphs. It draws the graph, runs it, shows the state after every node, pauses at interrupts, and lets you fork a run from any earlier step. It connects to a local server that `langgraph dev` starts.

### What `langgraph dev` serves

`langgraph.json` lists three graphs:

| Graph in Studio | What it is |
|---|---|
| `bookstore_v1` | The agent, v1. Fault defaults to `flaky`. |
| `bookstore_v2` | The agent with the retry fix. Fault defaults to `flaky`. |
| `triage` | Trace Triage |

`studio.py` builds the agent fresh for every run, so each run gets a new order service. To use a different fault, set `{"fault": "dead"}` (or `slow`, `bug`, `slow+flaky`, `none`) in the assistant's configuration in Studio.

### Start the server

```bash
.venv/bin/langgraph dev --studio-url https://eu.smith.langchain.com
```

`--studio-url` points Studio at the EU region, where your workspace is. The command prints three addresses:

```
- API: http://127.0.0.1:2024
- Studio UI: https://eu.smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- API Docs: http://127.0.0.1:2024/docs
```

Open the **Studio UI** link. If port 2024 is busy, the server picks another and the link changes, so always use the link it prints. The server reloads when you change the code. Stop it with Ctrl+C.

**Browser:** use Chrome or another Chromium browser. Safari, and Brave with Shields on, block a website from talking to `localhost`; Studio then shows "Failed to load assistants" or "Failed to initialize Studio". Brave also needs the site's permission to "access other apps and services on this device" (**Apps on device** in its site settings), even with Shields off (friction log, entry 8). The fallback is `langgraph dev --tunnel`, then **Connect to a local server** in Studio with the tunnel URL.

### Walkthrough 1: break the agent and watch it fail

1. In Studio, choose the graph **`bookstore_v1`** from the graph selector at the top.
2. In the **Input** section, add a human message: `Where is my order A100?`
3. Click **Submit**. Watch the run move through `call_model` → `run_tools` → `call_model`.
4. In the thread on the right, open `run_tools`: the tool message says `Error: 503 Service Unavailable`. Open the last `call_model`: the model told the customer to try again later.
5. Open the run in LangSmith from Studio, and **copy the trace ID** from the URL. You'll paste it into a ticket next.
6. Switch to **`bookstore_v2`** and submit the same message. `run_tools` fails twice, LangGraph retries, and the answer is correct.

### Walkthrough 2: triage a ticket, with a pause

1. Choose the graph **`triage`**.
2. In **Input**, set `ticket` to: `Customers keep being told to try again later. Can you help?` Leave the other fields empty.
3. Click **Submit**. The run stops at `ask_customer`, and the thread shows the interrupt with its question: *"Could you send the ID or link of one conversation where this happened?"*
4. Answer in the interrupt's reply box with the trace ID from walkthrough 1, for example `Here is one: <trace-id>`, and resume. (The exact button label depends on the Studio version.)
5. The run continues: `find_trace` → `collect_evidence` → `decide` → `verify`. Open each node in the thread to see the state: the evidence list, the model's `decision`, `verification` (empty means the checks passed) and `report`, the message that goes out.

The same flow was tested through the server's API: it paused at `ask_customer` with that question, resumed with a run ID, and diagnosed `no_retry_on_transient_error`, citing the transient error and the single failed attempt.

### Walkthrough 3: time travel (optional)

Studio keeps every step of a thread. Next to a node in the thread:
- **Re-run from here** re-runs the graph from that checkpoint, as a new fork.
- **Edit node state**, then **Fork**, changes the state at that point and re-runs from there.

A good use: in a finished triage thread, edit the evidence list (delete the `failed_once` fact) and fork from `decide`. Watch `verify` reject a diagnosis that no longer has its evidence, send the reasons back to `decide`, and check the second decision the same way. It shows the checks working without changing any code.

### Walkthrough 4: run an experiment from Studio

With the **`triage`** graph open, click **Run experiment** at the top right, choose `triage-tickets` with the split **`has_trace`**, and click **Start**. Studio runs the graph on each example; evaluators bound to the dataset score the results.

Why the split: the seven tickets in `has_trace` include a trace ID. The other three need a question, and nobody answers it during an experiment, so they would stop at the pause. The extra `customer_reply` input is ignored by the graph (tested against the dev server).

A Studio experiment records the graph's final state as the run's outputs: `outcome`, `cause`, `report`, `evidence`. The SDK target uses the same names for `report` and `evidence`, so the `reply_grounded` judge scores Studio experiments too (Studio's `evidence` is a list rather than numbered lines). That difference mattered: on the first Studio experiment (`studio::triage::7b6c849a`, 7 of 7 outcomes right) the judge found only 2 of 7 replies grounded, because each fact in the raw state carries the `run_id` of its step, and the judge took the differing IDs for other conversations. The sentence about `run_id` in the prompt fixed it: on the next Studio experiment (`studio::triage::25676838`, 6 of 7 right) it found 6 of 7 grounded, and its one rejection was right. An evaluator bound to a dataset sees whatever shape each kind of experiment records.

To score correctness in the UI as well, a code evaluator can be added to the dataset (**+ Evaluator** → under **Create from scratch**, **Code Evaluator** → Python). New code evaluators created in the UI are "advanced" (beta): saving one builds a sandbox, and on this project's workspace that build failed with `code eval prep box create: http 403` (FRICTION_LOG.md). The function, for a workspace where it builds:

```python
def perform_eval(run, example):
    got, want = run["outputs"], example["outputs"]
    right = got.get("outcome") == want["outcome"]
    if right and want["outcome"] == "DIAGNOSE":
        right = got.get("cause") == want["cause"]
    return {"correct_ui": right}
```

Check the function signature against the template the evaluator form shows; the LangSmith docs use `perform_eval(run, example)` for evaluators bound to a dataset. Bound evaluators only score experiments started after they were added.

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| No traces in LangSmith | Wrong region, or tracing off | Check `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com` and `LANGSMITH_TRACING=true` |
| Triage says the trace has no runs | Trace still arriving, or it's in a different project | Wait a few seconds and retry; triage reads `bookstore-agent` |
| Studio: "Failed to load assistants" or "Failed to initialize Studio" | Browser blocks `localhost` | Allow **Apps on device** for the site (Brave), or use Chrome, or `langgraph dev --tunnel` |
| Studio: graph fails to load | Import error in your code | Read the `langgraph dev` terminal output |
| `langgraph dev` complains about a checkpointer | A graph compiled with its own checkpointer | `studio.py` must use `build_triage(checkpointer=False)` |
| Deprecation warning about `list_runs` | The old query API | Use `client.runs.query` / `client.traces.list_runs`, which are async |
| Triage finds no runs for a dataset ticket | The trace has passed the retention period | Build a new dataset (section 5); don't delete the old one |
| An evaluation run is slow | Each example calls the model, and slow faults sleep | `max_concurrency=4` is set; be patient |

---

## 8. Glossary

| Term | Meaning here |
|---|---|
| **State** | The data a graph carries between nodes, defined as a `TypedDict` |
| **Reducer** | How a state field combines a node's update with its current value; `add_messages` appends |
| **Node** | A function that takes the state and returns an update |
| **Edge** | A fixed next step: always go from A to B |
| **Conditional edge** | A function that looks at the state and picks the next node |
| **Checkpointer** | Saves the state after each step, per thread; needed for interrupts and time travel |
| **Thread** | One conversation or ticket's saved history, identified by `thread_id` |
| **`interrupt()`** | Pauses the graph and hands a value to the caller |
| **`Command(resume=...)`** | Continues a paused graph; `interrupt()` returns the resume value |
| **`Command(goto=...)`** | Returned by a node or handler to choose the next node itself |
| **`RetryPolicy`** | Tells LangGraph to re-run a node when it raises a given error |
| **Trace / run** | A trace is one execution; it is a tree of runs (graph, nodes, model calls, tool calls) |
| **Dataset / example** | Test cases with inputs and expected outputs |
| **Evaluator** | Scores one run against its example |
| **Experiment** | One pass of a target over a dataset, with scores |
| **Studio** | LangSmith's UI for running and debugging graphs, connected to `langgraph dev` |
| **Agent Server** | LangSmith's runtime that serves graphs over an HTTP API (assistants, threads, runs) with built-in persistence; `langgraph dev` runs an in-memory version for development |

---

## 9. Design decisions

**Why a conditional edge, not an `if` inside a node?**
The routing is visible in the graph, in Studio and in the traces. Each node does one job, and paths can be tested and changed separately.

**What does the checkpointer store, and what happens on restart?**
The full state after each step, per thread. `InMemorySaver` loses it on restart. In production you'd use a Postgres checkpointer or the platform's own, so a paused ticket survives a restart.

**What re-runs after `interrupt()` resumes?**
The whole node containing the interrupt, from the top. That's why `ask_customer` does nothing before `interrupt()`.

**`RetryPolicy`, or give the error to the model?**
Retry temporary errors in the graph: it's cheap, deterministic, and the model never sees noise. Give the model errors it can act on, such as an invalid order ID. The v1/v2 result shows what happens otherwise: the model gave up on a temporary error.

**Why is there an LLM at all, if Python finds the problem?**
For faults with a clean signature, a threshold would do. The model earns its place in reading a vague ticket, deciding when to ask, and writing the reply. `verify` keeps it honest.

**How does `evaluate()` link a run to an example?**
Each run of the target is recorded as a run in the experiment, tied to the dataset example it came from. Evaluators get that run's outputs and the example's reference outputs.

**How would this work on real customer traces?**
The evidence reader works on any LangGraph trace. The playbook would grow from real tickets, and the dataset would be anonymised past tickets with the resolution as ground truth. A real deployment would also need access control to customers' workspaces.

**Where does LangSmith Engine stop and this start?**
Engine reviews an agent environment's traces, including any trace you flag for it (**Flag for Engine** in the trace view), and makes recommendations, each with a diagnosis and a proposed fix to the agent. Triage starts earlier, from what a customer wrote, which may not even name a trace, and decides what to tell that customer, asking when it can't tell. They'd complement each other: an escalation could flag its trace for Engine, with triage's packet as the note.

**Why only one second try?**
It bounds the cost and the wait, and a decision that fails the checks twice usually means no playbook cause fits the evidence, which is a person's call. More tries would also give the model more chances to switch to whichever cause happens to pass (section 5).

**How do you know v6 isn't tuned to the 10 tickets?**
Partly by design, partly not. The 8 held-out tickets and the merge rule were committed before any version ran on them, and v6 beat v5 there with no ticket worse. But they are still synthetic tickets about one agent I built, so the evidence is "it generalises to reworded tickets of the same kinds", not "it works on real tickets".

**Doesn't `langsmith investigate` already do this?**
Partly, and it's worth running alongside. On the `bookstore-agent` project, `langsmith investigate` compared error rate and latency with a baseline and grouped the failed runs by error: the 503 timeouts and the `TypeError` crash, with sample traces. It works across a project, from errors. Triage works on one customer's ticket, from behaviour, and that changes the answer in three of our cases:
- **A run that retried and recovered** still shows up as 503 failures in `investigate`; triage concludes the customer's conversation was fine ("no issue found").
- **A slow tool** is not an error, so it isn't one of `investigate`'s findings (it only moves the p99 latency); triage diagnoses it from the tool's own timing.
- **A vague ticket** has no project or time window to investigate; triage asks the customer for a conversation first.

The natural next step is to use both: `investigate` to see whether a ticket's problem is widespread or new, and triage to explain the customer's own conversation.
