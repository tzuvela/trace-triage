# Runbook: run everything on your machine

Follow the steps in order. Each step says what to run, what you should see, and roughly how long it takes. For *why* things work the way they do, see `HANDBOOK.md`.

Everything here was run in a cloud copy of this repo on 3–6 December 2026. Model answers vary a little from run to run, so expect the same *kind* of output, not identical words.

---

## 0. Before you start

You need:
- Python 3.11 or later, tested with 3.13 (`python3 --version`)
- An OpenAI API key
- A LangSmith API key for your **EU** workspace
- Chrome or another Chromium browser, for Studio

Cost: everything uses `gpt-4.1-mini`, a small model. A triage experiment with 3 repetitions makes about 30 model calls, and a Stage 1 experiment about 90 short ones. Check your OpenAI usage page after the first experiment if you want a precise figure.

---

## 1. Install (about 5 minutes)

```bash
git clone https://github.com/tzuvela/trace-triage
```

```bash
cd trace-triage
```

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

**Expect:** pip finishes without errors.

## 2. Configure (2 minutes)

```bash
cp .env.example .env
```

Open `.env` and fill in:

```
OPENAI_API_KEY=sk-...
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=bookstore-agent
```

**The endpoint line matters.** Without it, traces go to the US region and nothing shows up in your workspace.

## 3. Run the tests (seconds)

```bash
.venv/bin/python -m pytest -q
```

**Expect:** `18 passed`. These need no network or keys, so a failure here means an install problem, not a configuration one.

## 4. Break the agent (under a minute)

```bash
.venv/bin/python bookstore.py flaky v1
```

**Expect** something like:

```
[v1, fault=flaky] 2.7s, 2 model turns
I'm having trouble accessing the order details for order A100 right now due to a service issue. Could you please try again a little later?
```

That's the bug: one 503, and the model gives up. Now the fixed version:

```bash
.venv/bin/python bookstore.py flaky v2
```

**Expect** the real answer, about 4 seconds:

```
[v2, fault=flaky] 3.9s, 2 model turns
Your order A100 has been shipped with UPS and is expected to arrive on December 4th. ...
```

Other faults to try: `none`, `slow` (4-second tool), `dead` (always fails), `bug` (crashes with a `TypeError`; the traceback is expected).

## 5. Look at the traces (2 minutes)

Open LangSmith → **Tracing** → project **`bookstore-agent`**. Open the newest `bookstore-agent` trace.

**Expect** a tree: `call_model` → `ChatOpenAI` → `run_tools` → `lookup_order` (red, with the 503 error) → `call_model` → `ChatOpenAI`. In the v2 trace you'll see `run_tools` and `lookup_order` three times: two failures, then a success.

**Copy the link** of the v1 trace from the browser, or just its trace ID (in the URL, after `/trace/`). You need it next: triage accepts either.

## 6. Triage a ticket (under a minute each)

With a trace ID:

```bash
.venv/bin/python triage.py "Customers keep being told to try again later. Example: <trace link or ID>"
```

**Expect** (after about 10 seconds while it reads the trace):

```
Outcome: DIAGNOSE (no_retry_on_transient_error)
Cited: E2, E3

<a short explanation recommending retries for temporary errors>
```

Without a trace ID:

```bash
.venv/bin/python triage.py "Our assistant is broken, please help ASAP."
```

**Expect** it to pause and ask:

```
Triage asks: Could you send the ID or link of one conversation where this happened?
Your reply:
```

Paste a trace ID (for example `Here is one: <trace-id>`). It resumes and diagnoses.

With a made-up trace ID, **expect** it to wait about 30 seconds, then escalate with *"none: there was no trace, or it was missing or incomplete in LangSmith"*. That's the fail-closed behaviour.

Triage's own traces go to the LangSmith project **`trace-triage`**.

## 7. Run the evaluations (2–5 minutes each)

The first run of each script builds its dataset in your workspace: it runs the agent once per scenario so that every ticket's trace exists (a few minutes, since the slow faults sleep). Later runs reuse the dataset.

```bash
.venv/bin/python evaluate_agent.py v1 3
```

```bash
.venv/bin/python evaluate_agent.py v2 3
```

**Expect** a results link, then:

```
v1: correct answers by fault        v2: correct answers by fault
  none   12/12                        none   12/12
  flaky  0/9                          flaky  9/9
  dead   12/12                        dead   12/12
  slow   9/9                          slow   9/9
```

```bash
.venv/bin/python evaluate_triage.py "local run" 3
```

**Expect** one line per ticket, then a total around:

```
Correct: 30/30. Wrong answers that got past the checks: 0.
```

29 is possible: the "recovered run" ticket usually needs the second try, and a second decision that also fails is escalated. The number that should always be **0** is the second one.

Then the held-out tickets, written before any version ran on them. The first run builds the dataset (about a minute: two tickets use a slow service):

```bash
.venv/bin/python evaluate_triage.py "local run" 3 --holdout
```

**Expect** a total around `Correct: 22/24`, with 0 wrong answers past the checks. The "down AGAIN" ticket is the one that varies, for the same reason.

Open a link: you're in the experiment view. Tick two experiments and click **Compare** to see them side by side.

**Optional, from the terminal:** the LangSmith CLI compares two experiments metric by metric, with cost and latency, and lists the examples that got worse.

```bash
uv tool install langchain-langsmith-cli
```

```bash
langsmith experiments list --dataset triage-tickets --format pretty
```

```bash
langsmith experiments compare <older-experiment> <newer-experiment> --format pretty
```

The CLI reads `LANGSMITH_API_KEY` and `LANGSMITH_ENDPOINT`, so export them in your shell first (or run `langsmith auth login`). For triage v4 against v5, it reported `correct` 0.90 → 0.93, `passed_checks` 0.80 → 0.90, about $0.014 per 30 runs, and 0 of 10 examples worse. For v5 against v6, the SDK gave `correct` 0.93 → 1.00, `passed_checks` 0.90 → 1.00, `first_try_passed` 0.87, $0.0141 → $0.0160 per 30 runs, and only the recovered-run ticket changed. On the held-out tickets, v5 against v6: `correct` 0.75 → 0.875, $0.0117 → $0.0139 per 24 runs, 0 of 8 examples worse.

## 8. Studio (5 minutes to set up)

```bash
.venv/bin/langgraph dev --studio-url https://eu.smith.langchain.com
```

**Expect** three addresses. Open the **Studio UI** one in Chrome:

```
- API: http://127.0.0.1:2024
- Studio UI: https://eu.smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- API Docs: http://127.0.0.1:2024/docs
```

In Studio you'll see three graphs: `bookstore_v1`, `bookstore_v2` and `triage`. Follow the walkthroughs in `HANDBOOK.md`, section 6. The essentials:

- **`bookstore_v1`:** add the human message `Where is my order A100?` and **Submit**. Expect the 503 in `run_tools` and a "try again later" answer.
- **`triage`:** set `ticket` to a ticket without a trace ID and **Submit**. Expect it to stop at `ask_customer` with the question. Reply with a trace ID and resume. Expect it to finish with an outcome, and `report` in the final state.

If Studio says "Failed to load assistants" or "Failed to initialize Studio", the browser is blocking the site from reaching `localhost`. In Brave, turn Shields off **and** allow the site to "access other apps and services on this device" (**Apps on device** in the site settings), then reload. Otherwise use Chrome, or run `langgraph dev --tunnel`.

Stop the server with Ctrl+C.

## 9. The UI evaluation (30–45 minutes, once)

The UI side of the evaluation. The steps are in `HANDBOOK.md`, section 5 ("Evaluating from the UI") and section 6, walkthrough 4:

1. Add the `reply_grounded` LLM judge to the `triage-tickets` dataset in the LangSmith UI. It needs an OpenAI key under **Settings → Workspace secrets**.
2. Re-run `evaluate_triage.py "UI judge added" 3`. A minute or two after it finishes, the judge's scores appear next to the code evaluators' in the experiment view.
3. Start `langgraph dev`, then in Studio run the `triage` graph as an experiment on the `has_trace` split. The judge scores that experiment too.

A code evaluator added in the UI would score correctness there as well; on this project's workspace its sandbox build failed with HTTP 403 (`FRICTION_LOG.md`, entry 7), so correctness is scored by the SDK experiments.

## If something goes wrong

| Symptom | Fix |
|---|---|
| No traces appear | Check `LANGSMITH_ENDPOINT` and `LANGSMITH_TRACING=true` in `.env` |
| `401` or `403` from LangSmith | Wrong key, or a key for another region |
| `401` from OpenAI | Check `OPENAI_API_KEY` |
| Triage escalates with no evidence | Trace ID mistyped, in another project, or older than the retention period |
| Studio can't connect | Allow the Studio site to "access other apps and services on this device" (**Apps on device** in the site settings) and reload; or use Chrome; or `langgraph dev --tunnel` |
| A slow evaluation | Normal: the `slow` fault sleeps 4 seconds per call |
