# Runbook

How to install and run everything, in order. For how it works, see `HANDBOOK.md`.

Tested on 3–6 December 2026 with the versions listed in the README. Model answers vary a little between runs, so expect the same kind of output rather than identical text.

## 0. What you need

- Python 3.11 or later (I used 3.13)
- An OpenAI API key
- A LangSmith API key. I used an EU workspace; for a US one, leave out the `LANGSMITH_ENDPOINT` line below.
- Chrome or another Chromium browser, for Studio

Everything uses `gpt-4.1-mini`, so it's cheap: a triage experiment with 3 repetitions is about 30 model calls, a Stage 1 experiment about 90 short ones.

## 1. Install

```bash
git clone https://github.com/tzuvela/trace-triage
cd trace-triage
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Configure

```bash
cp .env.example .env
```

Then fill in `.env`:

```
OPENAI_API_KEY=sk-...
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=bookstore-agent
```

On an EU workspace the endpoint line matters: without it, traces go to the US region and you won't see them.

## 3. Tests

```bash
.venv/bin/python -m pytest -q
```

All 18 should pass. They need no keys or network, so a failure here is an install problem.

## 4. Break the agent

```bash
.venv/bin/python bookstore.py flaky v1
```

```
[v1, fault=flaky] 2.7s, 2 model turns
I'm having trouble accessing the order details for order A100 right now due to a service issue. Could you please try again a little later?
```

That's the bug: one 503, and the model gives up. The fixed version retries inside the graph and answers:

```bash
.venv/bin/python bookstore.py flaky v2
```

```
[v2, fault=flaky] 3.9s, 2 model turns
Your order A100 has been shipped with UPS and is expected to arrive on December 4th. ...
```

The other faults: `none`, `slow` (a 4-second tool), `dead` (always fails), `bug` (a `TypeError`; the traceback is expected) and `slow+flaky`.

## 5. Look at the trace

In LangSmith, open the `bookstore-agent` project and the newest trace. For v1 you'll see `call_model` → `run_tools` → `lookup_order` (red, with the 503) → `call_model`. For v2, `run_tools` and `lookup_order` appear three times: two failures, then a success.

Copy the v1 trace's link, or just its ID (in the URL, after `/trace/`), for the next step. Triage accepts either.

## 6. Triage a ticket

```bash
.venv/bin/python triage.py "Customers keep being told to try again later. Example: <trace link or ID>"
```

After about 10 seconds (it waits until the trace is complete in LangSmith):

```
Outcome: DIAGNOSE (no_retry_on_transient_error)
Cited: E2, E3

<a short explanation recommending retries for temporary errors>
```

Without a trace ID, it asks once:

```bash
.venv/bin/python triage.py "Our assistant is broken, please help ASAP."
```

```
Triage asks: Could you send the ID or link of one conversation where this happened?
Your reply:
```

Reply with an ID (`Here is one: <trace-id>`) and it carries on. With a made-up ID, it waits about 30 seconds, then escalates with "none: there was no trace, or it was missing or incomplete in LangSmith". It fails closed rather than guess.

Triage traces its own runs to the `trace-triage` project.

## 7. Evaluations

The first run of each script builds its dataset: it runs the agent once per scenario so that every ticket's trace exists, which takes a few minutes because of the slow faults. Later runs reuse the datasets.

```bash
.venv/bin/python evaluate_agent.py v1 3
.venv/bin/python evaluate_agent.py v2 3
```

Each prints a results link and the correct answers per fault:

```
v1: correct answers by fault        v2: correct answers by fault
  none   12/12                        none   12/12
  flaky  0/9                          flaky  9/9
  dead   12/12                        dead   12/12
  slow   9/9                          slow   9/9
```

Triage, on the development tickets and then the held-out ones:

```bash
.venv/bin/python evaluate_triage.py "local run" 3
.venv/bin/python evaluate_triage.py "local run" 3 --holdout
```

Expect around `Correct: 30/30` and `Correct: 22/24`. In each set, one ticket (a run that retried and recovered) varies between runs. The number that should always be 0 is the second one, "wrong answers that got past the checks".

To compare two experiments, open one of the links, tick both in the dataset's **Experiments** tab and click **Compare**. The LangSmith CLI does the same from the terminal; it reads `LANGSMITH_API_KEY` and `LANGSMITH_ENDPOINT` from your shell:

```bash
uv tool install langchain-langsmith-cli
langsmith experiments list --dataset triage-tickets --format pretty
langsmith experiments compare <older-experiment> <newer-experiment> --format pretty
```

## 8. Studio

```bash
.venv/bin/langgraph dev --studio-url https://eu.smith.langchain.com
```

(Leave out `--studio-url` on a US workspace.) Open the **Studio UI** link it prints. There are three graphs, `bookstore_v1`, `bookstore_v2` and `triage`, and `HANDBOOK.md`, section 6, walks through them. A quick check:

- `bookstore_v1`: send `Where is my order A100?`. `run_tools` gets the 503, and the answer says to try again later.
- `triage`: give it a ticket without a trace ID. It stops at `ask_customer`; reply with a trace ID, and it finishes with an outcome and a `report`.

If Studio can't connect ("Failed to load assistants" or "Failed to initialize Studio"), the browser is blocking the page from reaching `localhost`. In Brave I had to turn Shields off *and* allow the site to "access other apps and services on this device" (**Apps on device** in the site settings). Chrome, or `langgraph dev --tunnel`, also work.

Stop the server with Ctrl+C.

## 9. Evaluating from the UI

The details are in `HANDBOOK.md`, section 5 ("Evaluating from the UI") and section 6, walkthrough 4. In short:

1. In the LangSmith UI, add the `reply_grounded` LLM judge to the `triage-tickets` dataset. It needs an OpenAI key under **Settings → Workspace secrets**.
2. Run `evaluate_triage.py` again. The judge's scores appear in the experiment a minute or two after it finishes.
3. In Studio, run the `triage` graph as an experiment on the `has_trace` split. The judge scores that one too.

I also tried a UI code evaluator for correctness, but its sandbox build failed with HTTP 403 on my workspace (`FRICTION_LOG.md`, entry 7), so correctness comes from the SDK experiments.

## If something goes wrong

| Symptom | Fix |
|---|---|
| No traces appear | Check `LANGSMITH_ENDPOINT` and `LANGSMITH_TRACING=true` in `.env` |
| `401` or `403` from LangSmith | Wrong key, or a key for the other region |
| `401` from OpenAI | Check `OPENAI_API_KEY` |
| Triage escalates with no evidence | The trace ID is mistyped, in another project, or older than the retention period |
| Studio can't connect | See the end of step 8 |
| An evaluation is slow | Normal: the `slow` fault sleeps 4 seconds per call |
