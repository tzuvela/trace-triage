# Friction log

Written as I go. Each entry: what I was doing, what happened, what I expected, a suggested fix.

## 1. A node's error handler doesn't follow the node's edges

**Doing:** added `error_handler=` to the `run_tools` node, so that when retries run out the model is told the tool is down.

**What happened:** the run ended right after the handler. The customer's final "answer" was my internal note: *"503 Service Unavailable... Do not call this tool again; tell the customer."*

**Expected:** the handler's update to flow on through `run_tools`' normal edge back to `call_model`.

**Fix that worked:** return `Command(update=..., goto="call_model")` from the handler.

**Suggestion:** say this in the `add_node` docstring (it currently says only "Optional node-level error handler callable for this node") and in the fault-tolerance guide, whose examples return `Command(goto=...)` but never say what a plain dict does. Or warn when a handler returns a plain dict on a node that has outgoing edges.

## 2. Querying runs: the replacement API is async, even on the sync `Client`

**Doing:** checking how to read runs for the triage stage.

**What happened:** `list_runs()` warns that it is deprecated and will be removed after 31 January 2027, and points to `client.runs.query()`. That method, and `client.traces.list_runs()` which this project uses to read one trace, must be awaited even on the normal `Client`, and return only the fields named in `selects=[...]`.

The same happened later with a trace's link. `get_run_url()` is deprecated in favour of `client.runs.get_url()`, which on the sync `Client` returns a coroutine. Called without `await`, it returns nothing useful, and the only sign is a `RuntimeWarning: coroutine ... was never awaited`. The awaited result is an object; the link is its `.url`.

**Why it matters:** every script that reads traces needs rewriting as async. `asyncio.run()` fails where an event loop is already running, such as a notebook or an `async def` node. (This project's nodes are plain functions, which the dev server runs outside its event loop, so `asyncio.run()` works there.)

**Suggestion:** a sync wrapper on `Client` would remove most of the migration pain.

## 3. A freshly finished trace comes back incomplete, with no sign that it is

**Doing:** reading a trace straight after the agent finished, with `client.traces.list_runs()`.

**What happened:** the first call returned 3 of the trace's 6 runs. The root run, the one that says the run crashed, was missing. Nothing in the response said the trace was still arriving.

**Expected:** either the full trace, or a flag such as `complete: false`.

**Workaround:** poll until the root run is present with status `success` or `error`.

**Suggestion:** a completeness flag on the response, or a documented "wait for trace" helper. Anyone building evaluations or support tooling on fresh traces will hit this.

## 4. The graph drawing shows the error handler as a disconnected node

**Doing:** drawing the v2 agent with `get_graph().draw_mermaid()`. Studio draws from the same information.

**What happened:** the handler appears as a separate node, `__error_handler__run_tools`, with no edges in or out. Its real route (`Command(goto="call_model")`) isn't drawn.

**Expected:** an edge from `run_tools` to the handler, and from the handler to wherever it can go.

**Suggestion:** draw an implicit edge from the node to its handler, and let `add_node` accept `destinations` for the handler, as it already does for nodes.

## 5. `langsmith investigate` opens with a misleading 403 hint

**Doing:** running `langsmith investigate --project bookstore-agent` with the CLI (v0.7.0) against an EU workspace.

**What happened:** the output opened with *"the API refused this request (HTTP 403) ... Either the key lacks permission for this workspace or action ... or it belongs to another region: EU keys need https://eu.api.smith.langchain.com"*. The full report followed and was correct. Only the optional "Related issues" lookup had failed, near the bottom, as `Related issues · unavailable`.

**Expected:** the hint next to the section that failed, saying which feature was refused (most likely the Issues Board isn't available on this workspace), not a top-line warning that suggests a wrong key or region.

**Suggestion:** attach the hint to the failed section, and distinguish "this feature isn't enabled" from "your key or region is wrong".

## 6. The "Introduction to LangGraph" course setup is behind its own repo, and misses EU users

**Doing:** following the setup page of LangChain Academy's "Introduction to LangGraph" course, with an EU workspace.

**What happened:** the course page differs from the course repo's README, which was updated on 24 November 2026:
- The page asks for Python "higher than 3.11 but lower than 3.14, specifically 3.11, 3.12, or 3.13", which contradicts itself; the README says "3.11, 3.12, or 3.13".
- The page links the Studio docs to the old `langchain-ai.github.io/langgraph` site and the LangSmith docs to `docs.smith.langchain.com`; the README already links to `docs.langchain.com`.
- The page says to create `.env` files "for module 1 to 6", but its loop covers modules 1 to 5.

Both the page and the README:
- set `LANGSMITH_TRACING_V2=true`. The SDK still accepts it, but the current docs only use `LANGSMITH_TRACING`, so readers meet two names for one setting.
- tell EU users to set `LANGSMITH_ENDPOINT`, then show only the US Studio link (`smith.langchain.com/studio`). An EU workspace lives on `eu.smith.langchain.com`, so EU users need `langgraph dev --studio-url https://eu.smith.langchain.com`. Neither says so, and the CLI reference lists the flag only with its US default.
- (Already reported as langchain-academy issue #180: the `.env` loop copies `.env.example`, then overwrites the file with `>`.)

**Expected:** one source of truth for setup, current docs links and variable names, and an EU line for Studio next to the EU line for tracing.

**Suggestion:** generate the course page from the repo README, use `LANGSMITH_TRACING`, and add: "On the EU instance, start Studio with `langgraph dev --studio-url https://eu.smith.langchain.com`."

## 7. Setting up evaluators in the UI: errors and defaults that don't say what's wrong

**Doing:** adding an LLM-as-a-judge evaluator and a code evaluator to the `triage-tickets` dataset in the LangSmith UI (EU, personal workspace, 6 December 2026).

**What happened:**
- **The judge's feedback key defaults to `correctness`.** The editor view shows the key as a label and lets you edit only its description; renaming it meant switching to **Advanced** and editing the JSON schema, where the key is a property name used in two places (`properties` and `required`). A judge about something else entirely would have reported under `correctness`.
- **Creating the judge failed with `Error Invalid evaluator type: "prompt"`** after its feedback schema had been edited in Advanced. A judge created earlier without that edit had saved, and adding the same JSON to it and saving worked (seen once). The message names an internal type, not what was wrong.
- **The code evaluator failed to build: `code eval prep box create: http 403`.** New code evaluators are "advanced" (beta) by default, so even a six-line function with no packages, no network and no secrets builds a sandbox first. The build was refused, with no hint why and no way to choose the older evaluator that runs without one.
- **A judge variable mapped to an output the run doesn't have becomes empty text, silently.** After the target's output was renamed, the judge's `{{reply}}` still pointed at the old key. No error or warning: the judge saw an empty reply, found "no claims to assess", and scored all 30 runs as grounded.

**Workarounds:** rename the key in the JSON schema; create the judge first, then edit its schema; score correctness from the SDK instead of a UI code evaluator; tell the judge that an empty reply is false.

**Expected:** a key named after the evaluator (or a prompt to name it) and editable in the editor view; errors that say what to change; a mapped variable that's missing from the run to fail that evaluation, not render as empty; and for a code evaluator that needs nothing the sandbox offers, either no sandbox or a fallback to the basic runtime.

**Suggestion:** default the feedback key to the evaluator's name; map internal validation errors to the field at fault; when the sandbox can't be created, say why (plan, permission, region) and offer the basic runtime.

## 8. Studio's connection error blames Brave Shields, not the site permission that was blocking it

**Doing:** opening Studio on the EU instance against `langgraph dev` (127.0.0.1:2024, running in WSL2), in Brave on Windows, 6 December 2026.

**What happened:** *"Failed to initialize Studio. Please verify if the API server is running or accessible from the browser"*, with a banner: *"Using Brave? Brave blocks access to localhost via http protocol when Brave Shields are up. Please disable Brave Shields to continue or relaunch the server with --tunnel flag."* Shields were already down. What blocked it was a site permission: Brave asks before a site may *"access other apps and services on this device"* (**Apps on device** in the site's settings). Allowing it for `eu.smith.langchain.com` and reloading fixed it. I may have dismissed or blocked that prompt earlier; either way, the error page doesn't mention it.

**Expected:** the error to name the site permission as well as Shields, and say where to allow it.

**Suggestion:** add one line to the banner: "If Shields are already off, allow this site to access apps on this device (site settings), then reload." Keep `--tunnel` as the fallback.
