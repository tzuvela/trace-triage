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

**Why it matters:** every script that reads traces needs rewriting as async. `asyncio.run()` fails where an event loop is already running (notebooks, the Studio dev server).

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
