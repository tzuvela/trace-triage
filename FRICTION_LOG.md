# Friction log

Written as I go. Each entry: what I was doing, what happened, what I expected, a suggested fix.

## 1. A node's error handler doesn't follow the node's edges

**Doing:** added `error_handler=` to the `run_tools` node, so that when retries run out the model is told the tool is down.

**What happened:** the run ended right after the handler. The customer's final "answer" was my internal note: *"503 Service Unavailable... Do not call this tool again; tell the customer."*

**Expected:** the handler's update to flow on through `run_tools`' normal edge back to `call_model`.

**Fix that worked:** return `Command(update=..., goto="call_model")` from the handler.

**Suggestion:** say this in the `add_node` docstring (it currently says only "Optional node-level error handler callable for this node"), or warn when a handler returns a plain dict on a node that has outgoing edges.

## 2. Querying runs: the replacement API is async, even on the sync `Client`

**Doing:** checking how to read runs for the triage stage.

**What happened:** `list_runs()` warns that it is deprecated and will be removed after 31 January 2027. Its replacement, `client.runs.query()`, must be awaited even on the normal `Client`, and returns only the fields named in `selects=[...]`.

**Why it matters:** every script that reads traces needs rewriting as async. `asyncio.run()` fails where an event loop is already running (notebooks, the Studio dev server).

**Suggestion:** a sync wrapper on `Client` would remove most of the migration pain.
