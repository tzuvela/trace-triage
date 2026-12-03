"""The graphs that `langgraph dev` serves to LangSmith Studio (see langgraph.json)."""

from langchain_core.runnables import RunnableConfig

from bookstore import build_agent
from triage import build_triage


def _agent(config: RunnableConfig, version: str):
    # Built fresh for every run, so each run gets a new order service.
    fault = config.get("configurable", {}).get("fault", "flaky")
    return build_agent(fault, version)


def bookstore_v1(config: RunnableConfig):
    """Tool errors go back to the model. Fault defaults to "flaky"."""
    return _agent(config, "v1")


def bookstore_v2(config: RunnableConfig):
    """LangGraph retries the tools node. Fault defaults to "flaky"."""
    return _agent(config, "v2")


triage = build_triage(checkpointer=False)  # the server brings its own checkpointer
