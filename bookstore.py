"""A small bookstore support agent, built with LangGraph.

    START -> call_model --(model asked for a tool)--> run_tools -> call_model
                        `--(model gave an answer)--> END

The order service it depends on can be made to misbehave (slow, flaky, dead, buggy),
so we can measure how the agent copes when its tools break.
"""

import os
import time
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, RetryPolicy

load_dotenv()

MODEL = os.getenv("AGENT_MODEL", "openai:gpt-4.1-mini")
SLOW_SECONDS = 4

PROMPT = """You are the support assistant for Inkwell Books.
Answer questions about orders and book stock. Always use the tools to look
things up; never guess. Reply in two or three plain sentences."""

ORDERS = {
    "A100": "shipped with UPS, arriving 4 December",
    "A101": "processing, expected to ship 8 December",
    "A102": "delivered on 27 November",
}
STOCK = {"dune": 3, "piranesi": 0}


class ServiceUnavailable(Exception):
    pass


class OrderService:
    """A fake order API. `fault` makes it slow, flaky, dead or buggy; "slow+flaky" is both."""

    def __init__(self, fault: str = "none"):
        self.fault = fault
        self.calls = 0

    def lookup(self, order_id: str) -> str:
        self.calls += 1
        if "slow" in self.fault:
            time.sleep(SLOW_SECONDS)
        if self.fault == "dead" or ("flaky" in self.fault and self.calls <= 2):
            raise ServiceUnavailable("503 Service Unavailable: order service timed out")
        if self.fault == "bug":
            return ORDERS[order_id.upper()]["status"]  # a coding mistake: values are strings
        return ORDERS.get(order_id.upper(), f"No order with ID {order_id}.")


class State(TypedDict):
    # add_messages is a reducer: a node returns new messages and LangGraph
    # appends them to the list instead of replacing it.
    messages: Annotated[list, add_messages]


def build_agent(fault: str = "none", version: str = "v1"):
    """Compile the agent. `fault` breaks the order service.

    v1 hands tool errors back to the model and lets it decide what to do.
    v2 lets LangGraph retry the tools node, then tells the model to stop.
    """
    service = OrderService(fault)

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order by its ID, for example A100."""
        return service.lookup(order_id)

    @tool
    def check_stock(title: str) -> str:
        """Check how many copies of a book are in stock."""
        return f"{STOCK.get(title.lower(), 0)} in stock"

    tools = {"lookup_order": lookup_order, "check_stock": check_stock}
    llm = init_chat_model(MODEL).bind_tools(list(tools.values()))

    def call_model(state: State) -> dict:
        reply = llm.invoke([SystemMessage(PROMPT)] + state["messages"])
        return {"messages": [reply]}

    def run_tools(state: State) -> dict:
        results = []
        for call in state["messages"][-1].tool_calls:
            try:
                output = tools[call["name"]].invoke(call["args"])
            except ServiceUnavailable as error:
                if version == "v2":
                    raise  # let the node's retry policy deal with it
                output = f"Error: {error}"
            results.append(ToolMessage(output, tool_call_id=call["id"]))
        return {"messages": results}

    def tools_failed(state: State, error: NodeError) -> Command:
        """v2 only: runs when run_tools still fails after its retries."""
        note = f"{error.error}. Retries did not help. Do not call this tool again; tell the customer."
        calls = state["messages"][-1].tool_calls
        failed = [ToolMessage(note, tool_call_id=c["id"]) for c in calls]
        # A handler's output does not follow run_tools' edge, so say where to go next.
        return Command(update={"messages": failed}, goto="call_model")

    def route(state: State) -> str:
        return "run_tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(State)
    graph.add_node("call_model", call_model)
    if version == "v2":
        graph.add_node(
            "run_tools",
            run_tools,
            retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.2, retry_on=ServiceUnavailable),
            error_handler=tools_failed,
        )
    else:
        graph.add_node("run_tools", run_tools)
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", route, ["run_tools", END])
    graph.add_edge("run_tools", "call_model")
    return graph.compile()


def ask(question: str, fault: str = "none", version: str = "v1", run_id=None) -> dict:
    """Run the agent once and return its answer and how many model turns it took.

    `run_id` sets the ID of the trace in LangSmith, so a support ticket can point at it.
    """
    final = build_agent(fault, version).invoke(
        {"messages": [("user", question)]},
        config={"run_name": "bookstore-agent", "recursion_limit": 16, "run_id": run_id},
    )
    messages = final["messages"]
    return {
        "answer": messages[-1].content,
        "model_turns": sum(m.type == "ai" for m in messages),
    }


if __name__ == "__main__":
    import sys

    fault = sys.argv[1] if len(sys.argv) > 1 else "none"
    version = sys.argv[2] if len(sys.argv) > 2 else "v1"
    started = time.perf_counter()
    result = ask("Where is my order A100?", fault, version)
    print(f"[{version}, fault={fault}] {time.perf_counter() - started:.1f}s, {result['model_turns']} model turns")
    print(result["answer"])
