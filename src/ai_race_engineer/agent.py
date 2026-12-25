"""Wiring: MCP servers → LangChain tools → LangGraph → a radio call."""

import sys
import time

from ai_race_engineer.graph import build_graph
from ai_race_engineer.usage import total_cost


def mcp_server_config() -> dict:
    """Launch config for both MCP servers over stdio.

    ``sys.executable`` rather than "python" so this works inside a uv venv, a Kaggle
    kernel, or a bare virtualenv without further thought.
    """
    return {
        "f1_data": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "ai_race_engineer.mcp_servers.f1_data"],
        },
        "strategy": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "ai_race_engineer.mcp_servers.strategy"],
        },
    }


async def load_tools() -> list:
    """Connect to both MCP servers and return their tools as LangChain tools."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(mcp_server_config())
    return await client.get_tools()


async def ask(
    question: str,
    race_context: str = "",
    alerts: list[str] | None = None,
    tools: list | None = None,
    answer_format: str = "",
) -> dict:
    """Put a question to the race engineer.

    Args:
        question: What the driver or pit wall wants to know.
        race_context: Formatted analysis from ``analysis.format_report``.
        alerts: Deterministic fast-loop alerts, already verified.
        tools: Pre-loaded tools. Loads them if omitted — pass them in when asking
            repeatedly, so the MCP servers aren't relaunched each time.
        answer_format: Extra instruction on how to end the analysis. Only the strategist
            sees it; the evaluation uses it to make answers easy to score.

    Returns:
        ``radio_call`` and ``analysis`` (text), ``tool_calls`` (names, in order),
        ``tool_trace`` (name, args and result of each call), ``llm_calls`` (see ``usage.py``),
        ``seconds`` for the whole answer, and ``cost_usd``.
    """
    from langchain_core.messages import HumanMessage, ToolMessage

    if tools is None:
        tools = await load_tools()

    graph = build_graph(tools)
    start = time.perf_counter()
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content=f"{question}\n\n{answer_format}".strip())],
            "question": question,
            "race_context": race_context,
            "alerts": alerts or [],
            "radio_call": "",
            "sent_back": False,
            "llm_calls": [],
        }
    )
    seconds = time.perf_counter() - start

    results = {m.tool_call_id: m.text for m in result["messages"] if isinstance(m, ToolMessage)}
    trace = [
        {"name": call["name"], "args": call["args"], "result": results.get(call["id"], "")}
        for message in result["messages"]
        for call in getattr(message, "tool_calls", None) or []
    ]

    return {
        "radio_call": result["radio_call"],
        "analysis": result["messages"][-1].text,
        "tool_calls": [t["name"] for t in trace],
        "tool_trace": trace,
        "llm_calls": result["llm_calls"],
        "sent_back": result["sent_back"],
        "seconds": round(seconds, 2),
        "cost_usd": total_cost(result["llm_calls"]),
    }
