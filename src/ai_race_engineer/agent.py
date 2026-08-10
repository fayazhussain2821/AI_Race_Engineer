"""Wiring: MCP servers → LangChain tools → LangGraph → a radio call."""

import sys

from ai_race_engineer.graph import build_graph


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
) -> dict:
    """Put a question to the race engineer.

    Args:
        question: What the driver or pit wall wants to know.
        race_context: Formatted analysis from ``analysis.format_report``.
        alerts: Deterministic fast-loop alerts, already verified.
        tools: Pre-loaded tools. Loads them if omitted — pass them in when asking
            repeatedly, so the MCP servers aren't relaunched each time.

    Returns:
        ``{"radio_call": str, "analysis": str, "tool_calls": list[str]}``
    """
    from langchain_core.messages import HumanMessage

    if tools is None:
        tools = await load_tools()

    graph = build_graph(tools)
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content=question)],
            "race_context": race_context,
            "alerts": alerts or [],
            "radio_call": "",
        }
    )

    tool_calls: list[str] = []
    analysis = ""
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            tool_calls.append(call["name"])
        if getattr(message, "content", None) and not getattr(message, "tool_calls", None):
            if isinstance(message.content, str) and message.content.strip():
                analysis = message.content

    return {
        "radio_call": result.get("radio_call", ""),
        "analysis": analysis,
        "tool_calls": tool_calls,
    }
