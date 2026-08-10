"""Graph assembly.

    START → strategist ⇄ tools → radio → END

The strategist loops against MCP tools until it stops asking for them; everything then
funnels through ``radio``, so the driver hears exactly one message per cycle no matter
how much analysis happened.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from ai_race_engineer.config import settings
from ai_race_engineer.nodes import (
    RADIO_SYSTEM_PROMPT,
    STRATEGIST_SYSTEM_PROMPT,
    EngineerState,
    should_continue,
)


def _chat_model(model: str, max_tokens: int = 4096):
    """Build a Claude client. Imported lazily so the data layer works without a key."""
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=model,
        max_tokens=max_tokens,
        api_key=settings.require_anthropic_key(),
    )


def build_graph(tools: list, checkpointer=None):
    """Assemble the race engineer graph.

    Args:
        tools: LangChain tools, normally loaded from the MCP servers via
            ``langchain_mcp_adapters``.
        checkpointer: Optional LangGraph checkpointer. Persisting state also gives replay
            and time-travel debugging, which the evaluation harness will need.
    """
    strategist_llm = _chat_model(settings.strategist_model).bind_tools(tools)
    radio_llm = _chat_model(settings.radio_model, max_tokens=256)

    def strategist(state: EngineerState) -> dict:
        """Reason about the race. May call tools; loops until it stops."""
        messages = state["messages"]

        # Inject the race picture once, ahead of the conversation.
        if not any(isinstance(m, SystemMessage) for m in messages):
            context = state.get("race_context", "")
            alerts = state.get("alerts") or []
            alert_block = (
                "\n\nFast-loop alerts (deterministic, already verified):\n"
                + "\n".join(f"- {a}" for a in alerts)
                if alerts
                else ""
            )
            messages = [
                SystemMessage(
                    content=f"{STRATEGIST_SYSTEM_PROMPT}\n\n"
                    f"Current race picture:\n{context}{alert_block}"
                ),
                *messages,
            ]

        return {"messages": [strategist_llm.invoke(messages)]}

    def radio(state: EngineerState) -> dict:
        """Compress the analysis into one call. The only node the driver hears."""
        analysis = state["messages"][-1].content
        response = radio_llm.invoke(
            [
                SystemMessage(content=RADIO_SYSTEM_PROMPT),
                HumanMessage(content=f"Strategist's analysis:\n\n{analysis}"),
            ]
        )
        call = response.content if isinstance(response.content, str) else str(response.content)
        return {"radio_call": call.strip()}

    graph = StateGraph(EngineerState)
    graph.add_node("strategist", strategist)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("radio", radio)

    graph.add_edge(START, "strategist")
    graph.add_conditional_edges("strategist", should_continue, {"tools": "tools", "radio": "radio"})
    graph.add_edge("tools", "strategist")
    graph.add_edge("radio", END)

    return graph.compile(checkpointer=checkpointer)
