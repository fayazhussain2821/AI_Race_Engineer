"""Graph assembly.

    START → strategist ⇄ tools
                ⇅
              check → radio → END

The strategist loops against MCP tools until it stops asking for them. ``check`` is plain code:
it sends back an answer that was calculated on the wrong stints. Everything then goes through
``radio``, so the driver hears exactly one message per cycle no matter how much analysis happened.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from ai_race_engineer.config import is_gemini, settings
from ai_race_engineer.nodes import (
    RADIO_SYSTEM_PROMPT,
    STRATEGIST_SYSTEM_PROMPT,
    EngineerState,
    should_continue,
)
from ai_race_engineer.stint_check import missing_stints
from ai_race_engineer.usage import timed_call


def _chat_model(model: str, max_tokens: int = 4096):
    """Build a Gemini or Claude client, going by the model's name.

    Imported lazily so the data layer works without a key.
    """
    if is_gemini(model):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            # Gemini counts its thinking against this limit, so a small one cuts off the reply.
            max_output_tokens=max(max_tokens, 8192),
            max_retries=2,
            timeout=90,  # seconds; an overloaded server can otherwise hold a call for minutes
            google_api_key=settings.require_google_key(),
        )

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

        response, call = timed_call(
            strategist_llm, messages, "strategist", settings.strategist_model
        )
        return {"messages": [response], "llm_calls": [call]}

    def check(state: EngineerState) -> dict:
        """Send an answer built on the wrong stints back once, then refuse it. No LLM."""
        missing = missing_stints(state["question"], state["messages"])
        if not missing:
            return {}
        stints = " and ".join(f"stint {n}" for n in missing)
        if state.get("sent_back"):
            refusal = (
                f"The data does not support an answer: no usable calculation includes {stints}, "
                "which the question asks about.\n\nANSWER: cannot say"
            )
            return {"messages": [AIMessage(content=refusal)]}
        note = (
            f"Your calculation left out {stints}, which the question asks about. Answer again "
            "for exactly the stints asked about, in the same format. If one of them has no "
            "usable fit, the data does not support an answer."
        )
        return {"messages": [HumanMessage(content=note)], "sent_back": True}

    def after_check(state: EngineerState) -> str:
        return "strategist" if isinstance(state["messages"][-1], HumanMessage) else "radio"

    def radio(state: EngineerState) -> dict:
        """Compress the analysis into one call. The only node the driver hears."""
        # .text, not .content: with thinking on, content is a list of blocks.
        analysis = state["messages"][-1].text
        response, llm_call = timed_call(
            radio_llm,
            [
                SystemMessage(content=RADIO_SYSTEM_PROMPT),
                HumanMessage(
                    content=f"Question:\n{state['question']}\n\nStrategist's analysis:\n{analysis}"
                ),
            ],
            "radio",
            settings.radio_model,
        )
        return {"radio_call": response.text.strip(), "llm_calls": [llm_call]}

    graph = StateGraph(EngineerState)
    graph.add_node("strategist", strategist)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("check", check)
    graph.add_node("radio", radio)

    graph.add_edge(START, "strategist")
    graph.add_conditional_edges("strategist", should_continue, {"tools": "tools", "check": "check"})
    graph.add_conditional_edges(
        "check", after_check, {"strategist": "strategist", "radio": "radio"}
    )
    graph.add_edge("tools", "strategist")
    graph.add_edge("radio", END)

    return graph.compile(checkpointer=checkpointer)
