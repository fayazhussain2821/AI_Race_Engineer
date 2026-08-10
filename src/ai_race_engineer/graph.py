"""Graph assembly.

Phase 3. Wires the specialist nodes behind a router, with every path terminating at
``radio`` — the driver hears exactly one message per cycle, whatever the analysis.
"""

from langgraph.graph import END, START, StateGraph

from ai_race_engineer import nodes
from ai_race_engineer.state import RaceState


def build_graph(checkpointer=None):
    """Assemble the race engineer graph.

    Args:
        checkpointer: LangGraph checkpointer. Persisting state between steps also gives
            replay and time-travel debugging, which the evaluation harness depends on.
    """
    graph = StateGraph(RaceState)

    graph.add_node("router", nodes.router)
    graph.add_node("strategist", nodes.strategist)
    graph.add_node("tyre_model", nodes.tyre_model)
    graph.add_node("rival_watch", nodes.rival_watch)
    graph.add_node("radio", nodes.radio)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        nodes.route_condition,
        {
            "strategist": "strategist",
            "tyre_model": "tyre_model",
            "rival_watch": "rival_watch",
            "radio": "radio",
        },
    )

    # Every specialist path funnels into radio — one call out, no matter the analysis.
    for specialist in ("strategist", "tyre_model", "rival_watch"):
        graph.add_edge(specialist, "radio")
    graph.add_edge("radio", END)

    return graph.compile(checkpointer=checkpointer)
