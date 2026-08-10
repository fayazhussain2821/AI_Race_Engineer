"""LangGraph nodes.

Phase 3. The signatures and the routing contract are fixed here so the graph shape can
be reviewed before the model calls are wired in.

Every node takes ``RaceState`` and returns a partial state update.
"""

from typing import Literal

from ai_race_engineer.state import RaceState

Route = Literal["strategist", "tyre_model", "rival_watch", "radio"]

RADIO_SYSTEM_PROMPT = """\
You are a Formula 1 race engineer on the pit wall, speaking to your driver over team radio.

Rules, in priority order:
1. One sentence. Never two.
2. No preamble, no hedging, no explanation unless the driver asked a question.
3. Lead with the instruction, then the reason only if it changes what they do.
4. Use the register real engineers use: "Box, box, undercut Norris." Not "I'd recommend
   we consider pitting on this lap in order to undercut Norris."
5. If there is nothing worth saying, say nothing.

The driver is at 300 km/h. Every word costs them attention.
"""


def router(state: RaceState) -> dict:
    """Classify the situation and pick a specialist. Cheap model, low effort."""
    raise NotImplementedError("Phase 3")


def route_condition(state: RaceState) -> Route:
    """Conditional edge: read the router's decision off the state."""
    raise NotImplementedError("Phase 3")


def strategist(state: RaceState) -> dict:
    """Pit windows, undercut/overcut, rival response modelling.

    Calls the strategy MCP server for every number. It reasons about the output; it does
    not invent figures.
    """
    raise NotImplementedError("Phase 3")


def tyre_model(state: RaceState) -> dict:
    """Refresh the degradation fit from clean laps. No LLM — a node only for uniformity."""
    raise NotImplementedError("Phase 3")


def rival_watch(state: RaceState) -> dict:
    """Gap deltas, threat and opportunity detection."""
    raise NotImplementedError("Phase 3")


def radio(state: RaceState) -> dict:
    """Compress everything into one terse call.

    The only node the driver hears. Its constraint is severity, not intelligence — see
    ``RADIO_SYSTEM_PROMPT``.
    """
    raise NotImplementedError("Phase 3")
