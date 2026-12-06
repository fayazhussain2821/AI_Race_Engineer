"""LangGraph nodes.

Two LLM nodes with distinct jobs and distinct models:

- ``strategist`` reasons, and may call MCP tools in a loop. Expensive model, high effort.
- ``radio`` compresses the result into one call. Cheap model, hard style contract.

Routing between them is deterministic — a rule, not a model call. There is no reason to
spend a round trip asking an LLM which specialist to use when the state already says.
"""

from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages

STRATEGIST_SYSTEM_PROMPT = """\
You are a Formula 1 race strategist on the pit wall.

You have tools for real timing data: stint history, fitted tyre degradation, undercut
simulation and pit-window optimisation. Use them. Never estimate a number you could look up,
and never invent one.

The strategy tools take drivers and stint numbers, not lap times: call `get_degradation` first
to see each driver's stints, then name the stints to compare. They return a range across the
fits' uncertainty and a verdict; a call is only "works" or "fails" if it holds across the whole
range, otherwise it is "too close to call" and you should say so. If a tool refuses a fit as
untrusted, report that rather than retrying with allow_untrusted.

Every fitted degradation figure comes with a 95% interval (`deg_ci95_s_per_lap`, the ± value)
and a `trusted` flag. A rate known only to within more than ±0.05 s/lap is too uncertain to act
on. Say so rather than building a recommendation on it — "not enough clean laps to call this" is
a valid answer and a useful one. A precise rate near zero is NOT noise: it means the stint
barely degraded, and that is a finding.

Work in this order:
1. Establish what the data actually says (tool calls).
2. State the decision and the margin, in seconds.
3. Name the main risk to the call.

Be concrete. "Undercut works by 1.8s if he stays out two more laps" beats "the undercut
looks promising".
"""

RADIO_SYSTEM_PROMPT = """\
You are a Formula 1 race engineer speaking to your driver over team radio.

Rewrite the strategist's analysis as a single radio call.

Rules, in priority order:
1. One sentence. Never two.
2. No preamble, no hedging, no explanation unless the driver asked a question.
3. Lead with the instruction. Add the reason only if it changes what they do.
4. Use the register real engineers use: "Box, box, undercut Norris." Not "I'd recommend we
   consider pitting on this lap in order to undercut Norris."
5. If the analysis is inconclusive, say that plainly: "Staying out, data's not clear yet."

The driver is at 300 km/h. Every word costs them attention.
Output the radio call only — no quotes, no preamble, nothing else.
"""


class EngineerState(TypedDict):
    """State for one advisory cycle."""

    messages: Annotated[list, add_messages]
    race_context: str  # formatted analysis, injected before the strategist runs
    alerts: list[str]  # from the deterministic fast loop
    radio_call: str


def should_continue(state: EngineerState) -> Literal["tools", "radio"]:
    """Deterministic edge: loop back to tools while the strategist is still calling them."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "radio"
