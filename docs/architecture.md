# Architecture

## Why the system is split in two

A race engineer's job spans two wildly different timescales:

- *"Box, box"* — must land within a second, is mostly reflexive, and is wrong if it's late.
- *"Do we cover Norris or extend and take the undercut on Piastri?"* — deserves real thought.

An LLM agent loop cannot do the first. So the system doesn't ask it to.

```
telemetry ──▶ FAST LOOP ──▶ alerts ──▶ driver
   │         (pure Python)
   │              │
   │              ▼
   └────────▶ RaceState ◀──── SLOW LOOP (LangGraph + LLM)
                              strategy, debrief, Q&A
```

`RaceState` is the shared blackboard. The fast loop writes to it every tick; the slow loop reads
it, reasons, and writes recommendations back. Neither blocks the other.

## Fast loop

Deterministic Python. No model calls, no network, no allocation in the hot path.

Responsibilities:
- Threshold alerts (fuel delta, tyre temp/pressure windows, brake wear)
- Gap tracking and DRS-range detection
- Flag and race-control message handling
- Pit-window arithmetic once the slow loop has set a target lap

Anything with a fixed correct answer belongs here. If it can be a rule, it should not be a
prompt.

## Slow loop (LangGraph)

### State

```python
class RaceState(TypedDict):
    session: SessionMeta  # circuit, total laps, session type
    lap: int
    stint: StintState  # compound, age, degradation estimate
    fuel: FuelState
    gaps: dict[str, float]  # driver code → gap in seconds
    weather: WeatherState
    flags: list[RaceControlMsg]
    hypotheses: list[Strategy]  # candidate plans, scored
    messages: Annotated[list, add_messages]
```

One TypedDict flows through every node. A checkpointer persists it between steps, which also
gives replay and time-travel debugging for free.

### Nodes

| Node | Model | Responsibility |
|---|---|---|
| `router` | haiku | Classify the incoming situation, dispatch to specialists |
| `strategist` | opus | Pit windows, undercut/overcut, rival response modelling |
| `tyre_model` | — | Calls the strategy MCP server; no LLM, wrapped as a node for graph uniformity |
| `rival_watch` | haiku | Gap deltas, threat and opportunity detection |
| `radio` | haiku | Compress everything into **one** terse call |

`radio` deserves emphasis. Every other node produces analysis; `radio` is the only one the
driver hears, and its constraint is severe: one sentence, no hedging, no preamble. It gets its
own cheap model and a hard style contract. Real engineers say *"Box, box, undercut Norris"* —
if the output reads like a paragraph, the node has failed regardless of how good the analysis was.

## MCP boundary

MCP carries the **query** surface. It does **not** carry the telemetry stream — MCP is
request/response, and pushing 3.7 Hz telemetry through it would be an abuse of the protocol and
a latency disaster. The fast loop reads telemetry directly.

| Server | Tools | LLM involved? |
|---|---|---|
| `f1-data` | `get_session`, `get_laps`, `get_telemetry`, `get_stints`, `compare_drivers` | No |
| `strategy` | `simulate_pit_window`, `simulate_undercut`, `tyre_crossover` — all take drivers and stint numbers and look the fits up themselves; the LLM never types a lap time in | No |
| `regs` | `check_penalty`, `pit_rules`, `tyre_allocation` | No |

Why MCP rather than plain LangChain tools? Three concrete payoffs:

1. The servers run standalone in any MCP client, which makes debugging the tool layer
   independent of debugging the graph.
2. They're testable in isolation — the strategy server has no LLM in it at all, so it can be
   unit-tested against known races.
3. Swapping `f1-data` for an `iracing-data` server later (Phase 7) requires no graph changes.

Without those, MCP would just be indirection. With them, it's the right boundary.

## Where accuracy actually comes from

Not from the model. From three unglamorous things:

1. **Lap-time cleaning.** Safety car, VSC, in/out laps, and traffic-affected laps must be
   excluded before any degradation fit. Skip this and the tyre model fits noise.
2. **Fuel correction.** Lap times drop ~0.03 s/lap/kg as fuel burns off. Uncorrected, that
   masks degradation entirely and the model concludes tyres get *faster*.
3. **Pit-loss calibration.** Per circuit, and it moves with pit lane speed limits and layout.

Get these three right and a linear fit produces useful strategy. Get them wrong and no amount
of model capability rescues it.
