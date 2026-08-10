# AI Race Engineer

An AI race engineer for Formula 1: reads telemetry, models tyre degradation, evaluates pit
strategy, and delivers calls the way a real engineer would — short, timely, and grounded in data.

Built on [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) for orchestration
and [MCP](https://modelcontextprotocol.io/) for the tool surface, over
[FastF1](https://docs.fastf1.dev/) telemetry.

## The core design constraint

An LLM agent loop is far too slow to be a race engineer. Real calls are sub-second and mostly
reflexive. So the system is split by timescale:

```
┌── FAST LOOP (deterministic Python, no LLM) ────────────┐
│  telemetry tick → rule engine → alerts                 │
│  "box this lap", "blue flags", "P2 within DRS"         │
│  Latency budget: <100 ms                               │
└────────────────────┬───────────────────────────────────┘
                     │ writes to shared RaceState
┌────────────────────▼───────────────────────────────────┐
│  SLOW LOOP (LangGraph + LLM)                           │
│  strategy reasoning, undercut math, debriefs, Q&A      │
│  Latency budget: 2–30 s                                │
└────────────────────────────────────────────────────────┘
```

There are **zero LLM calls on the critical path**. The model supplies judgment, not reflexes.

## Graph shape

Specialist nodes behind a router, mirroring how a real pit wall divides work:

```
              ┌─→ strategist   undercut/overcut, pit windows, Monte Carlo
router ───────┼─→ tyre_model   degradation curves, compound crossover
              ├─→ rival_watch  gap deltas, threat detection
              └─→ radio        compress everything into ONE terse call
```

`radio` is the only node that speaks to the driver. Its entire job is compression: a race
engineer says *"Box, box, undercut Norris"* — not three paragraphs.

## Status

Early scaffold. See [ROADMAP.md](ROADMAP.md) for the build order and
[docs/architecture.md](docs/architecture.md) for the design in full.

## Setup

```bash
uv sync
cp .env.example .env      # add your ANTHROPIC_API_KEY
```

## Usage

```bash
uv run race-engineer --help
```

## Development

```bash
uv run pytest      # tests
uv run ruff check  # lint
```

## Data sources

| Source | Cost | Used for |
|---|---|---|
| [FastF1](https://docs.fastf1.dev/) | Free, no key | Telemetry, laps, stints (2018→) |
| [Jolpica-F1](https://github.com/jolpica/jolpica-f1) | Free, no key | Results and standings (1950→) |
| [OpenF1](https://openf1.org/) | Free historical / paid live | Real-time timing |
| [Anthropic API](https://platform.claude.com/) | Paid | The reasoning layer |

Full breakdown, including which are optional, in [docs/apis.md](docs/apis.md).

## License

MIT
