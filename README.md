# AI Race Engineer

An AI race engineer for Formula 1: reads telemetry, models tyre degradation, evaluates pit
strategy, and delivers calls the way a real engineer would - short, timely, and grounded in data.

Built on [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) for orchestration
and [MCP](https://modelcontextprotocol.io/) for the tool surface, over
[FastF1](https://docs.fastf1.dev/) telemetry.

![Verstappen's fuel-corrected pace across four stints at the 2024 Austrian GP, with fitted degradation lines](plots/2024_Austria_VER.png)

Every point is a real, cleaned, fuel-corrected lap. Every line is the model fitted to it, and
every degradation rate comes with a 95% confidence interval.

Three things are worth noticing:

- **The HARD line is shallower than the opening MEDIUM line** (+0.100 ±0.015 vs +0.135 ±0.010
  s/lap, intervals not overlapping). That ordering is nowhere in the code - it falls out of the
  fit, and it's the evidence the lap cleaning and fuel correction are working.
- **The gaps between stints** are the pit stops, plus every lap thrown out as unrepresentative:
  safety car, in-laps, out-laps, timing glitches. 8 of VER's 71 laps didn't survive.
- **The dashed red line slopes downward**, which is physically nonsense - tyres don't get faster
  as they age. That's a 5-lap end-of-race stint, and its interval is ±1.5 s/lap: the data is
  consistent with almost anything. The system flags it as a weak fit rather than reporting it as
  a finding. Knowing when the data can't support an answer is the hard half of this problem.

### The same result on an independent sample

Norris, same race, fitted separately:

![Norris's fuel-corrected pace across three stints at the 2024 Austrian GP, with fitted degradation lines](plots/2024_Austria_NOR.png)

| s/lap, ±95% interval | MEDIUM (stint 1) | HARD | MEDIUM (stint 3) |
|---|---|---|---|
| **Verstappen** | +0.135 ±0.010 | **+0.100 ±0.015** | +0.199 ±0.103 ⚠ |
| **Norris** | +0.112 ±0.022 | **+0.092 ±0.011** | +0.233 ±0.111 ⚠ |

Two different cars, two different drivers, fitted independently - and both put the HARD below
the MEDIUM by a similar margin. For Verstappen the intervals do not overlap. For Norris they do,
so his fit on its own does not establish the ordering; it agrees in direction, which is
supporting evidence rather than a second proof.

Norris retired after his lap-64 collision with Verstappen. An earlier version of the fuel model
burned each car's fuel over its *own* laps, so it had Norris running dry by lap 64 instead of
lap 71 and over-corrected every lap he did complete. Burning fuel over the scheduled race
distance moved his figures by about 0.005 s/lap; the table above uses the corrected model.

The third stint is where the intervals earn their keep. Both drivers appear to degrade faster
on their second MEDIUM set, which would fit a hotter track and older tyres late on. But those
are 13-lap stints with intervals of about ±0.10 s/lap: the data cannot tell "roughly double"
from "about the same". Under the previous R²-based rule both fits were reported as trusted, and
an earlier version of this README claimed the doubling as a finding. It isn't one.

Generate either for any race since 2018:

```bash
race-engineer plot --year 2024 --circuit Austria --driver VER
```

## Separating fuel burn from tyre wear

Both make lap times change over a stint, and getting this wrong invalidates everything
downstream. A car sheds ~100 kg of fuel across a race and gets quicker as it does; fit raw lap
times and the model concludes tyres get *faster* with age, because fuel burn outruns tyre wear.

The obvious fix - subtract a fuel correction - just relocates the problem. **How much** per kg
is circuit-specific: it scales with how much of the lap is spent accelerating, so a twisty
circuit is far more mass-sensitive than a flat-out one. One global constant is the crudest
possible assumption, and at a low-degradation circuit it can swamp the signal entirely.

### Why you can't just regress it out

Within a single stint, fuel load and tyre age are **both linear in lap number**. They are
perfectly collinear. No regression separates them.

What breaks the tie is the pit stop: **tyre age resets to zero, fuel does not.** So if a
compound runs at two different points in the race, the pace difference at equal tyre age is
attributable to fuel. That makes this identifiable:

```
lap_time = base[compound] + deg[compound] · tyre_age + k · fuel_kg
```

One intercept and one slope per compound, plus a single shared `k`. The compound intercepts
absorb pace differences, the slopes absorb degradation, and `k` is identified purely by the
resets. (Same structure as the state-space treatment in
[arXiv:2512.00640](https://arxiv.org/abs/2512.00640), reduced to ordinary least squares.)

```bash
race-engineer analyse --year 2024 --circuit Monza --drivers NOR LEC --fit-fuel
```
```
NOR: fuel effect 0.027 s/lap/kg (fitted, R²=0.75)
LEC: fuel effect 0.030 s/lap/kg (default - design is rank-deficient)
```

Leclerc's fallback is the estimator working, not failing. He ran MEDIUM then HARD, one stint
each - no compound repeats, so nothing separates fuel from wear. It refuses rather than
returning a confident wrong number.

### What this does and doesn't settle

An earlier version of this README concluded that Monza is a genuinely low-degradation circuit:
its fits came out nearly flat and were flagged weak, and fitting the fuel coefficient did not
change that. Confidence intervals undo most of that conclusion:

```
$ race-engineer analyse --year 2024 --circuit Monza --drivers NOR LEC

NOR  Stint 1 MEDIUM  laps  1-14  deg +0.021 ±0.064 s/lap  ⚠ weak fit
     Stint 2 HARD    laps 15-32  deg +0.008 ±0.071 s/lap  ⚠ weak fit
     Stint 3 HARD    laps 33-53  deg +0.006 ±0.049 s/lap
LEC  Stint 1 MEDIUM  laps  1-15  deg +0.082 ±0.072 s/lap  ⚠ weak fit
     Stint 2 HARD    laps 16-53  deg +0.054 ±0.007 s/lap
```

Norris's stints are not *precisely flat*, they are *imprecise*: an interval of ±0.07 s/lap
cannot tell zero degradation from a normal 0.07. Leclerc's 38-lap HARD stint, the one long
clean run in the data, degrades at a clearly non-zero +0.054 s/lap. So the honest statement is
narrower: Monza lap times are noisy enough that short stints say little, and the one stint long
enough to measure shows ordinary degradation.

### It's opt-in, for a stated reason

The estimator assumes **one degradation slope per compound**. Austria may violate that: the two
MEDIUM stints fit at +0.135 and +0.199 s/lap. The second is too uncertain (±0.10) to prove they
differ, but if they do, for instance from track evolution, the shared slope biases the fit low. It's a real improvement in principle and not yet reliable enough to be the default, so
it sits behind `--fit-fuel` until the per-stint case is handled.

## The core design constraint

An LLM agent loop is far too slow to be a race engineer. Real calls are sub-second and mostly
reflexive. So the system is split by timescale:

```
┌── FAST LOOP (deterministic Python, no LLM) ────────────┐
│  telemetry tick → rule engine → alerts                 │
│  "safety car", "blue flags", "P2 within DRS"           │
│  Latency budget: <100 ms                               │
└────────────────────┬───────────────────────────────────┘
                     │ writes to shared RaceState
┌────────────────────▼───────────────────────────────────┐
│  SLOW LOOP (LangGraph + LLM)                           │
│  strategy reasoning, undercut math, debriefs, Q&A      │
│  Latency budget: 2-30 s                                │
└────────────────────────────────────────────────────────┘
```

There are **zero LLM calls on the critical path**. The model supplies judgment, not reflexes.

## Graph shape

```
START → strategist ⇄ tools → radio → END
```

`strategist` loops against 7 MCP tools until it stops asking for them, then everything funnels
through `radio` - so the driver hears exactly one message per cycle, however much analysis
happened. `radio` is the only node that speaks to the driver, and its entire job is compression:
a race engineer says *"Box, box, undercut Norris"*, not three paragraphs.

Routing between the two is a plain function, not a model call. It's decidable from state, so the
round trip bought nothing. The original design had an LLM router picking between four
specialists; dropping it removed a failure mode and a few hundred milliseconds.

## It works on real races

```
$ race-engineer analyse --year 2024 --circuit Austria --drivers VER NOR

2024 Austrian Grand Prix - Race, 71 laps

VER: 63 clean laps (8 dropped as unrepresentative)
  Stint 1 MEDIUM    laps  1-23  deg +0.135 ±0.010 s/lap  base 66.34s  R²=0.98
  Stint 2 HARD      laps 24-51  deg +0.100 ±0.015 s/lap  base 67.09s  R²=0.89
  Stint 3 MEDIUM    laps 52-64  deg +0.199 ±0.103 s/lap  base 66.82s  R²=0.68  ⚠ weak fit
  Stint 4 SOFT      laps 65-71  deg -0.553 ±1.510 s/lap  base 73.19s  R²=0.31  ⚠ weak fit

NOR: 58 clean laps (6 dropped as unrepresentative)
  Stint 1 MEDIUM    laps  1-23  deg +0.112 ±0.022 s/lap  base 66.82s  R²=0.86
  Stint 2 HARD      laps 24-51  deg +0.092 ±0.011 s/lap  base 67.21s  R²=0.93
  Stint 3 MEDIUM    laps 52-64  deg +0.233 ±0.111 s/lap  base 67.06s  R²=0.71  ⚠ weak fit
```

The HARD compound degrading slower than the MEDIUM isn't hard-coded - it falls out of the fit.
That ordering is the evidence the lap cleaning and fuel correction are working.

Stints flagged ⚠ have a degradation rate known only to within more than ±0.05 s/lap (95%
interval), too loose to base a call on. A 5-lap end-of-race stint fits noise, and the system says
so rather than reporting a confident wrong number.

**Why an interval and not R².** Trust used to mean R² ≥ 0.5. R² measures how much of the
lap-time variation the slope explains, so a genuinely flat stint scores low however precisely
its slope is known, while a short stint can score well by luck. The interval answers the
question that matters for a strategy call: how sure are we about the degradation rate? The
switch flagged both third-stint MEDIUM fits above, which R² had passed.

## Does it make the right call? Replaying real races

A degradation fit that looks right is not the same as a strategy call that is right. So the
engine is replayed against what teams actually did: for every pit stop in the 2024 Austrian,
Hungarian and Italian Grands Prix (115 stops, every driver), it is asked when to stop and scored
against the real stop lap. The bar from the [roadmap](ROADMAP.md): within ±2 laps on at least
70% of stints.

```bash
race-engineer evaluate --year 2024 --circuits Austria Hungary Monza --decision-after 15
```

**No future data.** The engine is asked once per stint, 15 laps in (the *decision lap*). It fits
the current tyres from that driver's laps so far, and models the fresh tyres from laps **the
whole field** has run so far: everyone's degradation on that compound, plus our car's pace gap
to the field carried across from the current compound (`models/field.py`). Tests fill every
later lap with absurd times and check that no call moves. Asking "five laps before the real
stop" instead would leak the answer, because *when* to ask would depend on when they stopped.

**An upper bound for comparison.** `--fresh-model next-stint` swaps the field model for the
driver's *actual* next stint: how their next set really degraded. A pit wall cannot know that,
so this shows how much a perfect fresh-tyre model would be worth.

**The split that matters.** The optimiser answers "one more stop, then the flag". That is exactly
the question at a driver's **final** stop and the wrong one at any earlier stop: a two-stopper's
first stop is not one stop from the flag. Results are grouped that way (the grouping uses
hindsight; the engine never sees it).

| fresh-tyre model | group | calls / stops | within ±2 laps [95% CI] | bias | baseline within ±2 |
|---|---|---|---|---|---|
| **field so far (real time)** | **final stops** | 29 / 59 | **21%** [7%, 34%] | +0.3 laps | 3% |
| field so far (real time) | earlier stops | 21 / 56 | 5% [0%, 14%] | +12.6 laps | 0% |
| actual next stint (upper bound) | final stops | 22 / 59 | 64% [41%, 82%] | +2.7 laps | 4% |
| actual next stint (upper bound) | earlier stops | 18 / 56 | 0% [0%, 0%] | +14.3 laps | 0% |

The baseline stops halfway through the remaining race. Raw results: [`results/`](results/).

**What this says:**

- **In real time, the bar is not met: 21% at final stops.** The calls are not biased (+0.3 laps
  on average) but they scatter: a mean miss of 5.6 laps, against 2.9 for the upper bound.
- **The fresh-tyre model is the bottleneck.** On the 22 final stops both modes could call, the
  field model hits 6 and the actual-next-stint model hits 14. Same optimiser, same current-tyre
  fit; the only difference is how well the new tyres are predicted. The weak link is the
  assumption that a car's pace gap to the field carries across compounds.
- **At earlier stops it is wrong in both modes** (0-5%, about 13 laps late), because it answers
  the wrong question: teams stop early for track position, undercuts and a planned second stop.
- **It often declines to call.** At 15 laps in, 30 stops have a current-tyre fit too uncertain
  to act on, and 34 stops have already happened. At 10 laps in, 75 of 115 calls are declined.
  A pit wall cannot wait for certainty.
- **Small sample.** Three races, 22-29 final-stop calls. Intervals are wide. More races need an
  F1TV login since October 2026 (see Setup); the harness skips any race it cannot load.

## Setup

```bash
uv sync
cp .env.example .env      # add ANTHROPIC_API_KEY - only needed for the agent
```

**Race data access changed in October 2026.** Formula 1 now requires an F1TV Access login to
download timing data. Races already in the local FastF1 cache work offline; any other race needs
FastF1 3.9 or newer and an F1TV sign-in (see [docs/apis.md](docs/apis.md)). Without it the CLI
stops with a clear message rather than a stack trace. This is also why the evaluation below
covers the three races that were cached before the change.

## Usage

```bash
# Degradation analysis - no LLM, no API key
race-engineer analyse --year 2024 --circuit Austria --drivers VER NOR

# Ask the engineer - needs ANTHROPIC_API_KEY
race-engineer ask "Box now for the hard, or stay out?" \
    --year 2024 --circuit Austria --drivers VER NOR

# Run either MCP server standalone (works in any MCP client)
race-engineer serve-data
race-engineer serve-strategy
```

**On Kaggle:** open [`notebooks/kaggle_demo.ipynb`](notebooks/kaggle_demo.ipynb). Set
**Internet → On**, add `ANTHROPIC_API_KEY` under **Add-ons → Secrets**, and set the accelerator
to **None** - this is all CPU work.

## Status

| Phase | State |
|---|---|
| 1. Data layer - FastF1 loading, lap cleaning, fuel correction | ✅ Working on real races |
| 2. Strategy engine - degradation, crossover, undercut, pit window | ✅ Unit-tested (`uv run pytest`) |
| 3. Agent layer - LangGraph + 7 MCP tools | ✅ End to end |
| 4. Evaluation harness - replay and score the calls | ✅ Built and measured: 21% within ±2 laps at final stops in real time (64% with a perfect fresh-tyre model); bar of 70% not met |
| 5-7. Live timing, voice, sim racing | ⬜ |

**Next, in order of measured value:** a better fresh-tyre model (the evaluation shows it is the
bottleneck: 6 of 22 final stops right with the field model against 14 of 22 with a perfect one),
then a two-stop optimiser for earlier stops, then more races.

See [ROADMAP.md](ROADMAP.md) for detail and [docs/architecture.md](docs/architecture.md) for
the design.

## Development

```bash
uv run pytest      # tests
uv run ruff check  # lint
```

## Data sources

| Source | Cost | Used for |
|---|---|---|
| [FastF1](https://docs.fastf1.dev/) | F1TV Access login for uncached sessions (since Oct 2026) | Telemetry, laps, stints (2018→) |
| [Jolpica-F1](https://github.com/jolpica/jolpica-f1) | Free, no key | Results and standings (1950→) |
| [OpenF1](https://openf1.org/) | Free historical / paid live | Real-time timing |
| [Anthropic API](https://platform.claude.com/) | Paid | The reasoning layer |

Full breakdown, including which are optional, in [docs/apis.md](docs/apis.md).

## License

MIT
