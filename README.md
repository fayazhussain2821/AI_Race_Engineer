# AI Race Engineer

[![tests](https://github.com/fayazhussain2821/AI_Race_Engineer/actions/workflows/tests.yml/badge.svg)](https://github.com/fayazhussain2821/AI_Race_Engineer/actions/workflows/tests.yml)

Ask a question about a Formula 1 race. An AI agent looks up the real timing data, calculates tyre
wear and pit strategy, and answers like a race engineer on the radio.

> **Question:** Norris is 1.0 seconds behind Verstappen, who is on 20-lap-old tyres and stops 2 laps
> after us. Does the undercut work?
>
> **Analysis:** The undercut works. Norris gains a net advantage of 2.51 seconds (between 2.07 s and
> 2.94 s).
>
> **Radio:** "Box, box, undercut Verstappen."

*A real answer, shortened. An undercut means stopping before the car ahead to pass it on fresh tyres.*

## Results

| What was tested | Result |
|---|---|
| The agent gives the correct answer | **49 of 50** questions |
| It uses the right tool with the right inputs | **29 of 29** |
| Typical time per answer | 4.6 seconds |
| Cost per answer | $0.0024 at paid prices, free on Gemini's free tier |
| The strategy matches the real team's final pit stop, within 2 laps | **21%** (target: 70%) |

**The agent uses its tools well, but the strategy model behind them is still weak.** The 49 of 50 means
the agent reports the calculations correctly. It does not mean the calculations match what F1 teams
do. How both were tested, and their limits: [docs/evaluation.md](docs/evaluation.md).

## How it works

```mermaid
flowchart LR
    Q([Question]) --> S[Strategist<br/>LLM]
    S <--> T[7 tools over MCP<br/>race data and strategy maths]
    S --> C{Check<br/>plain code}
    C -->|wrong stints used| S
    C --> R[Radio<br/>LLM]
    R --> A([Analysis and<br/>one radio message])
```

| Part | What it does |
|---|---|
| **Strategist** | An LLM that decides which tools to call and explains the result |
| **Tools** | Two MCP servers: race data, and strategy maths (undercut, pit window, tyre comparison) |
| **Check** | Plain code that catches answers calculated on the wrong tyres |
| **Radio** | A second LLM call that turns the analysis into one short sentence |

Three rules shape the design:

- **The LLM never does the strategy maths.** It names a driver and a stint, and the tools look up the
  numbers.
- **Weak data is refused, not guessed.** Every wear rate has a 95% range. If the range is too wide, the
  tool refuses, and the agent has to say so.
- **Important rules live in code, not in the prompt.** The evaluation showed why, as described next.

Built with LangGraph, MCP, FastF1 and Python. It supports Gemini and Claude; the results here use Gemini.

## What I learned from testing it

**The first version scored 29 of 30, but 11 of its 30 radio messages were clearly wrong.** The analysis
said Norris should undercut Verstappen, and the radio said "take the undercut on Norris". My first
check only measured the length of the message, so it passed all of them.

**A prompt rule was not enough.** I told the agent never to replace a stint that has too little data. It
still did, and gave a confident wrong answer. Now code compares the stints in the question with the
ones used. In three repeated tests the agent made the swap every time, and the check caught it every
time.

**It is not perfect.** In the final test, one swap still got through: the check compares stint numbers,
but not which driver they belong to.

## The tyre model

![Verstappen's fuel-corrected pace across four stints at the 2024 Austrian GP, with fitted degradation lines](plots/2024_Austria_VER.png)

Each point is a real lap, corrected for the weight of the fuel. Each line shows how fast the tyres wore.
Verstappen's hard tyres lost 0.100 s per lap (±0.015) and his mediums 0.135 (±0.010). The dashed red
line comes from the last 7 laps: too little data, so the system refuses to use it.

Why fuel and tyre wear are hard to separate: [docs/tyre_model.md](docs/tyre_model.md).

## Try it

You need [uv](https://docs.astral.sh/uv/). This part needs no key and no login:

```bash
git clone https://github.com/fayazhussain2821/AI_Race_Engineer.git
cd AI_Race_Engineer
uv sync
uv run race-engineer analyse --year 2024 --circuit Austria --drivers VER NOR --source openf1
uv run race-engineer strategy --year 2024 --circuit Austria --drivers VER NOR --source openf1
```

To ask the agent, copy the settings file:

```bash
cp .env.example .env
```

Then set these four lines in `.env`. The key is free from
[Google AI Studio](https://aistudio.google.com/apikey):

```
GOOGLE_API_KEY=your-key
STRATEGIST_MODEL=gemini-3.5-flash-lite
RADIO_MODEL=gemini-3.5-flash-lite
RACE_DATA_SOURCE=openf1
```

```bash
uv run race-engineer ask "Which of Norris's tyres wore faster, stint 1 or stint 2?" \
    --year 2024 --circuit Austria --drivers VER NOR
```

For Claude, set `ANTHROPIC_API_KEY` and two Claude model names instead.

**Race data:** [OpenF1](https://openf1.org/) is free for races from 2023. The results above use
[FastF1](https://docs.fastf1.dev/), which has needed an F1TV login for new downloads since October
2026. The two differ slightly, so a few numbers will too.

## Test it

```bash
uv run pytest                                # 140 tests, no key needed
uv run race-engineer evaluate-agent --check  # the questions and correct answers, no LLM
uv run race-engineer evaluate-agent          # score the agent, needs a key
```

## What is missing

- **A better model of fresh tyres.** With perfect knowledge of the next tyres, the 21% would be 64%.
- **Two-stop strategies.** The model assumes one more stop, so it is wrong for earlier stops.
- **A stint check that knows the driver**, to catch the swap it still misses.
- **More races.** The tests cover three. Live races and voice are ideas, not features.

## More

| | |
|---|---|
| [docs/evaluation.md](docs/evaluation.md) | How the agent and the strategy were tested |
| [docs/tyre_model.md](docs/tyre_model.md) | Tyre wear, fuel and uncertainty |
| [docs/architecture.md](docs/architecture.md) | Design decisions |
| [docs/apis.md](docs/apis.md) | Data sources and keys |
| [ROADMAP.md](ROADMAP.md) | What is done and what is next |

MIT license. Not connected to Formula 1 or any team.
