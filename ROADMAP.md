# Roadmap

Each phase ships something usable on its own. Nothing here requires training a model - see
[Do I need to train anything?](#do-i-need-to-train-anything) at the bottom.

---

## Phase 0 - Foundation ✅

- [x] Project scaffold, `uv` environment, lint + test wiring
- [x] Architecture decided: fast loop (deterministic) / slow loop (LLM), split by latency budget
- [x] Data sources evaluated and chosen (FastF1 primary, OpenF1 for live, Jolpica for results)

## Phase 1 - Data layer ✅

**Goal:** load any race since 2018 and get clean laps and stints into memory.

- [x] FastF1 session loader with on-disk cache (`data/session.py`)
- [x] Stint extraction: compound, tyre age, lap range
- [x] Lap-time cleaning: SC/VSC/in/out/inaccurate laps dropped
- [x] Fuel correction (~0.03 s/lap/kg, linear burn over the scheduled race distance, so a
      retired car is not modelled as running dry)
- [x] Confidence reporting - a 95% interval on each degradation rate and a `trusted` flag per
      stint (`analysis.py`). This replaced an R² threshold, which rejected precise flat stints and
      passed uncertain short ones.

**Verified:** 2024 Austrian GP returns 63 clean laps for VER (8 dropped), and the fitted HARD
degradation (+0.100 ±0.015 s/lap) comes in below the MEDIUM (+0.135 ±0.010 s/lap), intervals not
overlapping.

## Phase 2 - Strategy engine (no LLM) ✅

**Goal:** the math works and is testable without any model call. This is the project's real core.

- [x] Tyre degradation model - linear + quadratic fit per compound per stint
- [x] Compound crossover: when does the harder tyre become faster in net terms
- [x] Pit-loss model per circuit (pit lane delta)
- [x] Undercut / overcut delta calculator (charges both cars' stops; an earlier version charged
      only ours, so an undercut could never work at a real pit loss)
- [x] Exposed as the `strategy` MCP server (3 tools). Tools take drivers and stint numbers and
      look the fits up themselves, refuse untrusted fits, and report a range across the
      intervals. The LLM never types a lap time in.
- [ ] Monte Carlo race simulation over SC probability and rival responses

**Accuracy bar (measured in Phase 4):** replaying a known race, the engine's recommended stop
laps should land within ±2 laps of what the team actually did on at least 70% of stints.

> Stretch: replace the curve fit with the Bayesian state-space model from
> [arXiv:2512.00640](https://arxiv.org/abs/2512.00640) - lap time as a function of fuel mass and
> latent tyre pace, pit stops as state resets. Still a statistical fit, still no GPU.

## Phase 3 - Agent layer ✅

**Goal:** the LLM turns numbers into decisions and decisions into radio calls.

- [x] `f1_data` MCP server over FastF1 (4 tools)
- [x] Both MCP servers wired into LangGraph via `langchain-mcp-adapters` - 7 tools total
- [x] Graph: `START → strategist ⇄ tools → radio → END`
- [x] Model split: `claude-opus-5` strategist, `claude-haiku-4-5` radio
- [x] Deterministic routing - a rule, not a model call
- [ ] Checkpointer wired (needed by the Phase 4 harness)

**Note on the design:** the original plan had an LLM router picking between four specialists.
Routing turned out to be decidable from state alone, so it's a plain function - one fewer round
trip, one fewer thing to go wrong. Specialists collapsed into one tool-looping strategist.

## Phase 4 - Evaluation ✅ (measured; bar not met)

**Goal:** prove the calls are *right*, not just that they sound right.

- [x] Replay harness with no lookahead (`evaluation.py`, `race-engineer evaluate`): one call per
      stint at a fixed decision lap, current tyres fitted from laps so far, fresh tyres modelled
      from laps the whole field has run so far. Tests poison every later lap and check no call
      moves.
- [x] Compared against what the team actually did, with a naive baseline and bootstrap intervals
- [x] Upper-bound mode (`--fresh-model next-stint`) to measure what a perfect fresh-tyre model
      would be worth
- [ ] Counterfactual outcome: positions gained or lost had the team followed the call
- [x] Score the LLM agent itself, not only the deterministic engine underneath it: 49 of 50
      questions correct (see [docs/evaluation.md](docs/evaluation.md))
- [ ] 10+ races spanning wet, SC-heavy, one-stop and two-stop: blocked on data access, see below

**Result** (2024 Austria, Hungary, Monza; 115 stops; decision 15 laps into each stint):

| fresh-tyre model | final stops within ±2 laps | earlier stops within ±2 laps |
|---|---|---|
| field so far (real time) | **21%** [7%, 34%] | 5% |
| actual next stint (upper bound) | 64% [41%, 82%] | 0% |

The 70% bar is not met. The engine is unbiased at final stops in real time (+0.3 laps) but
scatters, and on the stops both modes could call the field model gets 6 of 22 right against 14
for the upper bound: **the fresh-tyre model is the bottleneck**. Earlier stops fail in both modes
because a one-stop-to-the-flag optimiser answers the wrong question for a two-stopper.

**Data access:** since October 2026, Formula 1 requires an F1TV Access login for timing data.
FastF1 3.9 supports it; this project was built on 3.8 and evaluates the three races cached
before the change. More races need the upgrade and a login.

## What would move the number next

In order of measured value:

1. **Fresh-tyre model.** Use the car's own pace on each compound from Friday long runs (FP2)
   instead of carrying its gap to the field across compounds.
2. **Two-stop optimiser**, so earlier stops are asked the right question.
3. **More races** (needs F1TV access), to narrow the intervals.

## Phase 5 - Live mode

- [ ] OpenF1 live timing client (needs the paid tier)
- [ ] Fast-loop rule engine running against a live feed
- [ ] Backpressure handling: telemetry never blocks on the LLM

## Phase 6 - Voice

- [ ] Speech-to-text for driver questions
- [ ] Text-to-speech for radio calls, with the terse register enforced
- [ ] Push-to-talk

## Phase 7 - Sim racing (optional pivot)

The tyre/fuel/strategy engine is sim-agnostic. Swapping the data layer points the whole system
at a game instead of F1.

- [ ] iRacing telemetry via [`pyirsdk`](https://github.com/kutu/pyirsdk)
- [ ] ACC via `Local\acpmf_*` shared memory

---

## Do I need to train anything?

**No - not for any phase above.** Three distinct things get confused here:

| Thing | Is it training? | Where it runs |
|---|---|---|
| Tyre degradation model | **No** - least-squares curve fit over ~50 lap times | CPU, milliseconds |
| Monte Carlo simulation | **No** - sampling, not learning | CPU, seconds |
| The reasoning layer | **No** - a hosted LLM via API, no fine-tuning | The provider's servers |

The tyre model is a regression fit, not a neural network. `scipy.optimize.curve_fit` over one
stint returns in milliseconds on any laptop. Nothing in this project needs a GPU.

**If you later want a learned lap-time model** (Phase 2 stretch, or an ML pace predictor):

- Gradient boosting (XGBoost/LightGBM) on lap features trains in **under a minute on CPU** for
  F1-sized data - a full season is ~25k laps, which is small. Still no GPU.
- If you genuinely want a deep model, **Kaggle** gives ~30 GPU-hours/week free (P100 16GB) and
  runs this repo's notebook directly - see `notebooks/kaggle_demo.ipynb`. Nothing needs to touch
  a local machine.

**Fine-tuning an LLM for this is the wrong tool.** The knowledge that matters (this race, this
stint, these gaps) is runtime state, not weights. Fine-tuning would teach it to *sound* like a
race engineer while making it no better at *being* one. Prompting plus real tools beats it, and
costs nothing to iterate on.
