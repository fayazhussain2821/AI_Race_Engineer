# Roadmap

Each phase ships something usable on its own. Nothing here requires training a model — see
[Do I need to train anything?](#do-i-need-to-train-anything) at the bottom.

---

## Phase 0 — Foundation ✅

- [x] Project scaffold, `uv` environment, lint + test wiring
- [x] Architecture decided: fast loop (deterministic) / slow loop (LLM), split by latency budget
- [x] Data sources evaluated and chosen (FastF1 primary, OpenF1 for live, Jolpica for results)

## Phase 1 — Data layer

**Goal:** load any race since 2018 and get clean laps, stints, and telemetry into memory.

- [ ] FastF1 session loader with on-disk cache (`src/ai_race_engineer/data/session.py`)
- [ ] Stint extraction: compound, tyre age, in/out laps flagged
- [ ] Lap-time cleaning: drop SC/VSC/pit/traffic-affected laps (this is where accuracy is won or lost)
- [ ] Fuel-corrected lap time (~0.03 s/lap/kg — circuit-dependent, calibrate per track)
- [ ] `RaceState` populated from a real session

**Done when:** `load_session(2025, "Austria", "R")` returns clean per-driver stint tables.

## Phase 2 — Strategy engine (no LLM)

**Goal:** the math works and is testable without any model call. This is the project's real core.

- [ ] Tyre degradation model — linear + quadratic fit per compound per stint
- [ ] Compound crossover: when does the harder tyre become faster in net terms
- [ ] Pit-loss model per circuit (pit lane delta)
- [ ] Undercut / overcut delta calculator
- [ ] Monte Carlo race simulation over SC probability and rival responses
- [ ] Expose all of it as the `strategy` MCP server

**Done when:** replaying a known race, the engine's recommended stop laps land within ±2 laps of
what the team actually did on at least 70% of stints.

> Stretch: replace the curve fit with the Bayesian state-space model from
> [arXiv:2512.00640](https://arxiv.org/abs/2512.00640) — lap time as a function of fuel mass and
> latent tyre pace, pit stops as state resets. Still a statistical fit, still no GPU.

## Phase 3 — Agent layer

**Goal:** the LLM turns numbers into decisions and decisions into radio calls.

- [ ] `f1_data` MCP server over FastF1
- [ ] Wire both MCP servers into LangGraph via `langchain-mcp-adapters`
- [ ] `RaceState` TypedDict + checkpointer
- [ ] Nodes: `router`, `strategist`, `tyre_model`, `rival_watch`, `radio`
- [ ] Structured outputs everywhere the fast loop consumes model output
- [ ] Model split: `claude-opus-5` for strategy, `claude-haiku-4-5` for radio and routing

**Done when:** you can ask *"should we box now?"* mid-replay and get a defensible answer with
the numbers behind it.

## Phase 4 — Evaluation ← the phase that decides whether this is real

**Goal:** prove the calls are *right*, not just that they sound right.

- [ ] Lap-by-lap replay harness: feed the agent a race one lap at a time, no lookahead
- [ ] Compare agent calls against (a) what the team actually did, (b) the counterfactual outcome
- [ ] Scoring: positions gained/lost vs. actual, decision latency, hallucinated-fact rate
- [ ] Regression suite over 10+ races spanning wet, SC-heavy, and one-stop/two-stop scenarios

**Done when:** there's a number you can put in the README and defend in an interview.

## Phase 5 — Live mode

- [ ] OpenF1 live timing client (needs the paid tier)
- [ ] Fast-loop rule engine running against a live feed
- [ ] Backpressure handling: telemetry never blocks on the LLM

## Phase 6 — Voice

- [ ] Speech-to-text for driver questions
- [ ] Text-to-speech for radio calls, with the terse register enforced
- [ ] Push-to-talk

## Phase 7 — Sim racing (optional pivot)

The tyre/fuel/strategy engine is sim-agnostic. Swapping the data layer points the whole system
at a game instead of F1.

- [ ] iRacing telemetry via [`pyirsdk`](https://github.com/kutu/pyirsdk)
- [ ] ACC via `Local\acpmf_*` shared memory

---

## Do I need to train anything?

**No — not for any phase above.** Three distinct things get confused here:

| Thing | Is it training? | Where it runs |
|---|---|---|
| Tyre degradation model | **No** — least-squares curve fit over ~50 lap times | CPU, milliseconds |
| Monte Carlo simulation | **No** — sampling, not learning | CPU, seconds |
| The reasoning layer | **No** — Claude via API, no fine-tuning | Anthropic's servers |

The tyre model is a regression fit, not a neural network. `scipy.optimize.curve_fit` over one
stint returns in milliseconds on any laptop. Nothing in this project needs a GPU.

**If you later want a learned lap-time model** (Phase 2 stretch, or an ML pace predictor):

- Gradient boosting (XGBoost/LightGBM) on lap features trains in **under a minute on CPU** for
  F1-sized data — a full season is ~25k laps, which is small. Still no GPU, still no Mac strain.
- If you genuinely want a deep model, use **Google Colab** — free T4, and it's the workflow
  already used in `llm-finetuning-medqa`. Nothing needs to touch the Mac.

**Fine-tuning an LLM for this is the wrong tool.** The knowledge that matters (this race, this
stint, these gaps) is runtime state, not weights. Fine-tuning would teach it to *sound* like a
race engineer while making it no better at *being* one. Prompting plus real tools beats it, and
costs nothing to iterate on.
