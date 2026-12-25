# The tyre model

How lap times become a tyre wear rate, and how far that rate can be trusted.
The short version is in the [README](../README.md).

![Verstappen's fuel-corrected pace across four stints at the 2024 Austrian GP, with fitted degradation lines](../plots/2024_Austria_VER.png)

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

![Norris's fuel-corrected pace across three stints at the 2024 Austrian GP, with fitted degradation lines](../plots/2024_Austria_NOR.png)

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

**Why an interval and not R².** Trust used to mean R² ≥ 0.5. R² measures how much of the
lap-time variation the slope explains, so a genuinely flat stint scores low however precisely
its slope is known, while a short stint can score well by luck. The interval answers the
question that matters for a strategy call: how sure are we about the degradation rate? The
switch flagged both third-stint MEDIUM fits above, which R² had passed.
