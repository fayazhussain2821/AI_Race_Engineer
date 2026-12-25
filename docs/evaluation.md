# Evaluation

Two separate questions, tested separately:

1. **Does the AI agent use the tools and report them correctly?** 49 of 50.
2. **Is the strategy itself right, compared with what F1 teams did?** Only 21% at final stops.

A good score on the first says nothing about the second.

# 1. The AI agent

## How it is tested

50 questions about the Austrian, Hungarian and Italian Grands Prix of 2024: 30 original ones
([agent_questions.json](../evals/agent_questions.json)) and 20 added while fixing problems
([agent_questions_new.json](../evals/agent_questions_new.json)). 13 of the 50 cannot be answered from
the data, and the right answer is "cannot say".

- **Correct answers** come from calling the strategy tools directly, without an LLM. A few were set by
  hand from the race data.
- **Tools:** did one call use an accepted tool with the right driver, stint and other inputs?
- **Numbers:** every number in an answer must appear in the question, the race data or a tool result.
  The rest are listed for a person to check, because an honest subtraction is listed too.
- **Radio message:** rules check the instruction, the numbers and the driver to undercut. I also read
  all of them, because rules cannot judge a wrong reason.

## Final result

One run on 25 December 2026, with `gemini-3.5-flash-lite` for both steps.

| | Original 30 | Newer 20 | All 50 |
|---|---|---|---|
| Correct answer | 30 | 19 | **49** |
| Right tool and inputs | 19 / 19 | 10 / 10 | **29 / 29** |
| Radio passes the automatic check | 30 | 18 | **48** |

Median time 4.6 s, slowest 16.5 s. Mean cost $0.0024 per question at paid prices; the free tier
charged nothing.

Reading the 50 radio messages by hand: 1 is clearly wrong (it repeats the wrong answer below) and 3
are misleading. Of those, 1 adds a "stay out" nobody asked for and 2 give the wrong reason for not
answering.

6 answers had numbers that could not be traced. 5 were honest arithmetic and 1 was wrong: the agent
added two numbers that should not be added and said Norris would end up 6.5 s behind, when the
tool's result means about 1.5 s. Its final answer was still right.

## What the evaluation changed

| Problem found | Fix |
|---|---|
| 11 of the first 30 radio messages were clearly wrong, although the analysis was right in all but one. "Undercut Verstappen" became "undercut on Norris"; simple facts became "Box, box". | The radio step now sees the question and only gives an instruction when a decision was asked for |
| Told not to use weak data, the agent switched on the tool's override and gave a confident pit lap | The override was removed from the tools |
| Asked about a stint with too few laps, it quietly used another stint. A prompt rule did not stop this. | [stint_check.py](../src/ai_race_engineer/stint_check.py) compares the stints asked about with the ones used, and sends the answer back or refuses it |
| The crossover tool could return a best estimate outside its own range | Fixed, and the tool now states its result in words |

## The one it still gets wrong

Norris is behind Gasly, who is on stint 2, which has too few laps. The agent used Gasly's stint 1
and said the undercut works. The stint check missed it, because it only looks at stint numbers, and
"stint 2" was used, but for Norris. Replaying saved answers suggests that also rejecting stints
nobody asked about would catch this. That is not built yet.

## Limits

- One run per version. The same question can get a different answer next time.
- The newer 20 questions helped to find and fix problems, so they are not a fully unseen test.
- The questions are clearer than what a person might type, and cover three races.
- Each question asks for a final `ANSWER:` line, which normal use does not.
- These scores use FastF1 data. With OpenF1 the numbers differ slightly, and two of the newer questions
  no longer have a valid answer, so that set stops with an error.

Reports of all runs are in [results/](../results/): `agent_eval_before_radio_fix.json` is the first,
`agent_eval_final.json` and `agent_eval_final_new.json` are the last.

# 2. The strategy

A degradation fit that looks right is not the same as a strategy call that is right. So the
engine is replayed against what teams actually did: for every pit stop in the 2024 Austrian,
Hungarian and Italian Grands Prix (115 stops, every driver), it is asked when to stop and scored
against the real stop lap. The bar from the [roadmap](../ROADMAP.md): within ±2 laps on at least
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

The baseline stops halfway through the remaining race. Raw results: [`results/`](../results/).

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
  F1TV login since October 2026 (see the README); the harness skips any race it cannot load.
