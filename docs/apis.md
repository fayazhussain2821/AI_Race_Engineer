# APIs and external services

Everything this project touches, what it costs, and whether it's actually required.

## Required for v1

### 1. Anthropic API - the reasoning layer

The only service you must pay for.

- **Key:** `ANTHROPIC_API_KEY` (from [platform.claude.com](https://platform.claude.com/))
- **Client:** `langchain-anthropic`
- **Models used:**
  | Node | Model | Why |
  |---|---|---|
  | strategist, debrief | `claude-opus-5` | Deep reasoning; latency is acceptable in the slow loop |
  | radio, router | `claude-haiku-4-5` | Fast and cheap; these are compression/classification, not reasoning |
- **Cost control:** set `output_config={"effort": "low"}` on radio/router, `"high"` on strategy.
  Enable prompt caching for the system prompt and the static circuit context - the race context
  is re-sent every turn, so caching is the single biggest cost lever here.

### 2. FastF1 - telemetry and timing

- **Key:** since October 2026, an **F1TV Access (or higher) login** for any session not already
  in the local cache. Formula 1 put its data APIs behind authentication; FastF1 3.9 added the
  sign-in. Older FastF1 versions, including the 3.8 this project was built on, get HTTP 401 and
  load an empty session (this project then stops with a clear error instead of crashing later).
  Sessions already cached keep working offline.
- **Install:** `fastf1` (already a dependency); `>=3.9` for the F1TV sign-in
- **Coverage:** 2018→present. Speed, RPM, gear, throttle, brake, DRS, GPS position, plus laps,
  stints, weather and race control messages.
- **Note:** it pulls from F1's live timing service and caches locally. **Set a cache directory
  or you will hammer the source and get rate-limited.** `FASTF1_CACHE_DIR` handles this.
- **Docs:** <https://docs.fastf1.dev/>

### 3. Jolpica-F1 - results, standings, schedules

- **Key:** none. Free.
- **Endpoint:** `https://api.jolpi.ca/ergast/f1/`
- **Why it matters:** Ergast shut down in early 2025. Jolpica is the drop-in compatible
  successor, and **FastF1 already integrates with it** - you mostly get this for free via
  `fastf1.ergast`. Volunteer-maintained, so treat availability as best-effort.
- **Docs:** <https://github.com/jolpica/jolpica-f1>

## Required only for live mode (Phase 5)

### 4. OpenF1 - real-time timing

- **Historical data (2023→): free, no key, no signup.**
- **Real-time data: paid subscription.** This is the cost floor for live F1 mode.
- ~18 endpoints; interval data updates roughly every 4 s; car telemetry at ~3.7 Hz.
- **Docs:** <https://openf1.org/docs/>

> For Phases 1-4 you do not need this at all - FastF1 replay is strictly better for
> development, because you can rerun the same race deterministically.

## Optional

### 5. LangSmith - tracing

- **Key:** `LANGSMITH_API_KEY`. Free tier is generous.
- Worth turning on early. Debugging a multi-node graph without traces is miserable.

### 6. Weather

FastF1 already ships session weather (air/track temp, humidity, rainfall), so you only need an
external weather API if you go live and want *forecast* rather than *observed* data.
[OpenWeatherMap](https://openweathermap.org/api) One Call has a free tier.

### 7. Voice (Phase 6)

| Service | Role | Notes |
|---|---|---|
| [Deepgram](https://deepgram.com/) | Speech → text | Low latency, good with radio-quality audio |
| `openai-whisper` | Speech → text | Runs locally, free, higher latency |
| [ElevenLabs](https://elevenlabs.io/) | Text → speech | Best quality; paid |
| macOS `say` | Text → speech | Free, zero setup, fine for prototyping |

## Sim racing (Phase 7 - no APIs, no keys)

| Sim | Access | Library |
|---|---|---|
| iRacing | Shared memory | [`pyirsdk`](https://github.com/kutu/pyirsdk) |
| ACC / AC | `Local\acpmf_*` shared memory | `PyAccSharedMemory` |

Both are local IPC, not network APIs. No keys, no cost. Both are **Windows-only** - worth
knowing before committing to Phase 7 on a Mac.

## Cost summary

| Phase | Monthly cost |
|---|---|
| 1-4 (data, strategy, agent, evaluation) | Anthropic API usage only |
| 5 (live F1) | + OpenF1 real-time subscription |
| 6 (voice) | + TTS/STT, or $0 using Whisper + macOS `say` |
| 7 (sim racing) | $0 additional |

**No GPU spend anywhere.** See [ROADMAP.md](../ROADMAP.md#do-i-need-to-train-anything).
