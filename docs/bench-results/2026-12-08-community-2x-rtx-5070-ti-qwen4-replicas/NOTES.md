# Notes

## Method
- Each standard run: `strata bench run --url http://127.0.0.1:8090 --optional-concurrency --track custom
  --track-notes "<settings>" --quantization UD-IQ4_XS --background "..."`. Before each run the engine was restarted
  (same config), so every run is on a freshly loaded engine. The machine was otherwise idle (no other model clients).
- `--url` points at the replica router, so `results.json` lists one RTX 5070 Ti and context 262,144: that is one
  replica as the runner sees it; the setup has two cards and two engines. `strata_bench.py`'s README says the same.
- The first standard run's output folder had an odd name (`...replicas-stdc1,stdc2,stdc3`, a script argument slip);
  it was renamed to `run1`. The sanitized `command` string in its `results.json` still shows the old name.
- Power fields (`power_limit_w`, `power_draw_w`) were set to null by hand in every `results.json` and listed in
  `missing`; `README.md` of each standard run was then regenerated with `strata bench report --output markdown`.
  Two power lines were removed from `community-strata-bench-long/README.md`.

## Real agent work
- Two Cline coding-agent runs on the same small test repository (two clones), started at the same moment, one per
  replica, 25 min 7 s until the first one finished. 393 requests, 539,984 output tokens (thinking included).
- Source: the Strata server log (one `done:` line per request with end time, output tokens and decode rate). The decode
  rate matches the engine log's `generated in ... (tok/s)` for the same request. `requests.csv` holds end time
  (seconds from the start of the pair), tokens and rate; no prompts or answers.
- Later pair (`real-agent-pair-2/`): two Cline runs on two real projects, one per replica, from 22:22:49 local (the
  moment both were running) to the last finished request at 16 min 41 s, while both runs went on. 226 requests,
  317,574 output tokens. Same log, same method.
- Peaks are measured, not estimated, but each request's tokens are assumed to arrive at an even rate over its decode
  time. The 10 s figure is more sensitive to that than the 60 s figure, so the 60 s peak is the headline.
- Not used as a speed figure: all output over the whole run's wall time (358.4 tok/s). Over half of that wall time one
  agent has no work for the model (tool calls, file edits, waiting on a command), so it measures the agent, not Strata.

## Limits
- One machine, Windows only, 3 standard runs; differences under ~5 % are noise (single-run decode spread is +-10 %).
- The standard suite caps answers at 512 tokens: on two replicas a large part of each concurrency round is the second
  wave's prompt read. It understates long-answer throughput; the real-work section shows that, outside the suite.
- Context per replica is 262,144 tokens (one engine per card), not 393,216 like a split over both cards.
- The draft protocol targets Qwen3.8 Flash-Next; this is Qwen4-35B-A3B on the custom track.
- Quality beyond the twelve sanity checks was not measured. No Linux run.
- Prepared with help from Claude Code (scripts, log analysis, write-up); every number comes from the attached files.
