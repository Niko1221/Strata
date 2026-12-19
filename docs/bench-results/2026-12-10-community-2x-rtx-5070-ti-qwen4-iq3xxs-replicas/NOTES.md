# Notes

## Method
- Each standard run: `strata bench run --url http://127.0.0.1:8090 --optional-concurrency --track custom
  --track-notes "<settings>" --quantization GSQ-RCO-IQ3_XXS --background "..."`. Before each run the engine was
  restarted (same config), so every run is on a freshly loaded engine. No other model clients; voice off.
- `--url` points at the replica router, so `results.json` lists one RTX 5070 Ti and context 262,144: that is one
  replica as the runner sees it; the setup has two cards and two engines.
- Power fields (`power_limit_w`) were set to null in every `results.json` and listed in `missing`; each run's
  `README.md` was then regenerated with `strata bench report --output markdown`.
- The UD-IQ4_XS comparison is #8871 (same box, engine, settings and protocol, two days earlier, not interleaved).

## Real agent work
- Two Cline coding jobs at a time on real projects and one benchmark task, one per replica, thinking on, effort
  xhigh, 10:08:36-13:37:35 local (12,539 s), while the runner kept two jobs going most of the time.
- Source: the Strata server log (one `done:` line per request with end time, output tokens and decode rate).
  `requests.csv` holds end time (seconds from the window start), tokens and rate; no prompts or answers.
- Each request's tokens are assumed to arrive at an even rate over its decode time. The 10 s figure is more sensitive
  to that than the 60 s figure, so the 60 s peak is the headline.
- Coding quality, outside any Strata protocol: one blind Opus-scored agent task (our own benchmark spec), scored
  together with two UD-IQ4_XS runs of the same task: code 8 / review 7 against 8 / 9 and 7.5 / 7.5. One run each: no
  quality drop seen, not proven.

## Limits
- One machine, Windows only, 3 standard runs; differences under ~5 % are noise.
- The standard suite caps answers at 512 tokens; on two replicas part of each concurrency round is the second wave's
  prompt read.
- Context per replica is 262,144 tokens (one engine per card).
- The draft protocol targets Qwen3.8 Flash-Next; this is Qwen4-35B-A3B on the custom track.
- Quality beyond the twelve sanity checks was not measured by the protocol. No Linux run.
- Prepared with help from Claude Code (scripts, log analysis, write-up); every number comes from the attached files.
