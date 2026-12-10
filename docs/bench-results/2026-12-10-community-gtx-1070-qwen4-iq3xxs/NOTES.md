# Notes

## Method
- Each standard run: `strata bench run --url http://127.0.0.1:8090 --skip-model-hash --out <folder>` over loopback on
  the test machine itself. Before each run the server and engine were stopped and started again from the same config,
  so every run is on a freshly loaded engine. No other model clients.
- Track `custom` is what the runner chose for this model; no `--track-notes`, `--quantization` or `--background` were
  given (the README in this folder carries those details instead).
- Power fields (`power_limit_w`) were set to null in every `results.json` and listed in `missing`; each run's
  `README.md` was then regenerated with `strata bench report --output markdown`.
- The tuning numbers under "Findings for Pascal" are single runs of the same suite (or of six fixed real prompts,
  thinking off, the model card's sampling) on the same machine and engine, taken the same day before the three
  standard runs.

## Limits
- One machine, Windows only, 3 standard runs; differences under ~5 % are noise.
- Status nonconforming (no model hash); the served model name says UD-IQ4_XS, the files are IQ3_XXS (see README).
- The test machine has 48 GB RAM; with 10.5 GiB of experts page-locked the same setup is meant for a 32 GB PC, not
  measured here.
- Context 32,768 tokens, one slot; the optional concurrency stage was not run.
- The draft protocol targets Qwen3.8 Flash-Next; this is Qwen4-35B-A3B on the custom track.
- Quality beyond the twelve sanity checks was not measured by the protocol. No Linux run.
- Prepared with help from Claude Code (scripts, log analysis, write-up); every number comes from the attached files
  or the engine logs named in the README.
