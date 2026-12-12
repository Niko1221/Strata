# Submitter notes (added after the run; not written by `strata bench run`)

Run, harness fixes and first analysis by an AI coding agent (Claude Code) following a written plan; numbers, logs and
conclusions reviewed by the submitter.

- **Pilot data for the draft protocol `strata-qwen38-thinking-v1-draft.1`, track `custom`.** The model is
  Qwen4-35B-A3B (Unsloth `UD-Q4_K_M`, revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`), which is outside the
  protocol's first profile (`qwen3.8-flash-next-thinking`), so these are **not standard results** for that profile.
  The server reports `model.id = qwen3.8-flash-next` for this Qwen4 pack; the actual model is identified by
  `model.revision`, `model.quantization`, `model.custom_pack` and the trunk40 file hash.
- **This arm:** experimental_options = `{'STRATA_HIPBLASLT_TUNING': 'gfx1100-hipblaslt-100100.txt'}`. Two arms were run back to back, each on a freshly loaded engine started
  by the runner (`--profile`): hipBLASLt tuning table off (the machine's production setting) and on
  (`gfx1100-hipblaslt-100100.txt`, taken by the engine: "30 rows, gfx1100, version 100100"). Both are kept; the
  difference between them is within run-to-run noise.
- **Earlier runs of the same configurations** (same day, 2026-12-11T19:35Z, `--url` mode against an engine the harness
  had just started) are not submitted because their `configuration` block was null (engine options not exposed in URL
  mode). Their numbers, for completeness: table off short decode 124.0 (112.2-133.5), 4K/16K prompt 3,939.5/4,185.0 tok/s, sanity
  10/12; table on short decode 122.1 (112.9-131.6), 4K/16K prompt 3,898.7/4,161.4 tok/s, sanity 10/12 (medians of 3). Nothing was selected
  for better numbers.
- **Sanity score 10/12:** the failed checks (I2, and R4 where it failed) returned the correct values wrapped in a
  Markdown ```json fence, which the strict "one JSON value" rule rejects. Answers are in `outputs.jsonl`.
- **Hardware notes:** the second "GPU" in `hardware.gpus` is the Ryzen 9 9950X's integrated graphics (it drives the
  desktop; the RX 7900 XTX drives no display). The XTX ran at stock voltage, default 291 W power limit (sysfs).
  `software.runtime` is null because ROCm comes from Ubuntu packages (ROCm 7.1: hipcc 7.1.1, libhipblaslt1 7.1.1 =
  hipBLASLt 1.1.0, librocblas5 7.1.0); Mesa 26.2.4; kernel 7.0.0-42-generic.
- **GPU tuning at test time:** the runner's `track_notes` say −167 mV / 300 W; that was the intended tuning, but a GPU
  reset two days before the run had cleared it. sysfs at test time showed a 0 mV offset and the default 291 W limit, which is
  what was measured.
- **Model provenance:** shard 1 sha256 `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`, shard 2
  `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`; pack prepared per `docs/QWEN4_35B.md` as
  described in `model.custom_pack`. `model.source_revision` (the original Qwen weights) is not known for the Unsloth
  GGUF and is left null.
- **Redaction:** the runner's own redaction plus one change: the harness folder name in `run.command` was replaced by
  `<host>`. No artifact listed in `results.json` was modified (all artifact sha256s verify; `strata bench report`
  re-validates this folder). `SHA256SUMS` lists every file in this folder as submitted.
