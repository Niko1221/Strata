# 2x RTX 3090: Strata 0.2.10 (engine 0.1.56) against 0.2.29 (engine 0.1.73), alternating rounds

Four runs of `strata bench run` (protocol `strata-qwen38-thinking-v1-draft.1`, draft), same machine, same model files,
same run config, alternating the server version: 0.2.10, 0.2.29, 0.2.10, 0.2.29. All four rounds are here; none was
dropped. Each `roundN-*` folder is the unmodified output of the runner plus the engine log, with local paths replaced
by `<tools>`, `<localappdata>` and `<home>`.

## Machine and configuration

- 2x NVIDIA GeForce RTX 3090 24 GB (sm_86), layer split `auto` over both; the display runs on a third card (RTX 4080
  SUPER) that Strata does not use.
- Intel Core i9-13900KS, 128 GB RAM, Windows 11 (build 26300), model files on an NVMe SSD (Corsair MP700 PRO).
- Model: Qwen3.8-Flash-Next GSQ-RCO **abliterated** IQ3_S (two GGUF shards), native-experts pack, MTP draft layer.
  This is not a catalog build, so the track is `custom`.
- Engine arguments, identical in all rounds: `--expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5
  --max-context 131072 --kv int8 --kv-resident 32768 --remote-expert-opt --pool-workers 15 --vision
  --vram-reserve-mib 700`.
- Server: rounds 1 and 3 ran the 0.2.10 source tree with one extra commit on top (the `undeclared_tool_calls` switch
  of #4710, parser only) and engine 0.1.56. Rounds 2 and 4 ran the `v0.2.29` tag (`3f72fa282`) with engine 0.1.73
  installed by `strata update`. The runner was the 0.2.29 one in all four rounds, so every `results.json` records
  `strata_commit` `3f72fa282`: for rounds 1 and 3 that is the runner, not the server. The engine version in each
  report and engine log is the server's.

## Results (median of the six measured requests per version, min-max)

| | 0.2.10 / engine 0.1.56 | 0.2.29 / engine 0.1.73 | change |
|---|---|---|---|
| prompt 4K, tok/s | 514.5 (513-518) | 476.9 (476-481) | **-7.3%** |
| prompt 16K, tok/s | 1007.5 (1004-1014) | 939.6 (929-942) | **-6.7%** |
| decode, short, tok/s | 115.9 (103-120) | 115.0 (93-135) | -0.8% |
| decode after 4K, tok/s | 106.0 (103-124) | 112.8 (104-127) | +6.4% |
| decode after 16K, tok/s | 103.5 (98-108) | 113.5 (70-120) | +9.8% |
| model load, s (one per round) | 74.8, 72.9 | 65.2, 70.2 | |
| sanity checks | 12/12, 12/12 | 12/12, 12/12 | |

Prompt and decode rates are the server's own `timings` (`prompt_per_second`, `predicted_per_second`) for the
`performance-*` requests. The per-round tables are in each round's README.

The prompt-rate gap is the clear result: the ranges do not overlap at either length, and the two 0.2.29 rounds
agree with each other within 1%. The decode gains overlap with the 0.2.10 ranges and are not established by this
series.

## Background load

`load-samples.json` has a sample every 5 s during each suite: CPU utilisation and, per GPU, utilisation and memory.
Nothing else used GPU 1 or 2 during the series (the run held both cards). In rounds 1 to 3 the CPU stayed around
35% (max 55-65%) and the display card around 22%. In round 4 one burst reached 89% CPU and 99% on the display
card; the one decode sample at 70 tok/s (`performance-prompt-16k-r2`) falls in that round and is kept in the table.

## Not measured

- Which change causes the prompt-rate drop: the server code and the engine changed together; engine 0.1.56 was not
  run under 0.2.29, nor 0.1.73 under 0.2.10.
- Any other model, quant, card or context; the 0.2.10 baseline is one source tree, not the 0.2.10 release package.
- Driver and CUDA runtime versions (the runner reports them as not measured on this machine).
