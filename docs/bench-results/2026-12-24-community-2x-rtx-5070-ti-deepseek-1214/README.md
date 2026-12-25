# Community benchmark: 2x RTX 5070 Ti 16 GB, DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_S, 64 GB RAM

Measured on 2026-12-24 by JernHenrik. Results only. DeepSeek-V4.1-Flash-1214 (ISTA-DASLab GSQ-RCO IQ1_S, 1.50 bpw) on two RTX 5070 Ti 16 GB and 64 GB RAM,
Windows 11, Strata 0.2.41 / `strata-dsv41` 0.1.93. All 6 experts per token, no drafter, 131,072 context.

**standard-v1, 3 fresh-engine runs, medians: 31.0 tok/s decode after a 16K prompt, 26.3 tok/s on a short prompt,
989 tok/s prompt reading at 16K. Sanity 12 / 11 / 11 of 12.**

| Case | Prompt tok/s | Decode tok/s | TTFT s |
| --- | ---: | ---: | ---: |
| short (~80 tokens) | n/a | **26.3** (runs 26.1 / 26.3 / 27.6) | 1.72 |
| prompt-4k (3,014 tokens here) | **531** (517 / 531 / 555) | **29.1** (27.8 / 29.1 / 29.7) | 5.69 |
| prompt-16k (12,072 tokens here) | **989** (989 / 981 / 997) | **31.0** (30.4 / 31.2 / 31.0) | 12.23 |

Decode over all 27 timed rounds: 25.5 to 31.7 tok/s. 63 of 63 requests finished, 0 failed.

For scale, #11133 reports the same build on an RTX 5080 + RTX 4060 Ti with Desktop defaults (RAM not stated): decode
7.6 to 15.4 tok/s, prompt 75 to 220 tok/s, at prompts of 15K to 38K tokens.

## The box
- 2x NVIDIA GeForce RTX 5070 Ti 16 GB (sm_120), PCIe 5.0 x8 each, driver 621.47, desktop on the iGPU.
- AMD Ryzen 9 9950X (16 cores), ASUS ROG Crosshair X870E Hero, 64 GB DDR5-6000 (4x 16 GB; 61.7 GiB usable).
- Model shards on a Samsung 9100 PRO 1 TB (PCIe 5.0), Engram table on a Samsung 990 EVO Plus 2 TB.
- Windows 11 Pro build 26300.

## Strata config
Strata 0.2.41, `strata-dsv41` 0.1.93 (windows-x86_64-cuda-cuda13), served by Strata's own serve on one port.

| Setting | Value | Why |
| --- | --- | --- |
| `--gpus` | `0,1` | layer split, layers 0-19 / 20-39 |
| `--ssd-cache` | `64` | RAM store: 6,230 experts in RAM, 4-5 GB left free |
| `DS4_BORROW` | `1` | prompt buffers lent from expert slots on two cards |
| `DS4_RING_MB` | `192` | staging ring 1,200 -> 192 MB per card |
| `--experts` | `6` | full quality (the two-card default; named so one- and two-card runs compare) |
| `--dspark` | `none` | no drafter |
| `--expert-profile` | own file | filled by one warm-up session; hottest experts start in VRAM, the next in RAM |
| `--max-context` | `131072` | |
| `--prefill-chunk` | `4096` | the 16 GB default, pinned |
| vision | off | |
| reasoning effort | high | server default only; the suite asks for xhigh, thinking on, temperature 1.0, top_p 0.95, top_k 20 |

Start lines: `CUDA0 layers [0, 19]: ... 1774 of 7680 in VRAM`, `CUDA1 layers [20, 39] + head: ... 1751 of 7680 in VRAM`,
`RAM store: 6230 of the profile's hottest experts read in (31.2 GB)`, `experts per word: 6 (full quality)`,
`CPU lane: cores, 16 threads`, `MXFP4 rows avx512vnni`. Full config with paths replaced: `serve-config.json`.

## What moved the numbers on this box
Own four-prompt test (fresh C# source the expert profile had not seen: 17 / 3,241 / 13,519 / 27,566 tokens, 256-token
answers, temperature 1.0, thinking off, one run per row; the base rows were run twice and differ by up to 6 % on
decode and 1-2 % on prompt speed). Prompt / decode in tok/s:

| Setup | 3.2K prompt | 13.5K prompt | 27.6K prompt |
| --- | ---: | ---: | ---: |
| One card, defaults | 221 / 13.4 | 508 / 12.7 | 656 / 13.7 |
| Two cards, defaults | 274 / 16.6 | 440 / 17.0 | 548 / 18.8 |
| Two cards, `--ssd-cache 64` | 331 / 22.0 | 554 / 23.0 | 679 / 25.3 |
| **+ `DS4_BORROW=1`, `DS4_RING_MB=192` (this report)** | **293 / 24.1** | **520 / 25.0** | **648 / 27.9** |
| Same, repeat | 291 / 24.6 | 523 / 25.9 | 646 / 28.8 |
| Two cards, `--ssd-cache 64`, DSpark on (experts on CPU) | 327 / 21.0 | 509 / 21.2 | 634 / 22.2 |

- **RAM store.** The auto size keeps 12 GB back and, with the padded slots, held 3,053 experts (15 GB real) and left
  about 15 GB of RAM idle. `--ssd-cache 64` holds 6,230 experts (31 GB real) at 4 to 5 GB free: +33 to +35 % decode from 4K up.
  72 GB was no better; 90 GB with `DS4_STORE_FLOOR_GB=3` ran RAM to 0.1 GB at load and lost the gain.
- **Two cards.** 2,906 experts in VRAM against 952 on one: decode +13 to +37 %. One card read long prompts 15 to 20 %
  faster (the one-card prompt paths).
- **`DS4_BORROW=1` + `DS4_RING_MB=192` on two cards.** About +600 experts in VRAM (3,525): decode +9 to +14 % from 4K up,
  prompt reading 5 to 12 % slower.
- **DSpark.** Never ahead here: experts on the CPU -5 to -12 %, all on card 0 (`DS4_DSPARK_VRAM=1`) a tie (card 0 fell
  from 1,461 to 551 main experts), 64 hot experts on the card a tie. Drafts kept at temperature 1.0: 45 to 61 %.
- **Prompt reading is disk-bound** on fresh material: with the default store a 13.5K prompt pulled about 195 GB from
  the NVMe at 6.5 GB/s. The suite repeats its prompts, so its later rounds find their experts in the RAM store; that is
  why the suite's 16K figure (989) is above the fresh-prompt figure (520).

## Method and files

- `run1/` to `run3/`: `strata bench run` (standard-v1), a fresh engine before each run. `results.json` is the
  machine-readable result, `outputs.jsonl` holds every request, `README.md` is the page `strata bench report` wrote.
- `chat_template.jinja`: the template of all three runs (`provenance/chat_template.jinja` in their `results.json`).
- Left out, the same in all three runs: the corpus manifest and build record (`terminal/bench/prompts/standard-v1` in
  this repo, same SHA-256) and the runner's `config.json` (context 131,072, 1 slot).
- `serve-config.json`: the Strata serve config, paths replaced.
- `four-prompt-test.csv`: our own test, one line per request, speeds in tok/s from the engine's own timings. All 15
  measured arms are in it, the losing ones too.

## Limits

One machine, n=3; under 5 % is noise. The tool marks all three runs "nonconforming": its 4K and 16K prompts tokenise to
3,014 and 12,072 tokens with this model's tokenizer, outside 2 % of the targets. The four-prompt table is our own test,
one run per row. The suite's hardware record names only the first of the two cards. The power field is set to null in
`results.json`. Strata's `terminal/` folder was the 0.2.41 source with two small local patches: an opt-in reply-limit
switch (not set in this config) and no GPU power polling. The engine is the signed release binary.
