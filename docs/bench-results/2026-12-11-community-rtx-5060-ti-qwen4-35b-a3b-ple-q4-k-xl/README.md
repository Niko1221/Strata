# Community benchmark: RTX 5060 Ti 16 GB / Qwen4-35B-A3B UD-IQ3_XXS + PLE Q4_K_XL (setup default)

Measured on 2026-12-11 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2699 v3 @ 2.30GHz (18 cores, 36 threads); installed RAM: 62.6 GiB
- Storage: the model files are on `sda`, a SanDisk SSD PLUS 2000GB (SATA). The other devices the tool listed (`sdb` TOSHIBA MQ02ABD100H, `sdc` SanDisk SSD PLUS 1000GB, `nvme0n1` SKHynix HFS256GD9TNG, `zram0`) hold no model file of this run.
- OS: Linux 7.0.0-48-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: 0.2.29 (`2b280a170`); engine 0.1.77, the prebuilt component `strata-q4-lite` `0.1.77-linux-x86_64-cuda-cuda13`, not a source build
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=108.03, pcie=gen3 x8, pstate=P1, temp_c=55
- Background workloads: GNOME desktop and Firefox running; VS Code with a Cline agent (CPU only, no GPU memory)

**Corrections to the generated lines above** (the tool read them from the machine and got two wrong): the commit is
known — `2b280a170` on 0.2.29 — but the tree is a git **worktree** whose `.git` is a gitfile, so the tool reported "not a
git checkout". The tree carries local patches on `terminal/serve/` (streaming tool-call parser only); the engine binary
is the untouched prebuilt component. Background load is the one recorded above, not "not recorded".

### CPU, memory and the PCIe link (detail the generated block does not carry)

| Part | What it is |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB, compute capability 12.0, 180 W power limit, max graphics clock 3090 MHz, driver 595.112.07, CUDA 13.2. The engine gave 9.36 GiB of VRAM to the expert cache (7264 slots) and reported 771 MiB free after the cache was written. |
| PCIe link | The card is a **PCIe 5.0 x8** part (GB206-300, NVIDIA's spec), but this host is a Xeon E5 v3 platform that tops out at **Gen3**, so the link negotiates **Gen3 x8**: `nvidia-smi` read `link.gen.current 3`, `width.current 8` while the engine was loading, and its Gen1 x8 reading when the card is idle is ASPM downclocking, not the working link. Gen3 x8 allows 7.88 GB/s and the engine's own probe measured **6.9 GB/s** host-to-device, 88 % of the ceiling - so the card runs at **a quarter of its interface** (Gen5 x8 would be 32 GB/s). |
| CPU | Intel Xeon E5-2699 v3: 18 cores / 36 threads, one socket, one NUMA node, 2.3 GHz base (lscpu reports 1.2-3.6 GHz), 45 MiB L3, 18 x 256 KiB L2, AVX2 but **no AVX-512**. It also runs the vision encoder (mmproj, 16 threads) and the engine's host-side work. |
| RAM | 64 GB, i.e. 2 x 32 GB Samsung M393A4K40BB2-CTD DDR4 **ECC RDIMM**, rated 2667 MT/s but **running at 2133 MT/s** (the E5 v3 ceiling), one module in each of two bank groups (`NODE 1`, `NODE 2`), i.e. two of the platform's four channels: ~34 GB/s theoretical instead of ~68. 20.3 GiB of it holds the pinned PLE table and 13.2 GiB the expert arena. |
| Storage | SanDisk SSD PLUS 2000GB, SATA 3.2 at 6.0 Gb/s (SATA III, ~550 MB/s class), holding the 16.7 GB trunk, the PLE file and the pack. |

**What each part shows up in** (reasoning from the engine's own counters, not isolated experiments - one machine cannot separate CPU from memory bandwidth):

- **Decode**, the 134-138 tok/s above: GPU compute plus the **95.7-97.8 %** of expert lookups the engine served from the 9.36 GiB VRAM cache in these runs; the 2.2-4.3 % misses are what put the link and the RAM on the path. Nothing is CPU-bound, which is why a 2.3 GHz Haswell with half the memory channels populated does not visibly lose decode against faster hosts.
- **Prompt/prefill**, 2734-3037 tok/s: 16358 tokens at 3037 tok/s is 5.39 s, which is exactly the 5.35 s first-token time - the prompt read *is* the latency. This is where PCIe and RAM bandwidth matter most, because every miss crosses them; a Gen4 x8 slot would double that path's width and a Gen5 x8 slot quadruple it.
- **PLE lock**, 68.3 s for the 21.8 GB table (~320 MB/s) and 34.0 s for the 11.5 GB one (~338 MB/s): disk-bound, i.e. the SATA SSD. That is the clearest single-part contribution in this dataset.
- **Capacity, not speed**, is what the RAM partly decides here: 20.3 GiB locked plus a 13.2 GiB arena leaves about 11 GiB free, and the Q4_K_XL partner table frees 9.6 GiB of that.

## Model and configuration

- Model and quantization: `Qwen4-35B-A3B`, `UD-IQ3_XXS` trunk (40 layers, 256 experts per layer) with the PLE/engram
  table in **Q4_K_XL** — this is the configuration `./setup.sh --setup` generated (model-menu option 12), **unmodified**;
  the PLE file is `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (11.5 GB), the one the installer chose. Every model file
  here comes from the installer: it downloaded the GGUF shards and wrote the config and the run script, and Strata's own
  preparation built the files the engine reads (`trunk40-UD-IQ3_XXS.gguf` via `qwen4_split_gguf` from
  `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf`, sha256 `bbec94bf…`; the pack `packs/qwen4-35b-a3b-ud-iq3_xxs` via
  `iq_pack`), with `mmproj-BF16.gguf` (vision, on the CPU), `mtp-rt` (MTP draft layer) and the shipped expert profile
  `expert-profile-40x256.bin` (10240 ranked pairs).
- **This run is the baseline of an A/B with the Q8_0 PLE table**: the companion report
  [`2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q8_0`](../2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q8_0/README.md)
  is the same machine, day, engine and configuration with **one** change — `--ple-gguf` pointing at
  `Qwen4-35B-A3B-PLE-Q8_0.gguf` (21.8 GB, ~21 GiB table) instead of this 10.7 GiB Q4_K_XL table. The comparison is at the
  end of this page.
- Context: 131072 tokens; parallel slots: 1; `--kv int8 --kv-resident 32768 --prefill 4096 --max-context 131072
  --vram-reserve-mib 512 --expert-cache auto`; vision on, on the CPU.
- PLE residency: `--ple-io ram`, and the 10.7 GiB table is **pinned with mlock** (`ulimit -l unlimited` through
  `limits.conf`, an OS setting; both runs of the A/B have it, so it is not a variable between them).
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0.

```text
component:strata-q4-lite --pack qwen4-35b-a3b-ud-iq3_xxs --native trunk40-UD-IQ3_XXS.gguf --native-dense-gguf trunk40-UD-IQ3_XXS.gguf --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --spec 2 --max-context 131072 --kv-resident 32768
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 138.0 (114.3-163.7) | 0.35 (0.32-0.38) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2774.1 (2718.1-2812.2) | not measured | 1.47 (1.45-1.50) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3037.1 (2997.5-3080.3) | not measured | 5.32 (5.25-5.39) |
| agent session, follow-up turns | 15580 (15579-15618) at the last turn | see below | up to 64 | 3 | see below | 139.2 (119.5-158.1) | 1.34 (0.83-2.43) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 0.80 s (0.79-0.86). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 710.7 | 0.786 | 131.4 |
| 1 | 5686 | 557 | 5129 | 2220.1 | 2.344 | 119.5 |
| 2 | 7211 | 5741 | 1470 | 1780.7 | 0.849 | 127.5 |
| 3 | 10494 | 7263 | 3231 | 2113.8 | 1.555 | 133.7 |
| 4 | 12616 | 10548 | 2068 | 2017.2 | 1.057 | 154.8 |
| 5 | 15580 | 12654 | 2926 | 2256.1 | 1.325 | 134.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## A/B: PLE table Q4_K_XL (the setup default) vs Q8_0

Same machine, same day, same engine component, same configuration — **one flag differs**, `--ple-gguf`. Both runs pin the
table with mlock and both were started fresh by the tool. The Q8_0 column is the companion report
[`2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q8_0`](../2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q8_0/README.md);
its draft-standard companion is
[`2026-12-11-standard-rtx-5060-ti-20261211T201714Z-fc98bbdc`](../2026-12-11-standard-rtx-5060-ti-20261211T201714Z-fc98bbdc/README.md),
and this run's is
[`2026-12-11-standard-rtx-5060-ti-20261211T231858Z-d98647ea`](../2026-12-11-standard-rtx-5060-ti-20261211T231858Z-d98647ea/README.md).

| Metric (median, range, n) | PLE **Q4_K_XL** (this run) | PLE **Q8_0** | Difference |
| --- | --- | --- | --- |
| short chat decode tok/s | 138.0 (114.3-163.7) n=9 | 134.3 (115.5-165.8) n=9 | +2.8 % |
| short chat first token s | 0.35 (0.32-0.38) n=9 | 0.34 (0.33-0.37) n=9 | — |
| 4K fresh prompt tok/s | 2774.1 (2718.1-2812.2) n=3 | 2734.1 (2717.5-2754.6) n=3 | +1.5 % |
| 4K first token s | 1.47 (1.45-1.50) n=3 | 1.50 (1.48-1.50) n=3 | — |
| 16K fresh prompt tok/s | 3037.1 (2997.5-3080.3) n=3 | 3022.8 (3011.7-3059.3) n=3 | +0.5 % |
| 16K first token s | 5.32 (5.25-5.39) n=3 | 5.35 (5.29-5.37) n=3 | — |
| agent session decode tok/s | 139.2 (119.5-158.1) n=15 | 137.7 (131.5-160.6) n=15 | +1.1 % |
| agent session cache hit % | 71.26 (71.26-71.30) | 71.28 (71.27-71.35) | — |
| draft standard, short decode | 154.3 (138.5-158.6) n=3 | 152.6 (133.7-163.0) n=3 | +1.1 % |
| draft standard, sanity | 10 of 12 | 11 of 12 | see below |
| PLE table in RAM (engine log) | 10.7 GiB | 20.3 GiB | **+9.6 GiB resident, locked** |
| PLE lock, table read cold from the SSD | 34.0 s | 68.3 s | 2x |
| PLE lock, table warm in the page cache | 0.8 s | 1.6 s | 2x |

**Reading it.** Every throughput difference above is inside the run-to-run spread (the agent decode range spans 119-158
tok/s in both columns, and single runs move by 10 %), so this sample shows **no measurable speed cost or gain from the
larger table** — expected, since the PLE rows are read once per token and both tables are resident in RAM. What the swap
really costs is RAM: 9.6 GiB more, locked, plus double the time to pin the table on a cold read. The 16K prompt of the
draft standard run was measured once (3011.4 tok/s, `n=1`) because the other repetitions were excluded by the cache
accounting described in that report.

**The sanity difference is formatting, not recall.** This run failed I2 and R4; the Q8_0 run failed only I2. Both failures
here answered the **correct** value inside a ```` ```json ```` fence (R4: `{"north": "N-124", "south": "S-875"}`), and the
Q8_0 run happened to answer R4 as bare JSON. With the protocol's temperature 1.0 and one sample per case, that is a
formatting coin-flip, not evidence that one table recalls better. Also worth knowing before anyone builds a quality A/B on
these files: the two tables do not hold the same row count — the engine logs 160,003,584 rows for this Q4_K_XL file and
160,003,086 for the Q8_0 one.

**One environmental difference, disclosed.** For this run's quick pass the engine declined `MADV_HUGEPAGE` on its 13 GiB
host arena ("only 3 GiB of free 2 MiB blocks ... compaction would stall the load", #2126), while the Q8_0 quick pass and
both draft-standard runs requested it. That is a host-memory condition, not a setting, and it widens the noise of this
column rather than flattering it; the standard pair is free of it (both requested).

**What this does and does not settle.** For the question "does the Q8_0 table cost speed on this machine", the answer here
is no, within noise. For "does it improve answers", this suite cannot say: 12 short cases at temperature 1.0 are not a
quality benchmark, and the one difference found is a JSON-fence habit. A real A/B for accuracy needs the long-context recall
and coding checks (see *Not tested* below) on both files.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded by the tool and is listed above by hand. Total time of the suite: 63 s.

Not tested here: long-context recall, coding tasks with tests, image questions, concurrency (`--clients`) and the 32K
prompt (`--long`). The numbers are one configuration measured once, three runs per test; the ranges are run-to-run spread,
not a confidence interval.

The GPU is a 16 GB card with the experts split between VRAM and RAM: the model's experts are 13.2 GiB, of which 9.6-9.8 GiB
are resident in VRAM at start and the rest is routed over PCIe **gen3 x8**. Prompt throughput here is therefore a function
of the PCIe link and the expert cache as much as of the kernel speed.
