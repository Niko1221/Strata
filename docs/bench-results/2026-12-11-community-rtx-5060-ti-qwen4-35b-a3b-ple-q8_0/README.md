# Community benchmark: RTX 5060 Ti 16 GB / Qwen4-35B-A3B UD-IQ3_XXS + PLE Q8_0

Measured on 2026-12-11 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- CPU: Intel(R) Xeon(R) CPU E5-2699 v3 @ 2.30GHz (18 cores, 36 threads); installed RAM: 62.6 GiB
- Storage: the model files are on `sda`, a SanDisk SSD PLUS 2000GB (SATA). The other devices the tool listed (`sdb` TOSHIBA MQ02ABD100H, `sdc` SanDisk SSD PLUS 1000GB, `nvme0n1` SKHynix HFS256GD9TNG, `zram0`) hold no model file of this run.
- OS: Linux 7.0.0-48-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: 0.2.29 (`2b280a170`); engine 0.1.77, the prebuilt component `strata-q4-lite` `0.1.77-linux-x86_64-cuda-cuda13`, not a source build
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=114.56, pcie=gen3 x8, pstate=P1, temp_c=66
- Background workloads: GNOME desktop and Firefox running; VS Code with a Cline agent (CPU only, no GPU memory)

**Corrections to the generated lines above** (the tool read them from the machine and got two wrong):
the commit is known — `2b280a170` on 0.2.29 — but the tree is a git **worktree** whose `.git` is a gitfile, so the tool
reported "not a git checkout". The tree carries local patches on `terminal/serve/` (streaming tool-call parser only); the
engine binary is the untouched prebuilt component. Background load is the one recorded above, not "not recorded".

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
  table in **Q8_0**. **Every model file here comes from the installer** (`./setup.sh --setup`, model-menu option 12): it
  downloads the GGUF shards and writes `terminal/strata-qwen4-35b-a3b-ud-iq3_xxs.json` and `run-...sh`; Strata's own
  preparation tools then build the files the engine reads, each with a `.prepared.json` beside it —
  `trunk40-UD-IQ3_XXS.gguf` (16.7 GB, `qwen4_split_gguf` v1 from `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf`,
  17,214,963,808 bytes, sha256 `bbec94bf…`) and the pack `packs/qwen4-35b-a3b-ud-iq3_xxs` (`iq_pack` v1, source sha256
  `5803586…`). The installer also supplies the vision encoder `mmproj-BF16.gguf` (run on the CPU), the MTP draft layer
  `mtp-rt`, and the expert routing profile `expert-profile-40x256.bin` (10240 ranked pairs, shipped with the model — not
  hand-made).
- **The only change from the installer's configuration is one `--ple-gguf` path.** The generated JSON pointed that flag
  at `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (11.5 GB, PLE table in Q4_K_XL, 10.7 GiB); this run points it at
  `Qwen4-35B-A3B-PLE-Q8_0.gguf` (21.8 GB, ~21 GiB table), which the installer had also downloaded. A `sed` changed the
  two occurrences (`args` and `args_written`), the original is kept as `strata-...json.bak-ple`, and the swap, its RAM
  cost and the rollback are documented in the operator's `TUTORIAL-PLE-Q8_0.md`. Nothing else in the JSON or in the run
  script was edited. The intent was accuracy, not speed: the table is one quantization step higher, which is why the
  RAM figure differs from a stock install of the same menu choice.
- Context: 131072 tokens; parallel slots: 1; `--kv int8 --kv-resident 32768 --prefill 4096 --max-context 131072
  --vram-reserve-mib 512 --expert-cache auto`; vision on, on the CPU (`mmproj-BF16.gguf`, 0.9 GB).
- PLE residency: `--ple-io ram`, and the 20.3 GiB table is **pinned with mlock** (`ulimit -l unlimited` through
  `limits.conf`; the engine log records `PLE table locked in RAM ... in 68.3 s`). The vendor measured the lock up to
  6% faster in decode (#4671); it is part of this configuration and of the numbers below.
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0.

```text
component:strata-q4-lite --pack qwen4-35b-a3b-ud-iq3_xxs --native trunk40-UD-IQ3_XXS.gguf --native-dense-gguf trunk40-UD-IQ3_XXS.gguf --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --spec 2 --max-context 131072 --kv-resident 32768
```

That line is the install configuration's own argument list. The server resolves the MTP flags at start; the effective
engine arguments of this run are in the standard run's
[`config.json`](../2026-12-11-standard-rtx-5060-ti-20261211T201714Z-fc98bbdc/config.json)
(`--mtp mtp-rt --spec 3 --spec-min-p 0.5`).

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 134.3 (115.5-165.8) | 0.34 (0.33-0.37) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2734.1 (2717.5-2754.6) | not measured | 1.50 (1.48-1.50) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3022.8 (3011.7-3059.3) | not measured | 5.35 (5.29-5.37) |
| agent session, follow-up turns | 15592 (15586-15621) at the last turn | see below | up to 64 | 3 | see below | 137.7 (131.5-160.6) | 1.32 (0.82-2.55) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.4); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 0.81 s (0.78-0.85). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 688.4 | 0.813 | 121.6 |
| 1 | 5708 | 579 | 5129 | 2038.0 | 2.546 | 135.5 |
| 2 | 7242 | 5771 | 1471 | 1486.0 | 1.012 | 143.8 |
| 3 | 10528 | 7297 | 3231 | 2165.0 | 1.52 | 135.9 |
| 4 | 12650 | 10582 | 2068 | 1875.4 | 1.13 | 144.4 |
| 5 | 15621 | 12695 | 2926 | 2265.2 | 1.32 | 135.8 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded by the tool and is listed above by hand. Total time of the suite: 64 s.

Not tested here: long-context recall, coding tasks with tests, image questions, concurrency (`--clients`) and the 32K
prompt (`--long`). The numbers are one configuration measured once, three runs per test; the ranges are run-to-run spread,
not a confidence interval.

**The before/after comparison this report originally listed as missing was measured afterwards**, on the same machine and
day: [`2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q4-k-xl`](../2026-12-11-community-rtx-5060-ti-qwen4-35b-a3b-ple-q4-k-xl/README.md)
is the installer's own configuration (PLE table in Q4_K_XL, 10.7 GiB) and its *A/B* section compares it with this one —
same engine, same settings, `--ple-gguf` the only change. Summary: no measurable speed difference in either direction, and
+9.6 GiB of locked RAM for the Q8_0 table.

Comparability: this is the installer's own model choice (menu option 12) with one flag changed, so a stock install of
that choice on similar hardware should be close except where the larger PLE table costs RAM; a report on a different
trunk quantization (UD-Q4_K_XL, Compact/Balanced `.strata`) is a different configuration and its decode numbers are not
interchangeable with these.

The GPU is a 16 GB card with the experts split between VRAM and RAM: the model's experts are 13.2 GiB, of which
9.61 GiB are resident in VRAM at start and the rest is routed over PCIe **gen3 x8**. Prompt throughput here is therefore
a function of the PCIe link and the expert cache as much as of the kernel speed; a card on a wider or faster link will
not scale by the token rate alone.

## Related standard-benchmark run (draft protocol)

The same machine, day and configuration also ran the draft standard protocol
([`2026-12-11-standard-rtx-5060-ti-20261211T201714Z-fc98bbdc`](../2026-12-11-standard-rtx-5060-ti-20261211T201714Z-fc98bbdc/README.md),
`strata bench run`, `strata-qwen38-thinking-v1-draft.1`): **2 min 32 s** of measured work, status **nonconforming**,
decode **152.6 tok/s** on the short case (median of 3), sanity **11 of 12**. Two facts from it are worth having here:

- The one failed sanity case (I2) returned the **correct** value `[-4, 1, 2, 9]` inside a ```` ```json ```` fence, so the
  model's answer was right and the formatting was not bare JSON. The same failure mode was reported for other Qwen4
  packs (`2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco`).
- Its prompt cases were excluded and the run was labelled nonconforming because the engine reported `cached_tokens`
  for the protocol's word-list prompts — `cache_n` 4060 of 4064 at 4K and 16354 of 16358 at 16K, on the **first**
  repetition as well. The fixtures do carry a unique `[case ...]` tag, so this is the pack's conversation/prefix cache
  matching the repetitive word lists, not prompt reuse by the benchmark. The same prompts sent with a unique tag in
  this community run report 0 reused tokens and measure 2734 tok/s (4K) and 3023 tok/s (16K).

Neither run is a statement about answer quality in general; both are throughput measurements with the small sanity
suite the draft protocol defines.

