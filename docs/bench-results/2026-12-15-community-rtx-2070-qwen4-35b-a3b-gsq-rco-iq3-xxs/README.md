# Community benchmark on NVIDIA GeForce RTX 2070

Measured on 2026-12-15 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: the suite checks no answer; a hidden-word recall check is in the notes below.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 2070, 8 GiB VRAM
- CPU: Intel(R) Xeon(R) W-2135 CPU @ 3.70GHz (6 cores, 12 threads); installed RAM: 46.8 GiB; storage: zram0; nvme0n1 SAMSUNG MZVLQ512HBLU-00B00 nvme
- OS: Linux 7.3.7-arch1-1; GPU driver: 620.85.02; CUDA (driver supports up to): 13.5; engine built for CUDA 13.0
- Strata: project ?, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=175.00, power_draw_w=154.32, pcie=gen3 x16, pstate=P2, temp_c=60.47
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_xxs
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata --pack qwen4-35b-a3b-gsq-rco-iq3_xxs --native trunk40-GSQ-RCO-IQ3_XXS.gguf --native-dense-gguf trunk40-GSQ-RCO-IQ3_XXS.gguf --ple-gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --spec 2 --max-context 262144 --kv-resident 4096 --ple-io direct
```

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 65.9 (60.3-73.6) | 0.66 (0.62-0.76) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1307.7 (1271.0-1310.1) | not measured | 3.10 (3.10-3.19) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1360.6 (1355.8-1370.0) | not measured | 11.84 (11.76-11.88) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1343.6 (1340.8-1347.5) | not measured | 23.90 (23.83-23.95) |
| agent session, follow-up turns | 9041 (9016-9043) at the last turn | see below | up to 64 | 3 | see below | 88.1 (65.6-97.5) | 1.71 (1.49-1.85) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.9 % (70.7-70.9); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 1.15 s (1.12-1.17). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 497.1 | 1.125 | 77.7 |
| 1 | 2227 | 587 | 1640 | 1120.1 | 1.491 | 68.2 |
| 2 | 3931 | 2290 | 1641 | 992.6 | 1.68 | 97.5 |
| 3 | 5635 | 3994 | 1641 | 999.8 | 1.67 | 88.5 |
| 4 | 7339 | 5698 | 1641 | 976.4 | 1.708 | 95.6 |
| 5 | 9043 | 7402 | 1641 | 966.1 | 1.727 | 85.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 185 s.

## Notes from the submitter

**What is new here:** a plain RTX 2070 (8 GiB, sm_75; not the SUPER of #9731) on the official release engine 0.1.77, measured four times on one fresh engine each: the install's own settings; the same with `STRATA_BF16_TC=1`; the lever set of #9731 without `--expert-profile-save`; and that set with `STRATA_BF16_TC=1`; plus a hidden-word recall check on the two install-setting runs. In every run the engine logs `prompt kernels: every chunk runs 40 of 40 layers on the FP16 path` (#8970) and `CPU expert kernels: AVX-2`. The earlier [2026-09-30-tc-gemv-sm75](../2026-09-30-tc-gemv-sm75/README.md) is a kernel benchmark on the same card (BF16 GEMV on the FP16 tensor cores, measured slower for decode), not a model run.

- **Machine:** HP Z4 G4, Intel Xeon W-2135 (6 cores, 12 threads; AVX-512F/CD/BW/DQ/VL, no AVX-VNNI), 46.8 GiB of RAM, RTX 2070 with 8 GiB of VRAM at the 175 W power limit `nvidia-smi` reports (the card's default limit was not read), PCIe gen3 x16 (12.3 GB/s host to device measured by the engine at every start, the engine's own decimal figure; at rest `nvidia-smi` reports gen1), Samsung MZVLQ512HBLU NVMe, btrfs; Arch Linux, kernel 7.3.7, driver 620.85.02. Memory sizes in this report are GiB. A desktop session (compositor, a browser) was running; it held 362-530 MiB of the card just before the four engines started. This machine's model service was stopped for the runs, and no other compute program used the GPU.
- **Software:** Strata Terminal 0.1.78 (commit `3c18849`); official release `q4_lite` engine 0.1.77, `0.1.77-linux-x86_64-cuda-cuda13` (`BUILD.json`: archs 75;86;89;120, CUDA 13.0; sha256 of `strata` `3add5eaac248f1c29ed9f5f6b68484511015993ec2aa702b3992d31c0bab0ade`). The server and `tools/strata_bench.py` are that Terminal's; the suite's file is identical to `main` at `99c01cf00`.
- **Model:** `Qwen4-35B-A3B` GSQ-RCO IQ3_XXS as a native-experts pack: the two shards `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` and `-00002-of-00002.gguf`; the Terminal's `qwen4_split_gguf.py` made `trunk40-GSQ-RCO-IQ3_XXS.gguf` (15,051,128,128 bytes, digest `65861b2a10fe02f1754f9a1704ea08dd1a8320e2165a8b91cd177462c3ee694c`), `qwen4_mtp_rt.py` the `mtp-rt-blk40` drafter and `iq_pack.py` the pack `qwen4-35b-a3b-gsq-rco-iq3_xxs`; the second shard is the PLE table (`--ple-io direct`). The expert profile is the one the setup wrote when it made the pack (`expert-profile-40x256.bin`, 81,944 bytes, 2026-12-08 23:45:13, the same second as the pack's manifest; the engine reads 10,240 ranked pairs from it); none of these runs rewrote it. Picture reading is on (`--vision`): the vision encoder `mmproj-BF16.gguf` (the file `mmproj-Qwen4-35B-A3B-BF16.gguf`) with its tower on the CPU (`strata-vision`, 6 threads); the suite sends no picture, so it is loaded and never used. The repository and revision the shards came from are not recorded on this machine (the GGUF headers carry no source URL): `general.name = Qwen4 35B A3B GSQ-RCO` and the file names are what identifies them.
- **The engine's real command line:** the Terminal does not pass the configuration's `--spec 2` through. It removes `--spec` and `--spec-min-p` from the arguments and appends the drafter's flags, `--mtp <model folder>/mtp-rt-blk40 --spec 3 --spec-min-p 0.5`, with 3 the configuration's `qwen4_mtp_spec` (`terminal/serve/qwen4_kind.py`). So all four runs drafted alike, the two whose launch line carries its own `--spec 3 --spec-min-p 0.5` included: each run's `results.json` has `qwen4_mtp_spec: 3` and `qwen4_mtp_mode: "on"` under `machine.config`, and `drafting: "mtp"`, `mtp_max: 3`, `spec_min_p: "0.50"` under `machine.engine_info`; the four runs offered 701 / 705 / 695 / 705 drafts over the nine chat requests and accepted 465 / 447 / 455 / 466.
- **The #9731 runs** have, on top of the configuration, `--max-context 131072 --prefill 6144 --kv-resident 16384 --vram-reserve-mib 128 --ram-keep-gib 4.00 --prompt-cache 3 --prompt-cache-spread --prompt-cache-tail --conversation-cache-mib 4096 --conversation-cache-min-free-mib 4096` (the server adds `--conversation-cache-min-tokens 1024`) and the environment `STRATA_SM75_PERF=1 STRATA_SM75_EXP=1 STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_SIGNAL=copy STRATA_PIN_RESERVE_MIB=400 STRATA_RESIDENT_HEADROOM_GIB=4.50`; the fourth run adds `STRATA_BF16_TC=1`. The one lever of #9731 not used is `--expert-profile-save`: it is in neither configuration, and the suite removes it from any configuration before it starts the server (`without_profile_save` in `terminal/tools/strata_bench.py`). Every `STRATA_*` variable was removed from the environment before each run, so a run had exactly the ones named for it. The suite records no environment in `results.json`; this line is the record.
- **Placement (`machine.engine_info` of each run's `results.json`, and the engine's start-up lines):** `expert_slots` 2,360 / 2,313 / 2,789 / 2,639 experts in VRAM (`expert_cache_mib` 2,661 / 2,607 / 3,144 / 2,975), `vram_free_mib` 701 / 671 / 301 / 302 with everything loaded; `arena_mib` 11,548 (the expert arena read through the file cache), `pool_workers` 5 and `pcie_frac` 0.35, the same in all four; the drafter 542 MiB of VRAM; K/V for 4,096 of 262,144 cells per QSA layer in VRAM (2.58 GiB of pinned RAM) in the two install-setting runs and 16,384 of 131,072 cells (1.29 GiB) in the two #9731 runs.

### The commands as run

`<home>` is the home folder, as `results.json` writes it. The environment of a run was the shell's with every `STRATA_*` variable removed, then the ones written before its command; the suite started and stopped each server itself.

```sh
T=<home>/.local/share/strata/terminal/0.1.78; B=<home>/projects/strata-src/tu106/upstream/bench
N=<home>/projects/strata-src/tu106/e2e/benchroot/tools/needle_bench.py
$T/python/bin/python3.12 $T/tools/strata_bench.py --config $B/rel-default/rel-default.config.json --port 8095 --long --out $B/rel-default/suite
STRATA_BF16_TC=1 $T/python/bin/python3.12 $T/tools/strata_bench.py --config $B/rel-bf16/rel-bf16.config.json --port 8095 --long --out $B/rel-bf16/suite
STRATA_SM75_PERF=1 STRATA_SM75_EXP=1 STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_SIGNAL=copy STRATA_PIN_RESERVE_MIB=400 STRATA_RESIDENT_HEADROOM_GIB=4.50 $T/python/bin/python3.12 $T/tools/strata_bench.py --config $B/rel-theirs/rel-theirs.config.json --port 8095 --long --out $B/rel-theirs/suite
STRATA_SM75_PERF=1 STRATA_SM75_EXP=1 STRATA_ADAPT_OVERLAP=1 STRATA_ADAPT_SIGNAL=copy STRATA_PIN_RESERVE_MIB=400 STRATA_RESIDENT_HEADROOM_GIB=4.50 STRATA_BF16_TC=1 $T/python/bin/python3.12 $T/tools/strata_bench.py --config $B/rel-theirs-bf16/rel-theirs-bf16.config.json --port 8095 --long --out $B/rel-theirs-bf16/suite
$T/python/bin/python3.12 $T/serve/server.py --engine strata --config $B/rel-default/needle.config.json --port 8096
$T/python/bin/python3.12 $N --url http://127.0.0.1:8096 --lengths 32k --depths 10,50,90 --out $B/rel-default/needle.json
$T/python/bin/python3.12 $T/serve/server.py --engine strata --config $B/rel-bf16/needle.config.json --port 8096
STRATA_BF16_TC=1 $T/python/bin/python3.12 $N --url http://127.0.0.1:8096 --lengths 32k --depths 10,50,90 --out $B/rel-bf16/needle.json
```

The last four lines are the recall check: a server started for each of the first two runs and stopped after it. The configuration files are this report's `config.json` files (under `variants/` for runs 2 to 4), the needle ones being the same with another `log` and `port`; `$N` is the copy of `terminal/tools/needle_bench.py` that ran (see the recall section).

### Settings compared on this card (same suite, same machine; median, lowest-highest over the requests)

Each run is `tools/strata_bench.py --long`, the suite starting the server on a fresh engine, 3 runs per test, thinking off, temperature 0. Folders under [variants/](variants/) hold each run's own `README.md`, `results.json`, `engine-log-excerpt.txt` and `config.json`, as the suite and the run left them apart from the line that says which variant a README is. `config.json` is the configuration file the suite was given, with the home folder written as `<home>`; the one at the top is this run's.

| Run | Experts in VRAM | Chat decode tok/s | Chat first token s | 4K prompt tok/s | 16K prompt tok/s | 32K prompt tok/s | 32K first token s | Agent decode tok/s | Agent first token s | Suite |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| **Install settings (this report)** | 2,360 | 65.9 (60.3-73.6) | 0.66 (0.62-0.76) | 1307.7 (1271.0-1310.1) | 1360.6 (1355.8-1370.0) | 1343.6 (1340.8-1347.5) | 23.90 (23.83-23.95) | 88.1 (65.6-97.5) | 1.71 (1.49-1.85) | 185 s |
| [+ `STRATA_BF16_TC=1`](variants/bf16-tc/) | 2,313 | 60.3 (44.7-69.5) | 0.73 (0.66-0.84) | 1588.1 (1546.7-1611.0) | 1748.7 (1744.9-1751.3) | 1734.5 (1710.2-1740.5) | 18.52 (18.46-18.79) | 92.2 (68.1-101.4) | 1.36 (1.18-1.41) | 155 s |
| [#9731 levers, without `--expert-profile-save`](variants/issue-9731/) | 2,789 | 66.3 (63.3-77.8) | 0.64 (0.59-0.73) | 1266.5 (1230.3-1287.3) | 1383.6 (1376.0-1415.8) | 1373.2 (1371.7-1389.1) | 23.38 (23.11-23.43) | 100.7 (70.8-110.0) | 1.68 (1.47-1.75) | 179 s |
| [#9731 levers without `--expert-profile-save`, + `STRATA_BF16_TC=1`](variants/issue-9731-bf16-tc/) | 2,639 | 67.2 (62.4-80.6) | 0.64 (0.59-0.71) | 1630.3 (1578.0-1637.5) | 1834.2 (1823.1-1836.2) | 1828.7 (1819.6-1831.5) | 17.57 (17.54-17.65) | 101.4 (71.1-108.5) | 1.35 (1.16-1.38) | 146 s |

- **`STRATA_BF16_TC=1` moves prompt reading:** +21 / +29 / +29 % in the medians at 4K / 16K / 32K on the install settings and +29 / +33 / +33 % on the #9731 levers, no range overlapping its partner; the first token of a 32K prompt goes from 23.90 to 18.52 s and from 23.38 to 17.57 s, that of an agent turn from 1.71 to 1.36 s and from 1.68 to 1.35 s.
- **Short-chat decode does not separate the four runs:** nine requests each, 44.7-80.6 tok/s over all of them. The install pair moved down (65.9 to 60.3 tok/s) and the #9731 pair up (66.3 to 67.2). One run per setting: these numbers do not say whether the switch moves short-chat decode.
- **The #9731 levers without the switch** (third row against the first): prompt reading 3.2 % slower at 4K (1266.5 against 1307.7 tok/s, the ranges overlapping) and 1.7 % and 2.2 % faster at 16K and 32K (1383.6 against 1360.6, 1373.2 against 1343.6, the ranges apart); chat inside each other's ranges; agent decode median 88.1 to 100.7 tok/s (the ranges 65.6-97.5 and 70.8-110.0 overlap). 429 more experts in VRAM: the engine found 3.62 GiB free against 3.52 before it sized the cache and reserved 128 against 512 MiB, so about 340 of them (384 MiB at about 1.13 MiB a slot) come from the reserve and the rest from the 0.10 GiB more that was free. `--kv-resident 16384` removes the 14 `KV streaming ... OVERFLOW (too few resident cells)` lines per suite run that the 4,096-cell runs log. The agent session is the suite's `generated` corpus (about 9.0K tokens at the last turn); #9731's ran `repo_docs` (about 15.6K), so the agent rows are not comparable with that issue's.
- **The expert cache is `auto`, so it is not one size.** The engine sizes it from the VRAM free when it starts; the card's use just before the four starts was 387, 379, 362 and 530 MiB (desktop included). Each `STRATA_BF16_TC=1` run began with fewer experts in VRAM than its partner: 2,360 to 2,313 and 2,789 to 2,639. The second drop lines up with the desktop (168 MiB more held before the fourth start; the engine found 3.46 GiB free against 3.62). The first does not (8 MiB less held before the second start, yet 3.47 GiB free against 3.52: 51 MiB, 47 slots): no line of the engine log names the switch, so it cannot be ruled out for those 47 slots. In the two servers of the recall check the order was the other way (2,233 and 2,265 experts).
- **What the engine log does not say:** no line of any of the four engine logs names `STRATA_BF16_TC`, `STRATA_SM75_PERF` or `STRATA_SM75_EXP`. That the first was at work rests on its name being in the release binary and on the speed change. Whether the Turing kernel series (`STRATA_SM75_PERF`, `STRATA_SM75_EXP`) was at work on 0.1.77 these runs do not show (`docs/DETAILS.md` says it is on by default since 0.2.23); #9731 measured those two neutral on engine 0.1.79.

### Recall (a hidden word at 28.7K tokens)

The last four commands above, one server started for each of the first two runs and stopped afterwards, thinking off, temperature 0, at most 40 new tokens. The copy that ran, `$N`, is a local copy of `terminal/tools/needle_bench.py`: its sha256 is `eb55ad42a0846057e20a2f0ca53112502dd78f5407bf8470b82b2a16698945d2`, and `git show origin/main:terminal/tools/needle_bench.py` (99c01cf00) differs from it in nothing. `32k` is the tool's target (32,112 tokens at its 3.2 characters per token); the server tokenized the text to 28,675 and 28,676 prompt tokens, so this is a 28.7K-token check, not a 32K one. These two servers sized their own caches when they started: 2,233 and 2,265 experts in VRAM (2.46 and 2.49 GiB), 684 and 683 MiB free with everything loaded; `nvidia-smi` read 7,195 and 7,196 MiB in use on the card with them loaded (desktop included).

| Run | Depth | Prompt tokens | Seconds | Result | Word | Answer |
| --- | ---: | ---: | ---: | --- | --- | --- |
| install settings | 10 % | 28,675 | 24.8 | found | meadow-copper-504 | meadow-copper-504 |
| install settings | 50 % | 28,675 | 24.4 | found | falcon-quartz-940 | falcon-quartz-940 |
| install settings | 90 % | 28,676 | 24.6 | found | willow-cobalt-696 | willow-cobalt-696 |
| + `STRATA_BF16_TC=1` | 10 % | 28,675 | 19.9 | found | meadow-copper-504 | meadow-copper-504 |
| + `STRATA_BF16_TC=1` | 50 % | 28,675 | 19.5 | found | falcon-quartz-940 | falcon-quartz-940 |
| + `STRATA_BF16_TC=1` | 90 % | 28,676 | 19.6 | found | willow-cobalt-696 | willow-cobalt-696 |

No error, nothing skipped; one pass per run, so 3 of 3 says nothing about a miss rate, and the check is recall on these inputs only. `docs/OLDER_GPUS.md` reports `STRATA_BF16_TC=1` at +20-34 % prompt throughput on one Quadro RTX 8000 and changed replies in 3 of 9 paired requests; the six words here came back with and without the switch, which says no more than that these six recall checks did not change. Per-request data: `needles.json` and [variants/bf16-tc/needles.json](variants/bf16-tc/needles.json).

### Not measured

`--expert-profile-save`, the one lever of #9731 not used; the hidden-word check on the two #9731 runs; other lengths; a second run of any setting; `--clients`; the standard benchmark (`strata bench run`); answer quality beyond the six hidden words; RAM in use while serving; a clock or power trace; whether the 175 W limit is the card's default.
