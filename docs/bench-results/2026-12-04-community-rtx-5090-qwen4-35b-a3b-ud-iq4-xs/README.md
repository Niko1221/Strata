# Community benchmark on NVIDIA GeForce RTX 5090 (native Windows 11, Qwen4-35B-A3B UD-IQ4_XS)

Measured on 2026-12-04 by MatthewDiSabatino with `terminal/tools/strata_bench.py`, the quick community tool. This is not
the draft standard protocol in [BENCHMARK_PROTOCOL.md](../../BENCHMARK_PROTOCOL.md), which is written for
Qwen3.8-Flash-Next. Each test ran 3 times (the short chat is 3 questions, 3 times each); results are medians with
ranges. Speeds are the engine's own timings; first-token times are measured by the client over HTTP.

The headline configuration (MTP spec 3, PLE table read directly from the SSD) ran twice the same day: on Strata v0.2.27,
and about 23 minutes earlier on v0.2.26 with the same engine binary. Both runs are given. The gap between them is this
machine's run-to-run spread, and it is as large as most of the differences between the other configurations. The
release default, which locks the PLE table in RAM, was stopped by a free-RAM watchdog of mine before its 32K test (see
the notes). A recall check was run separately with `terminal/tools/needle_bench.py`.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5090, 32 GiB (32,607 MiB); PCIe gen5 x16, 57.7 GB/s host to device in the engine's
  probe. The card also drives the desktop: `nvidia-smi` reports driver model WDDM and display active, and read 2,131 and
  2,145 MiB of VRAM in use between runs, with no server running.
- CPU: AMD Ryzen 9 9950X3D (16 cores, 32 threads, AVX-512); RAM: 64 GB installed, 61.4 GiB visible to Windows
- Storage: model files and pack on a Samsung 990 EVO Plus 4 TB (NVMe); Strata itself on a Samsung 970 EVO Plus 2 TB (NVMe)
- OS: Windows 11 Pro 10.0.26300; GPU driver 621.40; CUDA 13.5 (driver)
- Strata: v0.2.27 (tag, commit 117c554a84); the release engine binary `q4_lite` 0.1.74-windows-x86_64-cuda-cuda13 as
  setup downloaded it. The runs marked v0.2.26 used v0.2.26 with the same engine binary file (written by setup before
  those runs; the update to v0.2.27 did not replace it). The result files record the Control version: 0.1.74 is
  v0.2.26 and 0.1.74.2 is v0.2.27 (release stamp commit 596f7f533).
- Background: no game process was running; a second, older Strata install on the same machine was stopped. Before the
  engine started, Windows already had 22.7 GiB (headline run) to 24.0 GiB (PLE-in-RAM run) of RAM in use, from the
  engine's memory-guard line; what used it was not recorded. GPU power limit 450 W (set below the card's 600 W default).

## Model and configuration

- Model: `unsloth/Qwen4-35B-A3B-GGUF` at revision 85a51187d937. Shard 1 `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
  (20,516,282,464 B, sha256 513d029c8c26...) and the shared shard 2 `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`
  (11,520,258,240 B, sha256 419b93856e79...), both matching the pins in `strata_control/qwen4_family.py`.
- Prepared by setup: trunk view `trunk40-UD-IQ4_XS.gguf` 19,922,402,432 B (the quant table in `qwen4_family.py` carries an
  estimate of 20,000,000,000 B for it); pack 819,996,446 B; expert profile 40 x 256; MTP drafter `mtp-rt`
  924,746,657 B, built by setup's BF16 route from `Qwen/Qwen4-35B-A3B` at revision 849378c8db0d.
- Setup: `python terminal/setup.py --yes --no-start --family qwen4-35b-a3b --model UD-IQ4_XS --context 131072 --kv int8 --vision no --mtp on --port 8081 --data-dir <data>`
- Context 131,072 tokens; KV int8 with 32,768 cells per QSA layer resident in VRAM; expert cache auto (10,240 of 10,240
  experts, 16.25 GiB of VRAM); prefill 4096; `--vram-reserve-mib 512` (written by setup); MTP on, `--spec 3
  --spec-min-p 0.5`; no vision. Low-RAM mode not set; 15 CPU pool workers (the engine's default for 16 cores).
- Reasoning: the configuration has `effort` high and `thinking` on; the suite turns thinking off per request, with
  temperature 0 (the tool's defaults). Calibration was not run and experimental speed projection was not enabled:
  neither appears in the configuration or the engine command.
- PLE table: direct reads (`STRATA_PLE_AUTO_RAM=0`) in the headline runs; locked in RAM by the residency policy in the
  "PLE in RAM" run. I changed no other setting. The engine sizes its conversation cache from free RAM at each start,
  so that size differed per run: 5,376 MiB (spec 3, v0.2.26), 5,632 (MTP drafter off), 5,888 (spec 2 and spec 4),
  6,656 (headline, v0.2.27), 1,792 (PLE in RAM) and 6,400 (the recall check).
- `config.json` is the headline run's configuration with paths replaced. Its `args` carry setup's `--spec 2`; the
  server replaces it with `qwen4_mtp_spec` (3) and adds `--mtp`, as the start line below and in
  `engine-log-excerpt.txt` shows. The v0.2.26 spec-3 run has the same start line.

```text
strata.exe --serve --pack <data>\packs\qwen4-35b-a3b-ud-iq4_xs
  --native <data>\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf
  --native-dense-gguf <data>\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf
  --ple-gguf <data>\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  --expert-profile <data>\models\qwen4-35b-a3b\expert-profile-40x256.bin
  --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --max-context 131072 --kv-resident 32768
  --mtp <data>\models\qwen4-35b-a3b\mtp-rt --spec 3 --spec-min-p 0.5
```

## Method

From `terminal/`: `python tools/strata_bench.py --url http://127.0.0.1:8081 --runs 3 --long --out <dir> --quiet`
(`--long` only in the runs with a 32K row). Each JSON's `params.command` records this as
`python tools/strata_bench.py --long`. The tool discards one warm-up chat and a 1K prompt first, and every prompt
carries a unique tag, so the fresh-prompt tests get no help from the conversation cache. All 10,240 experts are resident
from the start (filled from the profile), so there is no expert-cache warm-up to separate.

A small runner of mine (not attached: it only starts and stops processes) did the same for every run: write the run's
configuration with one field changed (or one environment variable set), start
`python serve/server.py --engine strata --config <run config> --port 8081` as a new process (the Windows file cache was
not cleared between runs), wait for `/v1/models`, run the suite, stop the server and wait for the port to close. Load
time is not counted. The server ran inside two wrappers of mine: one that reserves the card for the run, and a
watchdog that checks Windows' free physical RAM every 2 s, stops the server when it falls below 6 GB, and logs free RAM
and the server tree's working set every 30 s. Memory figures below are those 30 s samples, not peaks, in GB of
10^9 bytes; the engine's own lines use GiB. VRAM is from the engine's log.

## Results

Headline: v0.2.27, MTP spec 3, PLE direct. The v0.2.26 run of the same configuration is the "spec 3" row of the next
table.

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 3 questions x 3 | not measured | 370.5 (343.9-500.8) | 0.08 (0.08-0.10) |
| 4K prompt, fresh | 4020 | 0 | 24 cap | 3 | 9176.0 (8712.6-9247.8) | not measured | 0.46 (0.45-0.47) |
| 16K prompt, fresh | 16058 | 0 | 24 cap | 3 | 9710.3 (8826.0-10063.3) | not measured | 1.69 (1.61-1.85) |
| 32K prompt, fresh | 32049 | 0 | 24 cap | 3 | 9947.2 (9934.6-10129.9) | not measured | 3.24 (3.20-3.25) |
| agent session, follow-up turns | 14911 (14900-14930) at the last turn | see below | up to 64 | 3 | see below | 363.4 (246.7-415.3) | 0.37 (0.24-0.60) |

The short-chat range mostly reflects the three questions: medians per question were 457.5, 370.5 and 346.7 tok/s.

Agent session: 70.7 % (70.6-70.7) of the follow-up turns' prompt tokens came from the conversation cache; 5 earlier-turn
tokens were read again per session; first turn first token 0.24 s (0.23-0.26). Run 1, turn by turn:

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 2696.3 | 0.232 | 327.0 |
| 1 | 4997 | 557 | 4440 | 7826.5 | 0.598 | 395.1 |
| 2 | 6527 | 5057 | 1470 | 5610.7 | 0.286 | 369.7 |
| 3 | 9822 | 6590 | 3232 | 7424.8 | 0.47 | 369.7 |
| 4 | 11948 | 9880 | 2068 | 6372.9 | 0.353 | 379.5 |
| 5 | 14930 | 12004 | 2926 | 7375.9 | 0.421 | 363.4 |

Memory: free physical RAM was 42.44 GB before the start, 19.72 GB 30 s after it (working set 22.55 GB) and 16.50 GB at
the end of the suite (working set 25.69 GB). The engine reported 9,767 MiB of VRAM free with everything loaded.

Per-request data: `results.json`. Engine start-up lines: `engine-log-excerpt.txt`. Configuration: `config.json`.

### Other runs

Same machine and model. Each row differs from the "spec 3" (v0.2.26) row in what its Strata, PLE and Drafting
columns show, and also in when it ran (the v0.2.26 rows from 20:26 to 20:35 UTC, the v0.2.27 rows from 20:48 to
20:51 UTC; order and time were not controlled), in conversation-cache size (listed above) and, between the two versions, in the agent
session's text (it reads the repository's docs, which changed; prompt tokens per turn moved by fewer than 30). The
"MTP drafter off" row also has no `--mtp` and no `--spec-min-p` in its command. Prompt rates are medians; decode rates
are medians with ranges.

Drafts accepted is the engine's own "drafts accepted N of M", summed over every request that run's server answered
(warm-ups included; the v0.2.26 spec-3 server also answered the four API checks below). It counts the MTP head's drafts
and the drafts taken from the prompt's own text ("suffix drafts", logged separately); the MTP figure is the total
minus the suffix lines.

| Run | Strata | PLE | Drafting | Chat decode tok/s | 4K prompt tok/s | 16K prompt tok/s | 32K prompt tok/s | Agent decode tok/s | Drafts accepted, all (MTP only) | Data |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| headline | 0.2.27 | direct | MTP, spec 3 | 370.5 (343.9-500.8) | 9176.0 | 9710.3 | 9947.2 | 363.4 (246.7-415.3) | 73.1 % (74.9 %) | `results.json` |
| spec 3 | 0.2.26 | direct | MTP, spec 3 | 344.9 (327.3-455.2) | 8779.2 | 9857.6 | 9732.8 | 332.0 (211.2-392.2) | 72.5 % (74.0 %) | `arms/spec3-v0.2.26.json` |
| PLE in RAM (release default) | 0.2.27 | RAM | MTP, spec 3 | 387.6 (341.6-492.6) | 9235.0 | 10053.2 | stopped (notes) | 383.1 (340.0-420.1) | 72.1 % (73.4 %) | `arms/ple-in-ram-default.json`, `arms/ple-in-ram-log-excerpt.txt` |
| spec 4 | 0.2.26 | direct | MTP, spec 4 | 361.1 (330.4-456.2) | 8731.5 | 9623.6 | not run | 350.9 (294.7-371.7) | 72.8 % (73.0 %) | `arms/spec4-v0.2.26.json` |
| spec 2 | 0.2.26 | direct | MTP, spec 2 | 339.7 (325.1-400.0) | 8917.5 | 9795.0 | not run | 309.3 (248.9-346.4) | 83.1 % (84.1 %) | `arms/spec2-v0.2.26.json` |
| MTP drafter off | 0.2.26 | direct | suffix drafts only, spec 2 | 253.4 (248.1-270.7) | 8884.0 | 9789.1 | not run | 234.8 (211.6-264.5) | 38.0 % (none) | `arms/mtp-off-v0.2.26.json` |

Chat decode per question (median of 3):

| Run | Question 0 | Question 1 | Question 2 |
| --- | ---: | ---: | ---: |
| headline (0.2.27) | 457.5 | 370.5 | 346.7 |
| spec 3 (0.2.26) | 409.5 | 336.2 | 342.6 |
| PLE in RAM (0.2.27) | 476.2 | 387.6 | 353.5 |
| spec 4 (0.2.26) | 436.9 | 359.6 | 342.8 |
| spec 2 (0.2.26) | 394.0 | 337.8 | 336.5 |
| MTP drafter off (0.2.26) | 270.2 | 253.4 | 251.1 |

What this data supports: decoding with the MTP drafter is clearly faster than without it (chat 253 against 340-388,
agent 235 against 309-383). It does not establish an order between spec 2, 3 and 4. They do not rank the same way on
every question, and their differences are smaller than the gap between the two spec-3 runs. It also does not show a
speed difference between PLE in RAM and direct reads, or between v0.2.26 and v0.2.27. The "MTP drafter off" run set
`qwen4_mtp_mode` to off; setup's `--spec 2` stayed in the command, so the engine still drafted from the prompt's own
text. No run had all drafting off. The agent-session cache hit was 70.6-70.8 % in every run.

## Correctness and limitations

- Recall: `needle_bench.py --lengths 32k,64k,120k --depths 10,50,90` on the headline configuration found 9 of 9. The
  tool's lengths are targets: they became 27,728-27,729, 52,838-52,840 and 101,771-101,772 actual prompt tokens
  (3 to 11 s per request). Each length and depth is one request with one code word, thinking off, temperature 0; found
  means the code word appears in the answer. The tool builds its text from documentation and source folders under its
  root; in this install only `serve/` and `tools/` exist under `terminal/`, so the text was Strata's own Python source.
  Data: `needles.json`.
- Earlier the same day (v0.2.26, same engine and settings), four API checks passed, one request each: a short answer
  with thinking on (74 characters of reasoning, then the answer) and off, and a `read_file` tool call with streaming
  off and on. The null content reported in #7913 did not appear with this GGUF build.
- Not run: vision, DFlash2, contexts above 131,072, parallel slots and `--clients`, the suite with thinking on, output
  parity against another runtime, `--vram-reserve-mib 1536`, Linux on the same machine, decoding with all drafting off,
  and repeated runs in a controlled order.
- The GPU state each JSON records was read once, right after its suite ended, at different points of cool-down
  (P1 to P8), so those readings are not comparable between runs. Clocks and temperature during the runs were not
  recorded. Each suite took 27 to 37 s, so this says nothing about sustained load.

## Notes from the submitter

- PLE in RAM, the release default. The residency policy chose `--ple-io ram` with 36.8 GiB of RAM available and locked
  the 10.7 GiB table in 7.2 s; the engine then logged "PLE table lock given back: the lock left 7.0 GiB of RAM for the
  conversation cache". Windows already had 24.0 GiB in use before this engine started. Chat, 4K, 16K and the agent
  session completed. At the 30 s sample free RAM was 7.38 GB (working set 33.73 GB, against 22.55 GB in the direct
  run). After the agent session, the watchdog read 5.74 GB free and stopped the server. The first 32K request was
  reset, and the other two found no server. The engine logged no error and no 32K progress line; its last lines are
  the agent session's conversation-cache park and SSD-spill events. What took the last 1.6 GB is not isolated, and
  whether this run would have completed the 32K test is unknown. I did not rerun it with a lower floor. The engine's
  memory lines and the watchdog's samples are in `arms/ple-in-ram-log-excerpt.txt`. The machine block in this run's JSON
  was read after the server had stopped, which is why its model, engine and context fields are empty. Setup had warned
  that UD-IQ4_XS runs best with about 64 GB of RAM; this machine has 61.4 GiB visible.
- `--vram-reserve`. v0.2.27 adds `--vram-reserve 1536` for .strata builds on strata-q4-lite when the card reports WDDM
  (commit 4af34507a). This run is the GGUF route, whose configuration setup writes with `--vram-reserve-mib 512`. The
  start lines show 512 and no 1536 on both versions, and the engine reported 512 MiB reserved. On this card, which also
  drives the desktop, 9,767 MiB stayed free after load. A reserve of 1536 was not tested.
- Blackwell. Setup printed "RTX 50 / Blackwell (sm_120): the engine is built for it, not run with this model yet". This
  report is such a run. The engine log of these runs has no error line apart from the large-page refusal below.
- Run-to-run spread. The headline (v0.2.27) and the spec-3 run (v0.2.26) have the same engine binary and the same start
  line. Between the two tags, `terminal/serve`, `terminal/strata_control` and `engine` change only the WDDM reserve
  rule above, which this configuration does not take, a setting's help text, and the version stamp. Their medians still
  differ: chat +7.4 %, agent +9.5 %, 4K +4.5 %, 16K -1.5 %, 32K +2.2 % for the later run, and 12 % on one chat question.
  Read differences of this size between runs as noise.
- Large pages: Windows refused them for the 16.25 GiB expert arena (`VirtualAlloc error 1314`; the account does not
  hold the lock-pages privilege), and the engine used 4 KB pages. Not tested with the privilege granted.
- Setup: an earlier setup run, which my own memory limit on the setup process stopped during the trunk-view step, left
  a 6,206,725,248 B `trunk40-UD-IQ4_XS.gguf`. The next setup run reused it, and `iq_pack.py` stopped with "unsupported
  or truncated tensor blk.20.ffn_up_exps.weight". Deleting the file and rerunning setup fixed it.
