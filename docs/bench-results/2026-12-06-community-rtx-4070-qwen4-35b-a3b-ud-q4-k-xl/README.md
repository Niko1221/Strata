# Community benchmark on NVIDIA GeForce RTX 4070

Measured on 2026-12-06 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4070, 12 GiB VRAM
- CPU: AMD Ryzen 7 <host> 8-Core Processor (8 cores, 16 threads); installed RAM: 61.0 GiB; storage: nvme1n1 Samsung SSD 970 EVO 500GB nvme; nvme0n1 Samsung SSD 980 500GB     nvme
- OS: Linux 7.0.0-44-generic; GPU driver: 620.70.06; CUDA (driver supports up to): 13.5
- Strata: project ?, commit not a git checkout; engine 0.1.75.1
- GPU detail (after the run, near idle): power_limit_w=200.00, power_draw_w=194.93, pcie=gen4 x16, pstate=P2, temp_c=56.18
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 132.6 (130.6-152.7) | 0.26 (0.25-0.30) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 4194.1 (4162.8-4200.6) | not measured | 0.97 (0.97-0.98) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 4581.7 (4576.9-4605.5) | not measured | 3.52 (3.51-3.53) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 4571.1 (4526.3-4597.1) | not measured | 7.04 (7.00-7.11) |
| agent session, follow-up turns | 9015 (9014-9015) at the last turn | see below | up to 64 | 3 | see below | 242.8 (142.5-258.4) | 0.57 (0.49-0.59) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.51 s (0.44-0.54). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1266.5 | 0.443 | 133.7 |
| 1 | 2199 | 559 | 1640 | 3391.9 | 0.496 | 145.6 |
| 2 | 3903 | 2262 | 1641 | 3041.7 | 0.552 | 244.6 |
| 3 | 5607 | 3966 | 1641 | 2920.4 | 0.575 | 242.8 |
| 4 | 7311 | 5670 | 1641 | 2893.2 | 0.581 | 244.6 |
| 5 | 9015 | 7374 | 1641 | 2825.9 | 0.595 | 248.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 62 s.

## Notes from the submitter

**What is new here:** the first Qwen4-35B-A3B report on a 12 GB card, made with the released installer (no source build), with an MTP on/off and draft-depth comparison on that card and a 454-question answer-quality check across five Qwen4 builds ([quality/](quality/README.md)).

- **Machine:** Ryzen 7 7800X3D (the CPU name above is masked because it matched the host name), 64 GB DDR5 (61 GiB usable), RTX 4070 12 GB at its stock 200 W limit, PCIe gen4 x16 (26.9 GB/s measured by the engine at start), Ubuntu 26.04.1, kernel 7.0.0-44, driver 620.70.06. Headless box; nothing else used the GPU during the runs. The server is also used by a chat bot, which was idle during the runs (one stray request cannot be fully excluded).
- **Software:** Strata 0.2.28 release (control 0.1.75.0), release `q4_lite` engine 0.1.75.1 (`linux-x86_64-cuda-cuda13`), installed with `strata install --family qwen4-35b-a3b --model UD-Q4_K_XL --vision no`. Setup downloaded Unsloth's `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` + `-00002-of-00002.gguf` (SHA-256 checked by setup; base model card revision `849378c8db0d4537b7c6731738147378729d8920`) and prepared `trunk40.gguf` (1021 tensors, MTP layer left out), the `iq_pack.py --compat-bf16` pack and the uniform 40x256 expert profile itself. `--mtp on` at launch uses the prepared `mtp-rt` drafter (native Q8_0, 928 MiB of VRAM).
- **Launch (this report):**

  ```text
  strata launch --family qwen4-35b-a3b --model ud-q4_k_xl --context 128k --vision off --tune skip \
                --mtp on --set kv-resident=32768 --access lan --port 8080
  ```

  which the launcher turned into these engine arguments (paths shortened):

  ```text
  strata --serve --pack <packs>/qwen4-35b-a3b-ud-q4_k_xl --native trunk40.gguf --native-dense-gguf trunk40.gguf
         --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin
         --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --max-context 131072
         --kv-resident 32768 --conversation-cache-mib 12288 --mtp mtp-rt --spec 3 --spec-min-p 0.5
  ```

- **Placement:** 3,117 of 10,240 experts in VRAM (6.06 GiB), 661 MiB VRAM left free; expert arena 20,400 MiB in RAM; PCIe share 0.35, 7 pool workers. RAM in use while serving: about 28-29 GiB of 61 GiB (31 GiB available); the 11.5 GB PLE shard is read through the page cache. The engine was freshly started for this run.
- **Agent numbers are not comparable with the other Qwen4 reports:** this install is not a git checkout, so `strata_bench.py` used its `generated` corpus (last turn about 9.0K tokens) instead of `repo_docs` (about 14.9K). Compare agent decode only between the rows below.

### Settings compared on this card (same suite, same machine, medians)

Every row is `strata_bench.py --long`, 3 runs per test, thinking off. Folders under [variants/](variants/) hold each run's own `README.md` and `results.json`.

| Configuration | Experts in VRAM | Chat decode tok/s | Chat TTFT s | 4K / 16K / 32K prompt tok/s | Agent decode tok/s (range) |
| --- | ---: | ---: | ---: | --- | --- |
| [no MTP](variants/no-mtp/), setup's `--kv-resident 4096`, `--spec 2` (lookup only) | 3,734 | 103.5 | 0.24 | 4,234 / 4,657 / 4,614 | 297.4 (102.9-336.5) |
| [no MTP, `--kv-resident 32768`](variants/kv-resident-32k/) | 3,588 | 104.1 | 0.24 | 4,273 / 4,658 / 4,619 | 298.0 (101.6-309.6) |
| [MTP K=2](variants/mtp-k2/), `--kv-resident 32768` | 3,117 | 132.7 | 0.26 | 4,214 / 4,584 / 4,540 | 239.7 (130.9-256.5) |
| **MTP K=3 (launcher default), `--kv-resident 32768` (this report)** | 3,117 | **132.6** | 0.26 | 4,194 / 4,582 / 4,571 | 242.8 (142.5-258.4) |
| [MTP K=4](variants/mtp-k4/), `--kv-resident 32768` | 3,117 | 134.2 | 0.26 | 4,188 / 4,552 / 4,544 | 219.0 (128.1-226.4) |

- **MTP: +28 % chat decode** on this card even though the drafter costs 617 expert slots (with the larger KV window); prompt speed -1 to -2 %. Two earlier K=3 runs of the same session (not fresh starts, folders not included) gave chat 131.4 / 135.4 and agent 275.2 / 269.2.
- **Draft depth:** K=2 and K=3 are within noise for chat; K=3 was equal or ahead in agent decode in all three of its runs; K=4 is 10 % slower in agent decode. Unlike the RTX 3090 and 2080 Ti reports, K=2 is not a clear win here.
- **Agent decode drops with MTP** because without MTP the suffix lookup drafts long windows on the agent turns' repeated text (up to 336 tok/s); fresh text (chat) is where MTP gains.
- **`--kv-resident 32768`** is speed-neutral in this suite (it costs 146 expert slots) but removes the engine's `KV streaming ... OVERFLOW (too few resident cells)` lines: with the setup's 4,096 cells the 32K prompts got 77 % of K/V block reads from VRAM. With 32,768 cells the warning is gone (99.4-99.8 % VRAM hits were logged on later everyday requests, not on the same 32K prompts).
- **`--tune quick`** (`strata launch ... --tune quick --retune`) started the same engine arguments: no change for this engine.
- **Real answers with thinking on** (150 questions of the quality set, below): 147.2 tok/s with MTP K=3 vs 111.9 tok/s without (+32 %), 3.2 s vs 3.7 s per answer.

### Answer quality

See [quality/README.md](quality/README.md): 454 questions (HumanEval 164, GSM8K 150, MMLU-Pro 140), thinking on, temperature 0. UD-Q4_K_XL scored 93.4 %, the best of five Qwen4 builds, and MTP K=3 did not change the score on a 150-question subset (143/150 vs 142/150 without MTP).
