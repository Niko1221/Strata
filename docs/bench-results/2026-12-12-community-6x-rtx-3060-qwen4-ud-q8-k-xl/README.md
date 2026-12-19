# Community benchmark on 6x NVIDIA RTX 3060 12 GB

Measured on 2026-12-12 by @mjolnirgs. Tested: Qwen4-35B-A3B `UD-Q8_K_XL` on six RTX 3060 12 GB cards (sm_86) in layer split at 262,144-token context, with the standard-v1 suite and a supplementary ~108K-token prompt test against llama.cpp on the same machine. The main limitation: `strata bench run --url` recorded only GPU 0 and the container's memory limit, so the hardware below is from the machine, not from `results.json`.

## Hardware and software

- GPU and VRAM: 6x NVIDIA GeForce RTX 3060 12 GB (sm_86), 72 GB total, all six selected (`--gpu 0,1,2,3,4,5`); see `gpus.csv`
- PCIe: Gen3; cards 0, 1, 3 at x8, cards 2, 4, 5 at x16. Cards 0-2 on CPU socket 0, cards 3-5 on socket 1, no peer-to-peer across sockets. At startup Strata measured about 5-6 GB/s on the x8 links and 10.6 GB/s on the x16 links (`engine-start.log`)
- CPU: 2x Intel Xeon E5-2630 v3 (8 cores / 16 threads each, AVX2, no AVX-512) on an ASUS Z10PE-D8 WS
- RAM: 256 GB DDR4 in the host; the container is limited to 128 GiB (this limit is what `results.json` reports)
- Storage: ZFS dataset on the Proxmox host
- OS: Proxmox VE host, kernel 7.0.14-12-pve; Strata runs in an unprivileged LXC container, Debian 13 (trixie), GPUs passed through as devices, pinned to 14 host threads across both sockets, `lxc.prlimit.memlock: unlimited`
- Driver: NVIDIA 595.91.07 (container userspace installed with `--no-kernel-module` to match the host); CUDA 13.2
- Host kernel module GPU-Unlock loaded (full-rate FP16/BF16 on RTX 30 cards)
- Strata: Terminal 0.2.29 release install (shell installer); commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5`; engine `strata-q4-lite` 0.1.79, release build
- Background workloads: none. Nothing else used the GPUs; the OpenWebUI front end was idle. GPU power limits at the default 170 W

## Model and configuration

- Model: `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q8_K_XL`, plus the Q8_0 PLE file, `mmproj-BF16.gguf` and the MTP sidecar, all downloaded and verified by `strata launch`; revision not recorded
- Served file: `trunk40-UD-Q8_K_XL.gguf`, sha256 `bfa3e92049721f81b4f7d9da30bfaee3b4c9b034591d185e11c96700a315929f`
- Vision encoder: `--vision gpu` requested; the engine ran the encoder on the CPU (not exercised by this benchmark)
- Context 262,144 tokens; KV int8, 16,384 slots per attention layer resident in VRAM and the rest streamed from pinned RAM; PLE table in RAM (20.3 GiB, locked); expert arena in RAM (29.6 GiB); layer split across 6 GPUs (split auto); split engine not used (refused: more than 4 cards)
- MTP forced on (`--mtp on --drafting mtp`, engine started with `--spec 3`); reasoning effort xhigh, thinking on and preserved; sampling temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence penalty 0.0, repetition penalty 1.0
- Calibration: none. Experimental speed projection: none. The engine enabled 19 sm_86 switches by default, including `ADAPT_FETCH`, so output is not bit-exact
- Server capacity: 1 slot (`--parallel` had no effect)
- Free VRAM per card after load: about 2.7-3.2 GB

```text
strata launch --family qwen4-35b-a3b --model ud-q8_k_xl \
  --gpu 0,1,2,3,4,5 --context 256k --mtp on --drafting mtp \
  --vision gpu --access lan --port 8080 --api-key <removed> \
  --save-preset "q8-6gpu" --yes --no-tui

strata bench run --url http://127.0.0.1:8080 --track custom \
  --track-notes "Terminal 0.2.29 release install; preset q8-6gpu: --gpu 0,1,2,3,4,5 --context 256k --mtp on --drafting mtp --vision gpu; Debian 13.8 unprivileged LXC on Proxmox, lxc.prlimit.memlock unlimited, cpuset 14 threads"
```

The `config.json` written by the runner is included unchanged apart from removing credentials.

## Method

**Standard suite.** `strata bench run`, suite standard-v1, protocol `strata-qwen38-thinking-v1-draft.1` (draft), run `20261212T210248Z-2c7b0579`, started 2026-12-12T21:02:48Z, 1 min 33 s after the model loaded. The runner's own description of its method is in `standard-report.md`. Requests went over loopback HTTP, streaming, one at a time: 1 warm-up (excluded), 3 repetitions each of the short, 4K and 16K prompts with a 512-token cap that includes reasoning, then the twelve sanity checks. Prompt and decode speed come from the engine's `timings`; TTFT is client-side, from dispatch to the first non-empty delta. The server had answered one request before the run. The prompt cache was not emptied between requests; only the shared template prefix (at most 62 tokens) matched, and `cached_tokens` was 0 on every request. The expert cache was warm.

**Supplementary long-prompt test (not standard).** Earlier the same day, on engine 0.1.77 with the same preset. `bench.py` and `bench_decode.py` are included. They call `/v1/chat/completions` non-streaming, one request at a time, and read the engine timings.

- Long prompt: about 107,850 tokens of systemd journal with the instruction "Summarize the main errors and warnings in this log", `max_tokens` 6000.
- Decode test: a 53-token prompt asking for a 2,000-word technical guide, `max_tokens` 2500.

Strata reused a cached prompt even with `"cache_prompt": false`, so each prompt starts with a random UUID; every reported run had 0 reused tokens. There were about six runs of each test with MTP on, and one of each with MTP off. **Per-run data was not kept**, so only ranges are given and they can't be reproduced from files in this folder. llama.cpp (build 13219) ran in a sibling container on the same six cards with the same model files and the same scripts.

## Results

Standard suite, from `results.json`:

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short | 48 | 0 | 512 (cap) | 3 | not shown (fixed request cost dominates) | 96.3 (90.9-101.9) | 0.46 (0.39-0.47) |
| prompt-4k | 4,064 | 0 | 512 (cap) | 3 | 2,004.6 (1,985.5-2,010.4) | 88.3 (85.0-90.0) | 2.06 (2.06-2.08) |
| prompt-16k | 16,358 | 0 | 512 (cap) | 3 | 4,775.5 (4,767.2-4,830.8) | 85.4 (85.3-87.8) | 3.47 (3.43-3.48) |

Total seconds (median, range): short 5.8 (5.4-6.1), 4K 7.8 (7.8-8.1), 16K 9.4 (9.3-9.5). All nine performance requests reached the 512-token cap while still reasoning, so there is no first-answer time. No request failed or was retried.

Supplementary long-prompt test (ranges over about six runs; no per-run data):

| Test | Strata, MTP on | Strata, MTP off (suffix drafting, `--spec 2`), 1 run | llama.cpp b13219, layer split, MTP depth 2 |
| --- | --- | --- | --- |
| Prefill, ~107,850-token prompt | 7,746 - 7,907 tok/s | 8,370 tok/s | 1,296 tok/s |
| Decode after the ~108K prompt | 85.4 - 87.3 tok/s | 68.6 tok/s | 53.8 tok/s |
| Decode test (53-token prompt) | 83.3 - 87.7 tok/s | 71.3 tok/s | 52.6 tok/s |
| Draft acceptance, decode test | 66 - 80% | 31% | about 50-60% |

The llama.cpp settings were `--split-mode layer --tensor-split 0.8,1,1,1,1,0.7`, 262,144 context, f16 KV, `-ub 1024`, `-ot per_layer_token_embd=CPU` and `--spec-type draft-mtp --spec-draft-n-max 2`. During decode one llama-server thread ran at about 95% CPU while no GPU exceeded about 20%, and it ran at the same speed on five cards as on six (51.2 vs 51.1 tok/s). With the PLE table locked (`memlock` unlimited), Strata was within run-to-run variation of the unlocked runs: 7,858 tok/s prefill and 85.4 tok/s decode in one run.

Memory: host RAM in use during serving was about 43 GB (PLE table plus expert arena). VRAM free per card was 2.7-3.2 GB, a snapshot after load. There were no out-of-memory errors.

## Correctness and limitations

- Sanity checks: **10 of 12**. Retrieval 4/4, tool calls 4/4, instruction 2/4. I2 and I3 failed with "the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0))"; the model's text is in `outputs.jsonl`.
- In the supplementary test, Strata and llama.cpp found the same real fault in the journal (`systemd-networkd-wait-online` timeouts breaking the apt timers) with the same five timestamps.
- `results.json` lists one GPU and 128 GiB of RAM because the runner was pointed at `--url`, in a container. The engine served on six GPUs (`engine-start.log`, `gpus.csv`).
- Engine options in `results.json` are missing for the same reason. The values in "Model and configuration" come from the engine log and the preset.
- The protocol profile is the draft Qwen3.8-Flash-Next thinking profile, run here on Qwen4.
- The supplementary results are on engine 0.1.77, the standard results on 0.1.79. The two were not run back to back.
- Not tested: concurrency (one slot), vision speed, contexts above 256K, the split engine, and the optional concurrency stage.

## Files

- `standard-report.md`: the runner's own report (its `README.md`, renamed)
- `results.json`, `outputs.jsonl`, `config.json`, `provenance/`: unchanged runner output, credentials checked and removed
- `engine-start.log`: the engine's startup lines (layer split, PCIe measurements, PLE and expert placement, MTP, sm_86 switches)
- `gpus.csv`: `nvidia-smi` query of all six cards (name, memory, PCIe generation and width, power limit)
- `bench.py`, `bench_decode.py`: the supplementary test scripts, with the API key and address removed
