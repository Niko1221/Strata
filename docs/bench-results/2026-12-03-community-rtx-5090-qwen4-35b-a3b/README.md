# Community benchmark on NVIDIA GeForce RTX 5090 (`Qwen4-35B-A3B` `UD-Q4_K_XL` +/- `Q8_0` MTP)

Measured on 2026-12-03 by @zacharyblasczyk with `tools/strata_bench.py --runs 3 --long` over loopback HTTP (`127.0.0.1`). Main limitation: measured on an unmerged `qwen4exp` (`q4_lite`) branch stack with the `Q8_0` `hc_*_inject` fix, 131,072-token FP16 KV context (`--max-context 131072 --kv fp16`), thinking off for the speed suite, and concurrency (`--clients`) not measured.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5090, 32 GiB VRAM (`sm_120`, 32,607 MiB total; 10,240/10,240 experts resident = 19.92 GiB; 4,923 MiB free raw / 3,745 MiB free with MTP)
- CPU: AMD Ryzen 9 9950X3D 16-Core Processor (16 cores, 32 threads); installed RAM: 150.0 GiB; storage: NVMe SSD; PCIe link: Gen5 x8 (PCIe probe 28.9 GB/s host->device)
- OS: Debian GNU/Linux 13 (`trixie`), kernel `6.17.9-1-pve`; NVIDIA driver: `580.126.09`; CUDA: `13.0.88`
- Strata source build: `engine 0.1.73` built from `Niko1221/Strata@781d7d55a` plus fork branches `zacharyblasczyk/Strata`: `qwen4-native-gguf` (zero-copy merged GGUF + `hc_*_inject` Q8_0 upload + `q4_lite` guards/kernels), `qwen4-serve-chat` (`qwen4` template/effort/pre-tokenizer), `qwen4-intake-fixture` (intake + fixture), and `qwen4-mtp-drafter` (`mtp_rt` + `mtp.cpp` scaling) (tracking `#7773` / `#7774`), compiled with `-DSTRATA_GEOMETRY=q4_lite`, `STRATA_HC_Q8=1`, and Blackwell `STRATA_SM120_PERF=1` defaults on
- Background workloads and power limit: GPU idle beforehand, no concurrent compute jobs; `power_limit_w=575.00`

## Model and configuration

- Model repository: `unsloth/Qwen4-35B-A3B-GGUF` (`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, `00002-of-00002.gguf`) + `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
- Quantization breakdown:
  - Main trunk (40 layers x 256 experts, 19.92 GiB VRAM): Unsloth `UD-Q4_K_XL` K-quant mix (16 layers `Q5_K`/`Q6_K`, 16 layers `Q4_K`/`Q5_K`, 8 layers `Q4_K`/`Q6_K`); native `Q8_0` attention/GDN/shared experts/HC projections (`STRATA_HC_Q8=1`, `496` matrices = `1,770.66 MiB`, with `ssm_beta`/`ssm_alpha` converted `Q8_0 -> BF16`); native `Q6_K` LM head (`417.18 MB`); `IQ4_NL` token embedding (`273 MiB`) and PLE n-gram table (`160,003,584 x 128`) locked in host RAM (`--ple-io ram`)
  - MTP drafter (`mtp-Qwen4-35B-A3B-Q8_0.gguf`, `1,167 MiB` VRAM total: `816 MiB` native `Q8_0` experts + `65 MiB` dense): converted via `tools/mtp_rt.py`
- Vision encoder: not loaded (`images: false`)
- Custom packs or profiles: zero-copy `iq_pack.py --compat-bf16` pack (`724 MB` dense + metadata) + neutral `40x256` `expert-profile.bin` (`10,240` slots)
- Context, KV, cache, prefill: `131,072` tokens, `--kv fp16`, `--expert-cache auto` (`10,240/10,240` resident, `0` experts streamed), `--prefill auto` (`chunk 32768`), `--conversation-cache-mib 38400`, `--pcie-frac 0.35`, `15` CPU pool workers
- MTP and sampling: compared raw (`--spec 4 --spec-min-p 0.5` with suffix lookup) vs live CUDA MTP (`--mtp <mtp-rt> --spec 4 --spec-min-p 0.5`); greedy decoding (`temperature 0`), thinking off for `strata_bench.py`

```text
<build>/strata --serve   --pack <pack>   --native <gguf>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   --expert-profile <pack>/expert-profile.bin   --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5   --mtp <mtp-rt>   --max-context 131072 --kv fp16 --ple-io ram --pcie-frac 0.35   --conversation-cache-mib 38400
```

(Raw baseline omits `--mtp <mtp-rt>`.)

## Method

- Script: `python tools/strata_bench.py --url http://127.0.0.1:18080 --runs 3 --long` against `serve/server.py` (1 slot, credentials redacted).
- Warm-up and timing: model load not included in suite runtime (37.2 s raw, 35.6 s MTP); 1 warm-up chat + 1K prompt discarded before measured runs. Prompt and decode rates come from engine `timings` (`prompt_per_second`, `predicted_per_second`); TTFT is client HTTP dispatch to first non-empty token delta. Every fresh prompt uses a unique prefix (`0` reused tokens).
- Output caps: `100` tokens for short chat (`3` prompts x `3` runs = `9`), `24` tokens for `4K`/`16K`/`32K` fresh prompts (`3` runs each), `64` tokens per turn across a `6`-turn tool-use agent session (`repo_docs` corpus, `3` sessions = `15` follow-up turns).

## Results

### Side-by-side summary (medians across runs)

| Suite case | Prompt tokens | Reused tokens | Runs | Raw decode / prompt tok/s | Raw TTFT s | MTP (`--spec 4`) decode / prompt tok/s | MTP TTFT s | Delta |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |
| Short chat | 57 (54-62) | 0 | 9 | **232.9** dec (231.5-240.9) | 0.13 (0.12-0.14) | **293.2** dec (272.8-344.5) | 0.13 (0.12-0.14) | **+25.9%** dec |
| 4K prompt, fresh | 4020 | 0 | 3 | **7136.5** pp (7020.6-7137.8) | 0.57 (0.57-0.58) | **7039.0** pp (6952.6-7063.8) | 0.58 (0.58-0.58) | -1.4% pp |
| 16K prompt, fresh | 16058 | 0 | 3 | **8409.1** pp (8225.6-8447.1) | 1.92 (1.91-1.96) | **8285.9** pp (8221.0-8333.2) | 1.95 (1.94-1.97) | -1.5% pp |
| 32K prompt, fresh | 32049 | 0 | 3 | **8452.2** pp (8448.6-8464.2) | 3.81 (3.80-3.81) | **8366.8** pp (8330.7-8424.4) | 3.85 (3.82-3.86) | -1.0% pp |
| Agent follow-up (6 turns) | 14904-14914 last turn | 70.7% hit (5 reread) | 15 | **222.6** dec (211.1-251.7) | 0.47 (0.32-0.64) | **294.1** dec (276.5-304.8) | 0.47 (0.32-0.64) | **+32.1%** dec |
| MTP acceptance (`chat + agent`) | - | - | 24 | 58/145 suffix (40.0%) | - | **932/1295** (72.0%) | - | - |

### Per-run detail

- Raw baseline per-request JSON: [results-raw.json](results-raw.json) (`chat` 232.9 tok/s, `4K` 7136.5 tok/s, `16K` 8409.1 tok/s, `32K` 8452.2 tok/s, `agent` 222.6 tok/s decode, `70.66%` cache hit, `4,923 MiB` VRAM free).
- Live CUDA MTP (`--spec 4`) per-request JSON: [results-mtp.json](results-mtp.json) (`chat` 293.2 tok/s, `4K` 7039.0 tok/s, `16K` 8285.9 tok/s, `32K` 8366.8 tok/s, `agent` 294.1 tok/s decode, `70.66%` cache hit, `3,745 MiB` VRAM free).
- Startup and request log excerpt: [engine-log-excerpt.txt](engine-log-excerpt.txt).
- Direct engine greedy probes (`--max-context 32768`, no HTTP overhead, `--mtp <mtp-rt> --spec 4` vs `llama-server` `-ub 512`): `code` (27p/64g) `368.9 tok/s` (`41/45 = 91.1%` draft acc), `math` (28p/31g) `324.9 tok/s` (`19/28 = 67.9%`), `long_2500` (6283p/64g) `333.3 tok/s` decode / `7,559 tok/s` prompt (`40/51 = 78.4%`), vs `llama.cpp` `163.3-168.6 tok/s` raw and `260.1-267.9 tok/s` MTP on the same GPU.

## Correctness and limitations

- Differential logit parity vs mainline `llama.cpp` across 5 greedy probes (`238` teacher-forced positions total: `code`, `math`, `json`, `agent`, `long_2500`): `232/238` (`97.48%`) top-1 agreement (`171/174 = 98.28%` on the short probes, `math` `31/31`, `json` `15/15`), `mean KL = 0.01567` with default `STRATA_SM120_PERF=1` (`233/238 = 97.90%`, `mean KL = 0.01507`, `json` KL `0.00116` with `STRATA_SM120_PERF=0` and `--prefill 512`).
- MTP `--mtp --spec 2` and `--spec 4` matched non-MTP greedy token sequences bit-for-bit across `code` (`64/64`), `math` (`31/31`), and `long_2500` (`64/64`).
- OpenAI `/v1/chat/completions` (all reasoning effort levels, SSE, XML `<tool_call>` + tool results) and Anthropic `/v1/messages` (thinking enabled and disabled) verified with 0 template errors.
- Untested in this report: 262K/1M KV scaling (e.g. `--kv int8`), multi-client burst (`--clients N`), vision sidecar (`strata-vision`), and HIP/SYCL/Metal/Volta backends.
