# Community benchmark on NVIDIA GeForce RTX 5090 (`Qwen4-35B-A3B` 6 Unsloth quants +/- `Q8_0` MTP)

Measured on 2026-12-03/04 by @zacharyblasczyk with `python tools/strata_bench.py --runs 3 --long` over loopback HTTP (`127.0.0.1`; `strata_bench.py` records default `--runs 3` as `--long` in `params.command`). Main limitation: measured on an unmerged `qwen4exp` (`q4_lite`) branch stack with the `Q8_0` `hc_*_inject` fix, 131,072-token FP16 KV context (`--max-context 131072 --kv fp16`), thinking off for the speed suite, and multi-client concurrency (`--clients`) not measured.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5090, 32 GiB VRAM (`sm_120`, 32,607 MiB total)
- CPU: AMD Ryzen 9 9950X3D 16-Core Processor (16 cores, 32 threads); installed RAM: 150.0 GiB; storage: NVMe SSDs; PCIe link: Gen5 x8
- OS: Debian GNU/Linux 13 (`trixie`), kernel `6.17.9-1-pve`; NVIDIA driver: `580.126.09`; CUDA: `13.0`
- Strata base build (`verify-base`): `engine 0.1.73` built from `Niko1221/Strata@781d7d55a` plus `zacharyblasczyk/Strata` branches `qwen4-native-gguf@80f10c765, qwen4-serve-chat@411887d78, qwen4-intake-fixture@d42ff55e7, qwen4-mtp-drafter@e1fc4aef5` (`-DSTRATA_GEOMETRY=q4_lite`, `STRATA_HC_Q8=1`, Blackwell `STRATA_SM120_PERF=1` defaults on)
- Router A/B build (`verify-router`): `verify-base` plus `zacharyblasczyk/Strata` branch `qwen4-native-router-256@297c76b6d` (`native_router_topk (256,8)`), plus optional `STRATA_LFUSE=1` ablation
- Parity oracle: mainline `llama.cpp@59b716523` built with CUDA on the same GPU (`-c 16384 -ngl auto -fit on --reasoning-budget 0 -fa on`)
- Background workloads and power limit: GPU idle beforehand, dedicated single-slot server, `power_limit_w=575.00`

## Model and configuration

- Model repository: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `Q8_0`, 2 shards each) + `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
- MTP drafter: `mtp-Qwen4-35B-A3B-Q8_0.gguf` converted via `tools/mtp_rt.py` (`924 MiB` VRAM reported at startup: `816 MiB` native `Q8_0` experts + `65 MiB` dense + `43 MiB` scratch/allocator overhead; total loaded free-VRAM delta including verify buffers is `936 MiB` at `16K` and `1,178 MiB` at `131K` on full-VRAM quants)
- Context, KV, cache, prefill: `131,072` tokens for `strata_bench.py` (`16,384` for `llama.cpp` parity), `--kv fp16`, `--expert-cache auto`, `--prefill auto`, `--conversation-cache-mib 38400`, `--pcie-frac 0.35`, `--ple-io ram`, `15` CPU pool workers
- MTP and sampling: raw (`--spec 4 --spec-min-p 0.5`, suffix lookup) vs live CUDA MTP (`--mtp <mtp-rt> --spec 4 --spec-min-p 0.5`), greedy (`temperature 0`), thinking off for `strata_bench.py`

```text
<build>/strata --serve --pack <pack> --native <gguf>/Qwen4-35B-A3B-<QUANT>-00001-of-00002.gguf --expert-profile <pack>/expert-profile.bin --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp <mtp-rt> --max-context 131072 --kv fp16 --ple-io ram --pcie-frac 0.35 --conversation-cache-mib 38400
```

(Raw baseline omits `--mtp <mtp-rt>`. Environment: `STRATA_HC_Q8=1`.)

## Results

### Flagship quant (`UD-Q4_K_XL`, 131K FP16 KV, 10,240/10,240 experts resident)

Free VRAM loaded: **4,923 MiB** raw / **3,745 MiB** MTP (`20,400 MiB` = `19.92 GiB` expert cache, `0` experts streamed). See [results-raw.json](results-raw.json), [results-mtp.json](results-mtp.json), and [engine-log-excerpt.txt](engine-log-excerpt.txt).

| Suite case | Prompt tokens | Reused tokens | Runs | Raw decode / prompt tok/s | Raw TTFT s | MTP (`--spec 4`) decode / prompt tok/s | MTP TTFT s | Delta |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |
| Short chat | 57 (54-62) | 0 | 9 | **226.0** dec (218.7-234.8) | 0.14 (0.13-0.16) | **298.9** dec (257.7-347.6) | 0.14 (0.14-0.15) | **+32.3%** dec |
| 4K prompt, fresh | 4020 | 0 | 3 | **6805.5** pp (6737.1-6943.0) | 0.60 (0.59-0.61) | **6633.7** pp (6559.0-6794.0) | 0.61 (0.60-0.62) | -2.5% pp |
| 16K prompt, fresh | 16058 | 0 | 3 | **8090.9** pp (7952.3-8233.6) | 2.00 (1.96-2.03) | **8103.1** pp (8068.9-8159.6) | 2.00 (1.98-2.00) | +0.2% pp |
| 32K prompt, fresh | 32049 | 0 | 3 | **8360.9** pp (8328.7-8364.4) | 3.85 (3.85-3.87) | **8252.0** pp (8244.5-8267.1) | 3.90 (3.90-3.90) | -1.3% pp |
| Agent follow-up (6 turns) | 14899-14911 last turn | 70.7% hit (5 reread) | 15 follow-up turns (18 total agent turns incl. turn 0) | **218.7** dec (207.6-229.1) | 0.48 (0.31-0.65) | **275.7** dec (249.4-299.3) | 0.49 (0.33-0.64) | **+26.1%** dec |
| MTP acceptance (`chat + 6-turn agent`) | - | - | 27 turns (9 chat + 18 agent, excl. 4K/16K/32K prompt runs) | 36/98 suffix (36.7%) | - | **926/1286** (72.0%) | - | - |

### Six-quant sweep (`131K` speed) and `llama.cpp` parity (`16K`)

Full per-quant summary, individual run records, and parity artifacts: [results-6quant-summary.json](results-6quant-summary.json) and [parity-6quant.json](parity-6quant.json). `skipped=0`, `failures=0` across all 20 benchmark runs.

| Quant | Resident (raw / MTP @ 131K) | Free MiB @ 131K (raw / MTP) | Raw chat / agent dec tok/s | MTP chat / agent dec tok/s | MTP pp 4K / 16K / 32K tok/s | Draft acc (27t) | `llama.cpp` TF top-1 (mean KL) | MTP vs raw greedy |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `UD-IQ3_XXS` | 10,240/10,240 (100%) | 12,007 / 10,829 | 244.1 / 236.0 | **298.3** / **293.0** | 5810 / 8409 / 8086 | 73.4% | 236/238 (99.16%, 0.00534) | 5/5 exact |
| `UD-IQ4_XS` | 10,240/10,240 (100%) | 9,001 / 7,823 | 248.8 / 235.9 | **281.8** / **285.0** | 5875 / 8333 / 8216 | 67.9% | 231/238 (97.06%, 0.01529) | 5/5 exact |
| `UD-Q4_K_XL` | 10,240/10,240 (100%) | 4,923 / 3,745 | 226.0 / 218.7 | **298.9** / **275.7** | 6634 / 8103 / 8252 | 72.0% | 232/238 (97.48%, 0.01567) | 5/5 exact |
| `UD-Q5_K_XL` | 10,240/10,240 (100%) | 2,173 / 995 | 222.7 / 211.3 | **260.7** / **264.0** | 6790 / 8026 / 8250 | 70.5% | 234/238 (98.32%, 0.00893) | 5/5 exact |
| `UD-Q6_K_XL` | 9,905 / 9,427 | 815 / 813 | 170.1 / 164.1 | **231.9** / **234.3** | 6614 / 8115 / 8323 | 72.6% | 233/238 (97.90%, 0.00664) | 5/5 exact |
| `Q8_0` | 7,647 / 7,278 | 803 / 801 | 162.0 / 162.4 | **204.9** / **211.6** | 6183 / 9469 / 9922 | 70.1% | 228/233 (97.85%, 0.01177) | 5/5 w/ `--deterministic`* |

*Under `--expert-cache auto` on 32 GiB VRAM at `16K` parity context, `Q8_0` shrinks its partial VRAM expert tier from `8,403` (raw) to `8,109` (with MTP) to hold the `924 MiB` drafter, shifting 294 experts between GPU and CPU FP rounding (yielding `3/5` greedy match at `auto`: `json` and `agent` diverge at near-ties; at `131K` benchmark context `--expert-cache auto` shifts `7,647 -> 7,278`, 369 experts). At `16K` context, pinning matched static residency plus GPU-computed misses (`--deterministic --expert-cache 8109 --adapt-every 0`) yields **5/5 bit-exact greedy equivalence** across `code`, `math`, `json`, `agent`, and `long_2500`.

### Native router A/B (`pr7`: `native_router_topk (256,8)` and `STRATA_LFUSE=1`)

Comparing `verify-base` against `verify-router` (`qwen4-native-router-256@297c76b6d`, wiring native shared-memory top-k `(256, 8)` into `verify.cpp`, `layer.cpp`, and `mtp.cpp` — see [#7774 comment](https://github.com/Niko1221/Strata/pull/7774#issuecomment-7405109409)) at `131K FP16 KV`, `--expert-cache auto` (`10,240/10,240` resident; chat TTFT reported to 3 decimals):

| Quant | Variant | Chat dec tok/s (range) | Chat TTFT s | Agent dec tok/s (range) | Speedup vs `verify-base` |
| --- | --- | ---: | ---: | ---: | ---: |
| `UD-Q4_K_XL` | Raw (`verify-base`) | **226.0** (218.7-234.8) | 0.140 | **218.7** (207.6-229.1) | baseline |
| `UD-Q4_K_XL` | Raw (`verify-router`) | **257.5** (251.0-275.3) | 0.105 | **247.0** (233.3-260.3) | +13.9% chat / **+12.9%** agent |
| `UD-Q4_K_XL` | MTP (`verify-base`) | **298.9** (257.7-347.6) | 0.139 | **275.7** (249.4-299.3) | baseline |
| `UD-Q4_K_XL` | MTP (`verify-base` + `STRATA_LFUSE=1`) | **280.0** (242.6-341.4) | 0.142 | **276.6** (253.9-299.6) | -6.3% chat / **+0.3%** agent |
| `UD-Q4_K_XL` | MTP (`verify-router`) | **350.9** (323.8-448.6) | 0.105 | **346.8** (302.6-367.8) | +17.4% chat / **+25.8%** agent |
| `UD-Q4_K_XL` | MTP (`verify-router` + `STRATA_LFUSE=1`) | **341.3** (321.4-444.4) | 0.104 | **347.5** (317.1-369.3) | +14.2% chat / **+26.0%** agent |
| `UD-IQ3_XXS` | Raw (`verify-base`) | **244.1** (239.4-248.3) | 0.126 | **236.0** (226.5-256.6) | baseline |
| `UD-IQ3_XXS` | Raw (`verify-router`) | **275.2** (271.8-278.9) | 0.090 | **267.4** (250.1-337.7) | +12.7% chat / **+13.3%** agent |
| `UD-IQ3_XXS` | MTP (`verify-base`) | **298.3** (266.4-373.3) | 0.127 | **293.0** (267.3-355.6) | baseline |
| `UD-IQ3_XXS` | MTP (`verify-base` + `STRATA_LFUSE=1`) | **300.8** (270.3-383.3) | 0.126 | **288.6** (262.1-365.3) | +0.8% chat / **-1.5%** agent |
| `UD-IQ3_XXS` | MTP (`verify-router`) | **364.3** (331.6-455.2) | 0.093 | **371.1** (355.6-407.6) | +22.1% chat / **+26.7%** agent |
| `UD-IQ3_XXS` | MTP (`verify-router` + `STRATA_LFUSE=1`) | **368.6** (332.4-492.1) | 0.092 | **378.8** (336.6-426.1) | +23.6% chat / **+29.3%** agent |

## VRAM residency and PLE n-gram table sizing

`--ple-io` currently supports `direct|mmap|ram` (no VRAM placement tier in the engine yet). Below are the exact `per_layer_token_embd.weight` sizes read from the second shard of each Unsloth GGUF alongside the free RTX 5090 VRAM measured at `131K` and `16K` FP16 KV (largest expert blob sizes are decimal `MB` as logged by `strata`; VRAM/PLE capacities are binary `MiB`/`GiB`):

| Quant | PLE type (`160,003,584 x 128`) | PLE table size | Largest expert blob | Token embedding | Free VRAM @ 16K (raw / MTP) | Free VRAM @ 131K (raw / MTP) | Fits 100% PLE inside remaining 32 GiB VRAM? |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `UD-IQ3_XXS` | `IQ4_NL` | 10.73 GiB (`11,520,258,048` B / `10,986.57` MiB) | 1.70 MB | IQ4_NL (273 MiB) | 14,437 / 13,501 MiB | 12,007 / 10,829 MiB | Yes raw @ 131K (+1.00 GiB); Yes w/ MTP @ 16K (+2.46 GiB); -158 MiB MTP @ 131K |
| `UD-IQ4_XS` | `IQ4_NL` | 10.73 GiB (`11,520,258,048` B / `10,986.57` MiB) | 1.70 MB | Q5_K (333 MiB) | 11,429 / 10,493 MiB | 9,001 / 7,823 MiB | Yes raw @ 16K (+0.43 GiB); No @ 131K (-1.94 GiB raw) |
| `UD-Q4_K_XL` | `IQ4_NL` | 10.73 GiB (`11,520,258,048` B / `10,986.57` MiB) | 2.30 MB | IQ4_NL (273 MiB) | 7,353 / 6,417 MiB | 4,923 / 3,745 MiB | No (needs 10.73 GiB > 7.18 GiB free @ 16K; exact 10.73 GiB) |
| `UD-Q5_K_XL` | `Q5_1` | 14.31 GiB (`15,360,344,064` B / `14,648.77` MiB) | 2.58 MB | Q6_K (398 MiB) | 4,601 / 3,665 MiB | 2,173 / 995 MiB | No (needs 14.31 GiB > 4.49 GiB free @ 16K; exact 14.31 GiB) |
| `UD-Q6_K_XL` | `Q8_0` | 20.27 GiB (`21,760,487,424` B / `20,752.42` MiB) | 2.58 MB | Q8_0 (515 MiB) | 2,421 / 1,485 MiB | 815 / 813 MiB | No (needs 20.27 GiB > 2.36 GiB free @ 16K; exact 20.27 GiB) |
| `Q8_0` | `Q8_0` | 20.27 GiB (`21,760,487,424` B / `20,752.42` MiB) | 3.34 MB | Q8_0 (515 MiB) | 821 / 823 MiB | 803 / 801 MiB | No (needs 20.27 GiB > 0.80 GiB free @ 16K; exact 20.27 GiB) |

## Correctness and limitations

- Differential logit parity vs mainline `llama.cpp@59b716523` across 5 greedy probes (`code`, `math`, `json`, `agent`, `long_2500`; `238` teacher-forced positions for `UD-IQ3_XXS`..`UD-Q6_K_XL`, `233` on `Q8_0` where the `json` probe stopped at EOS after 10 steps vs 15 on the other 5 quants): top-1 agreement **97.06%–99.16%**, `mean KL` **0.00534–0.01567**.
- MTP `--spec 4` greedy equivalence vs raw non-MTP: **5/5 bit-exact** on all 5 full-VRAM quants (`UD-IQ3_XXS`..`UD-Q6_K_XL`) under default `--expert-cache auto`, and **5/5 bit-exact** on `Q8_0` at `16K` context with `--deterministic --expert-cache 8109 --adapt-every 0` (`parity-6quant.json`).
- OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` verified with `Qwen4` chat/thinking/tool-call template (`tools/check --only docs` clean: 7 passed, 0 failed).
- Untested in this report: 262K/1M KV scaling (`--kv int8`/`q4_0`), multi-client burst (`--clients N`), vision sidecar (`strata-vision`), and HIP/SYCL/Metal/Volta backends.
