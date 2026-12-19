# Community benchmark on AMD Radeon AI PRO R9700 (gfx1201), Windows: Qwen4-35B-A3B — native GGUF (UD-Q8_K_XL) vs q4-lite `.strata` (Ultra), same machine, same day

Measured on 2026-12-14 by Gurdi75. Two builds of Qwen4-35B-A3B on one Radeon AI PRO R9700 under Windows 11, both served by the installed q4-lite shape engine (0.1.79, `windows-x86_64-hip-rx9070`): the native GGUF path (UD-Q8_K_XL trunk + pack) and the `.strata` pack build (Ultra). Main finding: the `.strata` build decodes **3.7–4.7× slower** (short chat 29.0 vs 107.4 tok/s; agent-session decode 40.3 vs 187.8 tok/s) while prefilling **1.7–1.8× faster** (4K: 2275.8 vs 1334.4 tok/s) — with **all 10,240 expert slots resident**, so the decode deficit is not a cache-miss artifact. Main limitation: one run per build; the gap is far outside the run-to-run variance measured on this machine (see the companion A/B report in the same series). This is a same-day data point for the RDNA4 decode reports (#8136, #9571).

## Hardware and software

- GPU and VRAM: AMD Radeon AI PRO R9700, 32 GB (32,624 MiB visible), gfx1201 (RDNA4), one card; power limit unchanged (default).
- CPU: AMD Ryzen 9 7900X3D (12 cores, 24 threads); installed RAM: 64 GB (63.1 GiB); storage: Samsung SSD 990 EVO Plus 2 TB NVMe (D:), model files and packs on it.
- OS: Windows 11 (10.0.26300); GPU driver: 32.0.32015.16001; backend: HIP (Strata's `windows-x86_64-hip-rx9070` engine build, gfx1200/1201).
- Strata: installed release build, not a git checkout: Control 0.1.79, q4-lite shape engine 0.1.79, terminal 0.1.51. Both runs were served by the same engine binary: `components\shapes\q4_lite\engine\0.1.79-windows-x86_64-hip-rx9070\strata.exe`. The GGUF server reports engine version `0.1.79`; the Ultra server reports `strata-q4-lite-serve-0` (the component instance ID of the same q4-lite component family, same install).
- Background workloads and power limits: Windows desktop and one LLM-client session (the author's agent) on the same server during measurement; no other GPU load recorded; no power limits changed.

## Model and configuration

- Model: Qwen4-35B-A3B (qwen4exp / qwen4_moe): 40 layers, 256 routed experts per layer (10,240 slots), MoE with shared experts, GDN hybrid attention, MTP block.
- **Build A — native GGUF:** [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), UD-Q8_K_XL (2 shards; shard 2 is the shared 21.76 GB PLE/n-gram table, identical across unsloth's quantizations). Prepared per QWEN4_35B.md with `qwen4_split_gguf.py` + `iq_pack.py`, uniform 40×256 expert profile, prepared MTP sidecar (`mtp-rt/`):

  | File | Bytes | sha256 |
  | --- | ---: | --- |
  | `trunk40-UD-Q8_K_XL.gguf` (`--native` / `--native-dense-gguf`) | 38,811,802,752 | `bfa3e92049721f81b4f7d9da30bfaee3b4c9b034591d185e11c96700a315929f` |
  | `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` (`--ple-gguf`; byte-identical to the n-gram table listed in the 2026-12-06 R9700 community report) | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

  Source shard 1: `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` (40,530,169,952 bytes; hash not computed).
- **Build B — `.strata`:**

  | File | sha256 |
  | --- | --- |
  | `Qwen4-35B-A3B-Ultra.strata` (`--model`) | `63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438` |
  | `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`--ple-gguf`) | `d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56` |
  | `Qwen4-35B-A3B-MTP.strata` (MTP drafter, mode `auto`) | not computed |
  | `Qwen4-35B-A3B-Vision.strata` (vision frontend) | not computed |

- Both builds: context 262,144; KV int8; `--kv-resident 32768`; vision frontend on; parallel slots 1; port 8080; thinking off for the suite; temperature 0.
- Build A engine command line (recorded by the server's engine log for the current server with the same config; at measurement time — morning of 14.12. — the three same-day tuning values `--vram-reserve-mib 1664`, `STRATA_SPEC_COST=1`, `STRATA_ATTN_LANECELL=0` were not yet in the config, and build B was measured under the same pre-tuning conditions; those tuning steps are quantified in the companion report and do not change the direction of this comparison):

```text
strata.exe --serve --pack D:\AI\packs\qwen4-35b-a3b-ud-q8_k_xl
  --native D:\AI\models\qwen4-35b-a3b\trunk40-UD-Q8_K_XL.gguf
  --native-dense-gguf D:\AI\models\qwen4-35b-a3b\trunk40-UD-Q8_K_XL.gguf
  --ple-gguf D:\AI\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf
  --expert-profile D:\AI\models\qwen4-35b-a3b\expert-profile-40x256.bin
  --expert-cache auto --prefill 4096 --vram-reserve-mib 1664 --kv int8 --vision
  --max-context 262144 --kv-resident 32768 --conversation-cache-min-free-mib 8192
  --mtp D:\AI\models\qwen4-35b-a3b\mtp-rt --spec 3 --spec-min-p 0.5
```

- Build B launch: `serve.server --engine strata --config install\strata-qwen4-35b-a3b-ultra.json --port 8080`; that config: `component:strata-q4-lite`, `--model Qwen4-35B-A3B-Ultra.strata --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --max-ctx 262144 --kv int8 --vision Qwen4-35B-A3B-Vision.strata`, MTP `Qwen4-35B-A3B-MTP.strata` (auto), port 8080.

## Method

- `python tools/strata_bench.py --long --runs 1` (suite 1) against each already-running server. One warm-up chat and a 1K prompt are discarded first. Every prompt carries a unique tag, so the fresh-prompt tests get no cache help. Speeds are the engine's own timings (`prompt_per_second`, `predicted_per_second`); first-token times are measured by the client over HTTP.
- One run per build. On this machine, repeated A/B arms with identical configs show run-to-run variance of about ±10 % on decode and <1 % on prompt throughput (companion report) — far below the gaps reported here.
- Expert-cache state at measurement: build A 6,926 / 10,240 slots (22,076 MiB cache, auto budget; 67.6 % of slots); build B reports all experts resident (10,240 / 10,240). Build B's decode deficit therefore cannot be attributed to cache misses.
- Agent session per the protocol: system prompt and four tools, then five turns that each add about 1,500 words and continue from the model's own earlier answers; cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`).
- Per-run data: `gguf-ud-q8_k_xl/results.json` and `ultra-strata/results.json` (this folder), in the format `tools/strata_bench.py` writes.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| **A** short chat | 57 (54–62) | 0 | 100 | 3 | not measured | **107.4 (98.6–143.2)** | 0.27 (0.27–0.28) |
| **A** 4K prompt, fresh | 4020 | 0 | 24 cap | 1 | **1334.4** | not measured | 3.04 |
| **A** 16K prompt, fresh | 16058 | 0 | 24 cap | 1 | **1175.6** | not measured | 13.69 |
| **A** 32K prompt, fresh | 32049 | 0 | 24 cap | 1 | **1134.7** | not measured | 28.29 |
| **A** agent session | 9015 at the last turn | cache hit 70.7 % | up to 64/turn | 1 | not measured | **187.8 (99.5–188.7)** | 1.61 (1.19–1.63) |
| **B** short chat | 57 (54–62) | 0 | 100 | 3 | not measured | **29.0 (26.2–36.6)** | 0.18 (0.18–0.19) |
| **B** 4K prompt, fresh | 4020 | 0 | 24 cap | 1 | **2275.8** | not measured | 1.77 |
| **B** 16K prompt, fresh | 16058 | 0 | 24 cap | 1 | **2109.3** | not measured | 7.65 |
| **B** 32K prompt, fresh | 32049 | 0 | 24 cap | 1 | **2034.8** | not measured | 15.78 |
| **B** agent session | 9060 at the last turn | cache hit 71.0 % | up to 64/turn | 1 | not measured | **40.3 (29.9–40.4)** | 0.85 (0.76–0.86) |

**A** = native GGUF (UD-Q8_K_XL), **B** = `.strata` (Ultra). Decode gap: 3.7× (chat) / 4.7× (agent) in favour of A. Prompt gap: 1.7× (4K) / 1.8× (16K, 32K) in favour of B. Both builds ran the same suite on the same day on the same card.

## Correctness and limitations

- Speed only; no correctness or expected-answer check was run. All requests in both runs returned successfully with coherent answers (no errors recorded).
- One run per build (variance context under Method).
- The two builds use different PLE artifacts (A: the shared UD-Q8_K_XL shard-2 table; B: the PLE-Q8_0 build); both are ~21.8 GB Q8-class PLE/n-gram tables and were not A/B'd against each other.
- The two servers report different engine version strings (`0.1.79` vs `strata-q4-lite-serve-0`); same installed q4-lite component family, same engine binary directory, same day.
- Build A ran MTP + lookup drafting (mtp_max 3, lookup 3, server spec 5); build B's MTP drafter was active (mode auto). Draft acceptance was not separately measured for this report.
- This report does not test other models, other quantizations, or other RDNA4 cards.