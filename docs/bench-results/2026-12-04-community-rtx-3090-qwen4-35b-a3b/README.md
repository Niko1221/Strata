# Community benchmark: Qwen4-35B-A3B on one RTX 3090 (and 3090 + 5060 Ti), default vs tuned settings

Measured on 2026-12-04. Speed only, except where a section says otherwise. Not measured on Strata main: Qwen4 is not
on main yet (#7773 / #7774), so see "Engine" for exactly what ran.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3090, 24 GiB, power limit 280 W, PCIe gen4 x16. Section C also uses an RTX 5060 Ti 16 GiB
  (PCIe link measured by the engine at 7.1 GB/s).
- CPU: Intel Core Ultra 5 245KF (14 cores); RAM 64 GB DDR5-5200; NVMe storage; Linux 7.0, driver 595.99.02.
- Model: unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL. MTP draft head built from Qwen's BF16 `mtp.*` tensors with
  `mtp_fetch.py` -> `mtp_pack.py --experts q8_0` -> `mtp_rt.py` (needs the size fix in #7779).
- Engine: Strata 781d7d55a plus a local Qwen4 port (geometry `q4_lite`, inline MTP block dropped from the trunk, fused
  GGUF tensors split; functionally the same job as #7774, not published) and, for the server runs, #7782's Qwen4 chat
  template handling. Sections A and B: CUDA 12.4 build, sm_86. Section C: CUDA 13.2 build, sm_86 + sm_120.

## Settings compared

| | old (the first working setup) | tuned |
|---|---|---|
| expert profile | neutral 40x256 | traced: routing traces of 8 prompts not in any test here (`make_profile.py`, 40 layers) |
| drafts per step | `--spec 4` | `--spec 3` |
| KV cache | default | `--kv int8` (lossy, see limits) |
| VRAM reserve | default | `--vram-reserve-mib 512` |
| common | `--expert-cache auto --prefill auto --spec-min-p 0.5 --mtp <rt>` | same |

The tuned set came from a one-change-at-a-time sweep (14 settings, 4 prompts, one run each, CLI): only the traced profile
(+6% mean decode) and the int8 / k8v4 KV caches (+12-23% 8K prompt reading) moved beyond the noise of three baseline
runs (163.8-168.4 tok/s). Slower than baseline: `--spec 6`, `--mtp-q4 proj`, `STRATA_ARENA_THP=1`.

## A. `tools/strata_bench.py --runs 3 --long`, context 40960, one RTX 3090

Full generated reports: `report-old.md`, `report-tuned.md`; per-request data `results-old.json`, `results-tuned.json`;
engine start-up lines `engine-log-excerpt-*.txt`.

| test (median, range) | old | tuned |
|---|---|---|
| short chat decode tok/s | 159.3 (156.8-201.7) | 179.6 (149.5-203.7) |
| chat first token s | 0.24 | 0.24 |
| 4K prompt tok/s | 3,026.0 | 3,541.5 |
| 16K prompt tok/s | 3,301.3 | 4,104.3 |
| 32K prompt tok/s | 3,195.5 | 4,028.6 |
| agent decode tok/s | 168.4 (144.0-184.8) | 174.6 (159.2-183.2) |
| agent cache hit | 70.7% | 70.7% |
| agent turn first token s | 1.02 | 0.83 |

## B. Context: one full fill per size, tuned settings, one RTX 3090 (`ctx-ladder-1gpu-*.jsonl`)

Prompt = real C/C++/Python source and docs (never repeated), filling the whole context, then 256 new tokens.
CLI rows continue the code; server rows ask for a summary of it (thinking off), so their decode is lower.

| context | CLI read / decode tok/s | server read / decode tok/s | expert slots on the GPU (of 10,240) |
|---|---|---|---|
| 128K | 3,997 / 170.3 | 3,945 / 160.7 | 8,589 |
| 512K | 3,022 / 128.5 | 3,007 / 119.0 | 6,075 |
| 768K | 2,608 / 113.5 | 2,599 / 103.6 | 4,401 |
| 1M (1,048,063-token prompt) | 2,295 / 94.8 | 2,284 / 86.3 | 2,719 |

## C. Layer split, RTX 3090 + RTX 5060 Ti, same server runs as B (`ctx-ladder-2gpu-server.jsonl`)

`--layer-split auto` chose K=26 (3090 layers 0-25, 5060 Ti 26-39); at 16K every profiled expert fits on the cards.

| context | read tok/s (vs one 3090) | decode tok/s (vs one 3090) |
|---|---|---|
| 16K | 4,326 (+3%) | 144.4 (-19%) |
| 128K | 5,704 (+45%) | 131.2 (-18%) |
| 512K | 3,455 (+15%) | 104.9 (-12%) |
| 768K | 3,399 (+31%) | 89.7 (-13%) |
| 1M | 3,481 (+52%) | 78.3 (-9%) |

`STRATA_SM120_PERF=1` (off by default for this mixed pair): 128K 5,661 / 135.3, within noise of the default.

## Limits

- One machine; A has 3 runs per test, B and C one run per size.
- `--kv int8` changes outputs: on an 8K summary the greedy text differs from the first token (a coherent, correct summary
  either way). No quality benchmark was run; treat the tuned KV setting as a speed result only.
- Not run: `--clients`, other quants, vision, the standard protocol.
