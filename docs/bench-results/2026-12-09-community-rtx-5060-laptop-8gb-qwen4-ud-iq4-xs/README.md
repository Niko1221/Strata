# Community Benchmark: RTX 5060 Laptop 8 GB (`sm_120`, 26 SM) + 32 GB DDR5 — Qwen4-35B-A3B `UD-IQ4_XS` (128K / 256K / 1M)

- **Date:** 2026-12-09
- **Protocol:** `strata-qwen38-thinking-v1-draft.1` (**draft** protocol run through `strata bench run --suite standard-v1 --optional-concurrency`, `--track custom`, applied to Qwen4-35B-A3B outside the draft's `qwen3.8-flash-next-thinking` profile — community pilot data, not an approved standard result).
- **Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU (`8,151 MiB` / `8.0 GiB` dedicated GDDR7, Blackwell `sm_120`, 26 SMs, PCIe x8), Intel Core i7-13645HX (6 P-cores + 8 E-cores, AVX-2), `31.7 GiB` DDR5-4800, YMTC NVMe SSD (`YMSS2HB06B66MC`). Background workload: Windows desktop.
- **Software:** Windows 11 (`10.0.26200`), NVIDIA Driver `621.24`, CUDA `13.5`, Strata `0.2.29` / Control `0.1.77` (`c6957016d3345de2c4e1c8121cbf5f11dc6e0250`), `strata-q4-lite` engine `0.1.77` (official release build).
- **Model:** Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (`trunk40-UD-IQ4_XS.gguf` + `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` PLE shard + `dflash2-q4-sel.pack` drafter + generic `draft_vocab.bin` + `expert-profile-iq4-40x256.bin`). Model/source/tokenizer repo revisions: `not measured` (`null` in `results.json`). *(Note: `engine.log` paths show the shared PLE shard and DFlash2 pack reused from a local `Qwen4-35B-A3B-UD-IQ3_XXS` download directory; exact SHA-256 hashes of all 5 files are recorded in every `results.json`.)*
- **Routing & Scope:** Default full top-8 routing (`STRATA_ROUTE_TAIL_SKIP=0`), general-purpose engine tuning only (no vocabulary pruning, no model fine-tuning). All four runs achieved **`Status: complete`** (21/21 required + 12/12 optional concurrency requests, 0 failed, 0 skipped, `reasoning_effort=xhigh`, thinking on, 512-token performance cap).

---

## 1. Draft `standard-v1` + 4-Client Concurrency Results (128K / 256K / 1M)

| Context Tier | Directory & Run ID | Required Time | `short` Decode (TTFT) | `prompt-4k` Prefill / Decode | `prompt-16k` Prefill / Decode | 4-Client Concurrency (3 rounds, cap=1 queued) | Sanity (`tool calls`) |
|---|---|---:|---:|---:|---:|---:|---|
| **128K (`k8v4 --kv-grow`)** | [`standard-128k/`](standard-128k/README.md) (`1ca5cff1`) | `1 min 52 s` | **`114.4 t/s`** (`0.53 s`) | **`1,853.4`** / **`101.3 t/s`** | **`1,906.0`** / **`114.0 t/s`** | **`105.4 / 102.5 / 108.0 t/s`** | `10/12` (`4/4`) |
| **256K (Native RoPE)** | [`standard-256k/`](standard-256k/README.md) (`494269d8`) | `1 min 51 s` | **`114.9 t/s`** (`0.52 s`) | **`1,874.6`** / **`108.5 t/s`** | **`1,928.1`** / **`103.2 t/s`** | **`103.5 / 107.8 / 103.9 t/s`** | `9/12` (`4/4`) |
| **1M (Tuned, YaRN x4)** | [`standard-1m-tuned/`](standard-1m-tuned/README.md) (`a410d3a1`) | `2 min 8 s` | **`107.9 t/s`** (`0.91 s`) | **`1,627.4`** / **`105.9 t/s`** | **`1,780.8`** / **`89.3 t/s`** | **`85.8 / 91.0 / 83.0 t/s`** | `10/12` (`4/4`) |
| *1M (Baseline, YaRN x4)* | [`standard-1m-baseline/`](standard-1m-baseline/README.md) (`f0e7a9da`) | *`2 min 57 s`* | *`86.3 t/s` (`1.64 s`)* | *`1,054.6` / `68.8 t/s`* | *`1,315.4` / `77.7 t/s`* | *`67.0 / 74.3 / 74.3 t/s`* | *`10/12` (`4/4`)* |

> **Sanity & concurrency notes:** All runs use `server_capacity: 1` (the four optional concurrency clients queue on 1 server slot, not 4-way parallel decoding). All four runs passed **4/4 tool-call checks** (`T1-T4`). Every sanity failure (`I2` & `R4`, plus `I3` on `standard-256k`) returned `the answer is not one strict JSON value (Expecting value: line 1 column 1 (char 0))` under `reasoning_effort=xhigh` (2048-token cap reached during reasoning), matching PR `#8904` (RTX 2080 Ti).

---

## 2. Full Configuration & Environment Matrix (`--track custom`)

Exact options are archived in each subfolder's `config.json` and `results.json` (`configuration.experimental_options`):

| Setting | `standard-128k` | `standard-256k` | `standard-1m-tuned` | `standard-1m-baseline` |
|---|---|---|---|---|
| `--max-context` / RoPE | `131072` (native) | `262144` (native) | `1048576` (`--rope-scaling yarn --rope-scale 4`) | `1048576` (`--rope-scaling yarn --rope-scale 4`) |
| KV cache | `--kv k8v4 --kv-grow` | `--kv q4_0 --kv-resident 20480` (`1.41 GiB` RAM) | `--kv q4_0 --kv-resident 20480` (`5.63 GiB` RAM) | `--kv q4_0 --kv-resident 20480` (`5.63 GiB` RAM) |
| Expert cache (VRAM) | `2,200` slots (`55/layer`, `--expert-cache-per-layer`, `3.49 GiB`) | `2,120` slots (`53/layer`, `--expert-cache-per-layer`, `3.36 GiB`) | `1,386` global slots (no `--expert-cache-per-layer`, `2.20 GiB`) | `1,360` slots (`34/layer`, `--expert-cache-per-layer`, `2.16 GiB`) |
| RAM residency / pin | `STRATA_ARENA_PIN_GIB=10`, `--ram-keep-gib 0` | `STRATA_ARENA_PIN_GIB=7`, `--ram-keep-gib 0` | `--resident-experts`, `STRATA_ARENA_PIN_GIB=0`, `STRATA_RESIDENT_HEADROOM_GIB=0.8` | `--resident-experts`, `STRATA_ARENA_PIN_GIB=0`, `STRATA_RESIDENT_HEADROOM_GIB=1.5` |
| `--prefill` | `4096` | `4096` | `4096` | `2048` |
| `--pcie-frac` | `0.25` | `0.25` | `0.25` | `0.42` |
| DFlash2 (`dflash2-q4-sel.pack`) | `--spec 8 --draft-cap 8 --draft-conf 0.35` | `--spec 8 --draft-cap 8 --draft-conf 0.35` | `--spec 6 --draft-cap 6 --draft-conf 0.40` | `--spec 8 --draft-cap 8 --draft-conf 0.35` |
| `--vram-reserve-mib` / conv-cache / vision | `64` / `512 MiB` / `--vision` | `64` / `512 MiB` / `--vision` | `128` / `0` / off | `128` / `0` / off |

- **Common engine flags across all 4 runs:** `--pack qwen4-35b-a3b-ud-iq4_xs --native trunk40-UD-IQ4_XS.gguf --native-dense-gguf trunk40-UD-IQ4_XS.gguf --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-profile expert-profile-iq4-40x256.bin --expert-cache 3000 --pool-affinity p-cores --host-core last --adapt-async 1 --draft dflash2 --draft-tap block-input --draft-fallback none --mtp-draft-vocab draft_vocab.bin`.
- **Common environment variables across all 4 runs (recorded in `results.json`):** `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_RAM_KEEP_GIB=0`, `STRATA_KV_GROW_FLOOR=16`, `STRATA_PREFILL_WARM=0`, `STRATA_DF2_BF16_RING=1`, `STRATA_DF2_SHADOW_SKIP=1`, `STRATA_EXPDEC=1`, `STRATA_GDN_NORM_WARP=1`, `STRATA_GRAPH_PRIO=1`, `STRATA_GR_FUSED=1`, `STRATA_HC_Q8_FAST=1`, `STRATA_HEAD_WIDE2=1`, `STRATA_Q6K_CPASYNC=1`, `STRATA_SELECT_TC_V2=1`, `STRATA_SOLO_DF2_DEFER=1`, `STRATA_SPEC_GUMBEL=1`.

---

## 3. 1M Baseline vs Tuned Observation on 8 GB VRAM / 32 GB Windows

Comparing [`standard-1m-baseline/`](standard-1m-baseline/README.md) (`f0e7a9da`) against [`standard-1m-tuned/`](standard-1m-tuned/README.md) (`a410d3a1`) on the same Windows 11 host:

| Metric (`standard-v1`, 1M) | Baseline (`f0e7a9da`) | Tuned (`a410d3a1`) | Delta |
|---|---:|---:|---:|
| `FileExpertSource` available RAM / locked experts (`engine.log`) | `14.36 GiB` / `12.61 GiB` (`1.48 GiB` OS file-cache fallback warning) | **`18.10 GiB` / `16.05 GiB` (0 warnings, 0 file reads)** | Full RAM residency |
| `short` decode median (TTFT) | `86.3 t/s` (`1.64 s`) | **`107.9 t/s` (`0.91 s`)** | **`+25.0%`** / `-44.5%` TTFT |
| `prompt-4k` prefill / decode | `1,054.6` / `68.8 t/s` | **`1,627.4`** / **`105.9 t/s`** | **`+54.3%`** / **`+53.9%`** |
| `prompt-16k` prefill / decode | `1,315.4` / `77.7 t/s` | **`1,780.8`** / **`89.3 t/s`** | **`+35.4%`** / **`+14.9%`** |
| 4-client concurrency aggregate (3 rounds) | `67.0 / 74.3 / 74.3 t/s` | **`85.8 / 91.0 / 83.0 t/s`** | **`+22.5%`** |

> **Important confound note:** This pair compares **partial OS file-cache fallback + baseline settings** (`14.36 GiB` available RAM at startup in `standard-1m-baseline/engine.log` line 39, `STRATA_RESIDENT_HEADROOM_GIB=1.5`, `--prefill 2048`, `--pcie-frac 0.42`, `--spec 8/0.35`, per-layer slots) against **full RAM residency + tuned settings** (`18.10 GiB` available RAM in `standard-1m-tuned/engine.log` line 39, `STRATA_RESIDENT_HEADROOM_GIB=0.8`, `--prefill 4096`, `--pcie-frac 0.25`, `--spec 6/0.40`, global slots). Do not attribute the entire delta to flags alone; avoiding the 32 GB Windows partial file-cache fallback (see `#8820` and `#8918`) and crossing the `>= 3072` fused prompt-kernel threshold (`engine.log` line 38: chunks `>= 3072` run 40/40 layers on the fused kernels vs staged entry at `2048`) both contribute substantially.

---

## 4. Deployment Notes & Limitations

- **32 GB Windows RAM margin on 1M:** With 1M `q4_0` KV reserving `5.63 GiB` of pinned RAM, `standard-1m-baseline/engine.log` (`14.36 GiB` available -> `12.61 GiB` locked, `1.48 GiB` spilled to OS file cache) vs `standard-1m-tuned/engine.log` (`18.10 GiB` available -> `16.05 GiB` locked, 0 disk reads) shows how tight the `16.05 GiB` non-VRAM expert complement is on a `31.7 GiB` Windows host.
- **Hybrid CPU affinity:** `--pool-affinity p-cores --host-core last` places 5 workers on physical P-cores (logical processors `2,4,6,8,10`) and the host thread on `0`, avoiding E-core stalls on i7-13645HX.
- **Limits:** Hardware-specific to RTX 5060 Laptop 8 GB (`sm_120`, 26 SMs, PCIe x8) + i7-13645HX + 31.7 GiB DDR5-4800 on Windows 11 WDDM. All four `standard-*/` folders are committed verbatim to preserve `results.json` artifact SHA-256 hashes (including non-home `J:\strata\models\...` paths in `engine.log` and the `--track-notes` strings captured at run time; home paths are redacted to `C:\Users\<user>`). No `--track default` run was included.
