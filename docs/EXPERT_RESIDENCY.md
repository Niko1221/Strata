# MoE expert residency and profiling

How Strata decides which Mixture-of-Experts (MoE) weights stay in GPU VRAM vs. host RAM, what happens automatically at runtime, and how to build a workload-calibrated knapsack (`hits / MiB`) profile for mixed-quantization models.

## Quick start

### Automatic (no extra calibration step)

For day-to-day serving, enable `--expert-profile-save` (or `"expert_profile_save"` in the run config). As you chat, Strata tracks routed expert frequency, promotes hot experts via the adaptive tier (`STRATA_ADAPT_FETCH`), and periodically writes an updated `STRP` profile ordered by `hits / layer_bytes` (knapsack density) whenever layers have heterogeneous sizes:

```json
{
  "expert_profile_save": "expert-profile-learned.bin",
  "expert_profile_save_every": 10
}
```

Set `STRATA_PROFILE_KNAPSACK=0` to revert to raw frequency ordering. Models whose layers all share the same expert byte size produce identical ordering either way.

### Manual offline calibration (`--dump-routing` + `make_profile.py`)

When a model starts with an uncalibrated sequential profile (for example, a neutral `(0,0)..(L-1,E-1)` table) or when you want peak performance from the first request under VRAM pressure (`--kv-grow` at long context or partial VRAM residency):

1. Check whether an existing profile is an uncalibrated sequential identity table:

```bash
python terminal/tools/make_profile.py --audit path/to/expert-profile.bin
```

2. Capture a routing trace across representative prompts (code, reasoning, prose, structured JSON). If 100% of experts fit in VRAM at short context, add `--vram-reserve-mib` so the cache holds fewer than `n_layers * n_expert` slots and the doorbell path records routing:

```bash
strata --serve --pack path/to/pack --native path/to/model.gguf \
  --max-context 8192 --kv k8v4 --expert-cache auto \
  --vram-reserve-mib 3000 --dump-routing routing.bin
```

3. Build a knapsack (`hits / MiB`) `STRP` profile directly from the GGUF header sizes and captured trace:

```bash
python terminal/tools/make_profile.py routing.bin \
  --gguf path/to/model.gguf \
  --no-base \
  --out path/to/expert-profile-knapsack.bin
```

4. Point `--expert-profile` in your run config at `path/to/expert-profile-knapsack.bin`.

## Why byte density (`hits / MiB`) matters on mixed-quantization MoEs

Dynamic mixed-quantization GGUFs assign higher precision to sensitive early/late layers and lower precision to middle layers. On Qwen4-35B-A3B `UD-IQ2_S` (`40 x 256` experts, `10,928 MiB` total), expert blob sizes span three tiers:

| Layer range | Single-expert blob size | Relative VRAM cost |
| --- | --- | --- |
| `L00..L23` | `1,073,152 B` (`1.023 MiB`) | `1.000x` |
| `L24..L31` | `1,122,304 B` (`1.070 MiB`) | `1.046x` |
| `L32..L39` | `1,253,376 B` (`1.195 MiB`) | `1.168x` |

Under a fixed VRAM budget, ranking strictly by `hits / layer_bytes` keeps more decode hits resident per MiB than size-blind frequency and avoids evicting entire tail layers as happens with a sequential identity profile.

## Choosing between `--kv-grow` and `--kv-resident`

| Mode | Best for | Tradeoff |
| --- | --- | --- |
| `--kv-grow` + calibrated `STRP` + `--expert-profile-save` | General daily serving with safe desktop VRAM headroom (`>= 512 MiB` free) | Keeps 100% of experts in VRAM on short contexts; borrows expert slots only when context grows (`32K..128K`), then refills them via `kvg_trim`. |
| `--kv-resident 20480` + calibrated `STRP` | Heavy `64K..128K` long-context decode on 16 GiB GPUs | Caps VRAM KV at `20,480` cells (streaming older KV blocks from pinned RAM) so nearly all experts remain in VRAM even at `128K`. |

## Measured impact

> **Measured on:** NVIDIA RTX 5060 Ti 16 GiB (`sm_120a`, GDDR7, PCIe Gen 4 x8), AMD Ryzen 9 5900XT, 128 GB DDR4-3200 (WSL2 Linux), Qwen4-35B-A3B `UD-IQ2_S` (`--kv k8v4`, MTP3), Strata `0.2.26` (`0.1.74`), held-out multi-domain decode prompts after 4-domain `--dump-routing` capture (`236,920` records).

| Regime | Sequential identity baseline | Calibrated knapsack (`hits / MiB`) | Delta |
| --- | --- | --- | --- |
| `75%` partial VRAM residency (`--vram-reserve-mib 3800`, `7,487 / 10,240` slots) | `113.12 tok/s` (`80.39%` hit, `ADAPT=0`) | `158.41 tok/s` (`98.08%`, `ADAPT=0`) / `160.68 tok/s` (`98.16%`, `ADAPT=2`) | **`+40.0%` / `+42.0%`** |
| `128K` filled context (`--kv-grow`, `9,326 / 10,240` slots) | `123.85 tok/s` (`91.63%` hit) | `141.79 tok/s` (`99.05%` hit) | **`+14.5%`** |
| `128K` filled context (`--kv-resident 32768`, `100%` VRAM experts; use `20480` for desktop headroom) | `123.85 tok/s` (baseline `--kv-grow`) | `156.89 tok/s` (`92.12%` KV hit) | **`+26.7%`** |

These optimizations are hardware-agnostic: any GPU (8 GiB to 48 GiB+) running a heterogeneous MoE model under partial VRAM residency or elastic KV benefits automatically.

## Options and environment variables

| Setting | Scope | Default | Description |
| --- | --- | --- | --- |
| `STRATA_PROFILE_KNAPSACK` | Engine (`--expert-profile-save`) | `1` (on for heterogeneous layouts) | Ranks learned profiles by `heat / layer_bytes[layer]`. Set `0` for raw frequency. |
| `--gguf PATH [...]` | `terminal/tools/make_profile.py` | Off | Reads per-layer expert byte sizes and geometry (`n_layer`, `n_expert`) directly from GGUF headers for offline knapsack ranking. |
| `--layer-bytes B0,B1,...` | `terminal/tools/make_profile.py` | Off | Explicit per-layer expert byte sizes when GGUF files are not present locally. |
| `--no-knapsack` | `terminal/tools/make_profile.py` | Off | Disables byte-density ranking even when `--gguf` or `--layer-bytes` is supplied. |
| `--audit PATH` | `terminal/tools/make_profile.py` | Off | Reports profile geometry and whether the file is an uncalibrated neutral (`layer-major` or `interleaved`) table. |
