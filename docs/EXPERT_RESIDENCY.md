# MoE expert residency and profiling

How Strata decides which Mixture-of-Experts (MoE) weights stay in GPU VRAM vs. host RAM, what `--expert-profile-save` records at runtime, and how to audit or build a calibrated profile (`make_profile.py`) including opt-in knapsack (`hits / MiB`) byte-density ranking for mixed-quantization models.

## Neutral vs. calibrated profiles

When a model does not ship with a workload-calibrated `STRP` profile, Strata generates an **interleaved** neutral table (`(0,0), (1,0), ..., (L-1,0), (0,1), ...`) that spreads resident slots evenly across all layers. By contrast, a synthetic `layer-major` table (`(0,0), (0,1), ...`) packs early layers first and can evict entire late layers under partial VRAM residency.

Check whether an existing profile file is an uncalibrated neutral (`layer-major` or `interleaved`) table:

```bash
python terminal/tools/make_profile.py --audit path/to/expert-profile.bin
```

If you pass an uncalibrated neutral table to `--base` without `--reorder` or `--no-base`, `make_profile.py` prints a warning to stderr because a complete base otherwise hides the trace order.

## Automatic runtime learning (`--expert-profile-save`)

For daily serving, enable `--expert-profile-save` (or `"expert_profile_save"` in the run config). As you serve prompts, Strata counts routed experts, promotes hot experts via the adaptive tier (`STRATA_ADAPT_FETCH`), and periodically writes an updated `STRP` profile:

```json
{
  "expert_profile_save": "expert-profile-learned.bin",
  "expert_profile_save_every": 10
}
```

- **Default path (unchanged):** `rank_learned_profile` places currently resident experts ahead of non-resident experts, and orders within each group by raw routing heat (then prior rank, then index).
- **Opt-in byte-density ranking (`STRATA_PROFILE_KNAPSACK=1`):** When `STRATA_PROFILE_KNAPSACK=1` is set and layers have heterogeneous expert byte sizes, `rank_learned_profile` scores experts by `heat / layer_bytes[layer]` (hits per byte) within the resident group and within the non-resident group, breaking equal-density ties by raw heat, prior rank, and index. Cross-boundary promotion during serving remains controlled by `STRATA_ADAPT_FETCH`.
- Models whose layers all share the same expert byte size produce bit-for-bit identical ordering with or without `STRATA_PROFILE_KNAPSACK=1`.

## Manual offline calibration (`--dump-routing` + `make_profile.py`)

When you want a workload-calibrated profile before serving under partial VRAM residency:

1. Capture a routing trace across representative prompts. If 100% of experts fit in VRAM at short context, add `--vram-reserve-mib` so the cache holds fewer than `n_layers * n_expert` slots and records routing:

```bash
strata --serve --pack path/to/pack --native path/to/model.gguf \
  --max-context 8192 --kv k8v4 --expert-cache auto \
  --vram-reserve-mib 3000 --dump-routing routing.bin
```

2. Build a `STRP` profile from the captured trace. Pass `--gguf` (or `--layer-bytes`) to opt into knapsack (`hits / layer_bytes`) ranking using per-layer expert blob sizes read from the GGUF header, or add `--no-knapsack` for raw routing frequency:

```bash
python terminal/tools/make_profile.py routing.bin \
  --gguf path/to/model.gguf \
  --no-base \
  --out path/to/expert-profile-knapsack.bin
```

3. Point `--expert-profile` in your run config at `path/to/expert-profile-knapsack.bin`.

## Per-layer byte spread on mixed-quantization MoEs

Dynamic mixed-quantization GGUFs assign higher bit-width quantizations to sensitive layers and smaller quantizations to other layers. For example, on Qwen4-35B-A3B `UD-IQ2_S` (`40 x 256` experts, `10,928 MiB` total), GGUF header expert blob sizes span three tiers (`1.168x` spread):

| Layer range | Single-expert blob size | Relative VRAM cost |
| --- | --- | --- |
| `L00..L23` | `1,073,152 B` (`1.023 MiB`) | `1.000x` |
| `L24..L31` | `1,122,304 B` (`1.070 MiB`) | `1.046x` |
| `L32..L39` | `1,253,376 B` (`1.195 MiB`) | `1.168x` |

Under a fixed VRAM budget, ranking by `hits / layer_bytes` packs more resident expert slots per MiB than size-blind frequency.

## Tradeoffs and empirical status

- **Calibration vs. uncalibrated neutral:** Workload-calibrated profiles reduce expert misses compared to uncalibrated neutral tables under partial VRAM residency.
- **Knapsack (`hits / MiB`) vs. calibrated raw frequency (`--no-knapsack`):** In independent Windows 11 measurements on RTX 5080 and RTX 4060 Ti with `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`1.54x` per-layer size spread), knapsack packed `+3` to `+20` extra resident expert slots with `256/256` bit-exact greedy parity, while isolated decode speed vs. calibrated raw frequency stayed within run-to-run noise (`-3.8%` to `+1.2%`) because hit rates were already `~96-97%`.
- Because isolated decode speedup over calibrated raw frequency is workload-dependent and not uniformly faster across measured setups, runtime `STRATA_PROFILE_KNAPSACK` defaults to off (`0`) and is opt-in (`STRATA_PROFILE_KNAPSACK=1`).

## KV cache modes (orthogonal to expert ranking)

Expert profile ordering only affects runs with partial expert residency (`slots < n_layers * n_expert`). Choosing how KV cache shares VRAM is a separate tradeoff:

| Mode | Best for | Tradeoff |
| --- | --- | --- |
| `--kv-grow` + calibrated `STRP` + `--expert-profile-save` | General daily serving with safe desktop VRAM headroom (`>= 512 MiB` free) | Keeps 100% of experts in VRAM on short contexts; borrows expert slots only as context grows (`32K..128K`), then refills them via `kvg_trim`. |
| `--kv-resident 20480` | Heavy `64K..128K` long-context decode on 16 GiB GPUs | Caps VRAM KV cells (streaming older KV blocks from pinned RAM) so most or all experts stay resident in VRAM; at 100% expert residency, expert profile ordering has no effect. |

## Options and environment variables

| Setting | Scope | Default | Description |
| --- | --- | --- | --- |
| `STRATA_PROFILE_KNAPSACK` | Engine (`--expert-profile-save`) | `0` (off; opt-in via `1`) | When set to `1` on heterogeneous layouts, ranks learned profiles by `heat / layer_bytes[layer]` within resident and non-resident groups. |
| `--gguf PATH [...]` | `terminal/tools/make_profile.py` | Off | Reads per-layer expert byte sizes and geometry (`n_layer`, `n_expert`) from GGUF headers for offline knapsack ranking. Cannot be combined with `--layer-bytes`. |
| `--layer-bytes B0,B1,...` | `terminal/tools/make_profile.py` | Off | Explicit per-layer expert byte sizes when GGUF files are not present locally. Cannot be combined with `--gguf`. |
| `--no-knapsack` | `terminal/tools/make_profile.py` | Off | Disables byte-density ranking even when `--gguf` or `--layer-bytes` is supplied. |
| `--audit PATH` | `terminal/tools/make_profile.py` | Off | Reports profile geometry and whether the file is an uncalibrated neutral (`layer-major` or `interleaved`) table. |
