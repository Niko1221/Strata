# Looped Qwen3.8-Flash-Next Adapter (`--loop-adapter`)

Opt-in support for running **Looped `Qwen3.8-Flash-Next` (125B-A6B MoE + 51.2B PLE N-gram, `qwen4_exp`)** adapters directly inside Strata's RAM-offloaded CUDA engine.

When `--loop-adapter` is omitted, Strata executes the exact stock 48-layer forward path with zero overhead.

## CLI Options

- `--loop-adapter FILE`: path to the Looped adapter `.safetensors` checkpoint (reads optional sibling `.json` metadata for `core_start`, `core_end`, `coda_lora_layers`, `lora_alpha`, `t_max`, `mode`).
- `--loop-passes N`: number of recurrent passes `T` over the core layers `[core_start, core_end)` (default `2` when `--loop-adapter` is set; supports `2..8`).
- `--loop-cd-omega F`: optional ratio-preserving LoopCD-Hidden weight applied after the final recurrent pass (default `0.0`).

## Architecture & Memory

- **Zero weight duplication:** extra core passes (`p = 1 .. T-1` over layers `16..31`) reuse the exact same quantized dense weights, VRAM expert cache, and RAM-offloaded MoE experts as pass `0`.
- **Per-pass isolated state:** `SessionState` allocates distinct GDN recurrent/conv states (`+(T-1) * 12`) and QSA KV/indexer states (`+(T-1) * 4`) for extra core passes so recurrent refinement never aliases pass `0` memory.
- **Bit-exact FP32 recurrence & LoRA math:**
  - `HCWorkspaceEntry`: 4-stream grouped RMSNorm (`eps = 1e-6`), per-stream RMS-matched anchor interpolation, and pre-folded `(p_idx, rem_idx)` low-rank entry gate.
  - `HCCrossPassMixer`: per-step 4-stream grouped RMSNorm + low-rank cross-pass delta with pre-folded `gamma` and `delta_kappa`.
  - Pre-folded per-pass LoRAs on all core projections (GDN `qkv/z/a/b/out`, QSA `q/k/v/o`, MoE router `gate`, shared expert `gate/up/down`) plus coda LoRAs on layers `32..39`.
  - Adapter VRAM footprint: `~268 MiB` FP32 for `T = 2`.
- **Both paths covered:** chunked prompt prefill (`Prefill`, cuBLAS-accelerated LoRA/Mixer/WorkspaceEntry GEMMs) and CUDA-graph decode (`Verifier`).
- **Full Strata stack compatibility:** works seamlessly with Strata's 8-channel resident RAM expert arena, `--ple-io ram|direct`, `--expert-cache auto`, `--kv int8`, `DFlash2` speculative drafting (`--draft dflash2 --spec 4`), and multi-GPU `--layer-split auto` (automatically keeps the recurrent core `[core_start, core_end)` intact on a single GPU stage with zero cross-GPU pass ping-pong).

## Example (Single GPU + RAM Expert Arena + DFlash2)

```bash
STRATA_HC_Q8=1 STRATA_ROUTE_TAIL_SKIP=0 STRATA_NO_LARGEPAGES=1 \
./strata \
  --pack /path/to/packs/ud-iq4_xs \
  --native /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
  --ple-gguf /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf \
  --expert-profile terminal/data/expert-profile.bin \
  --expert-cache auto \
  --prefill auto \
  --max-context 32768 \
  --kv int8 \
  --mtp /path/to/mtp/rt \
  --draft dflash2 \
  --draft-model /path/to/qwen3.8-flash-next-dflash2.q4_0-selq4.pack \
  --mtp-draft-vocab /path/to/draft_vocab.bin \
  --spec 4 \
  --draft-conf 0.5 \
  --gpu 0 \
  --loop-adapter /path/to/ckpt_final.safetensors \
  --loop-passes 2 \
  --tokens-file prompt_tokens.txt \
  --max-new 512
```

For multi-GPU OpenAI-compatible serving (`--serve` / `serve.server`), add `--gpu 0,1 --layer-split auto` (for 2–4 GPUs, Strata automatically places cuts outside `(core_start, core_end)`, e.g., `K=16` or `K=32` on 2 GPUs, `K=16,32` on 3 GPUs).

## Credits

- Recurrent core architecture inspired by [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
- Engine based on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT).
