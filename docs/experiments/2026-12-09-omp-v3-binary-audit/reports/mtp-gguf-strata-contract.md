# OMP-v3 MTP GGUF to Strata runtime contract

Date: 2026-12-09

## Scope

Static source-level comparison of the published 32-tensor OMP-v3 MTP Q4_K_M GGUF inventory against:

- `terminal/tools/qwen4_mtp_rt.py` (GGUF reader/packer and Safetensors packer)
- `engine/src/core/mtp.cpp` (runtime tensor requirements and execution path)
- `ggml-org/llama.cpp/conversion/qwen4exp.py` (upstream Qwen4 GGUF export transformations)

This is not a conversion run or runtime validation.

## Structural match

The audited GGUF contains 32 tensors:

- 30 tensors in `blk.40.*`
- `token_embd.weight`
- `output.weight`

The Strata GGUF packer derives the draft block as:

`trunk = qwen4exp.block_count - qwen4exp.nextn_predict_layers`

and then reads the `blk.<trunk>.*` tensors. The audited tensor inventory has the expected `blk.40.*` namespace. The exact metadata values were not preserved in the first audit JSON, so the relationship `block_count - nextn_predict_layers = 40` still needs to be read from the binary itself.

The packer requires the following families, all represented in the audited inventory:

- MTP embedding/hidden norms and `nextn.eh_proj`
- attention hyper-connection norm, merged down/inject projection and up projection
- Q/K/V/O projections and Q/K norms
- MLP hyper-connection norm, merged down/inject projection and up projection
- router and shared-expert gate/up/down tensors
- routed expert gate/up/down tensors
- final hyper-connection mixer norm/down/up tensors

The two embedding/head tensors are part of the GGUF artifact but the Strata runtime packer obtains the draft's needed data from the MTP block mapping; they are not counted as block-local required tensors.

## QSA indexer tensors

The source GGUF includes three indexer tensors:

- `blk.40.indexer.q_proj.weight`
- `blk.40.indexer.k_proj.weight`
- `blk.40.indexer.k_norm.weight`

The upstream exporter splits the source `index_qk_proj` into Q and K projections and applies the Gemma zero-centred norm correction to the indexer Q/K layer norms.

Strata's Safetensors packer has an optional path for `self_attn.indexer.index_qk_proj.weight` plus its Q/K layer norms. Its GGUF packer does not emit the indexer tensors. This is not currently a blocker for the inspected runtime: `engine/src/core/mtp.cpp` documents the drafter's own attention as dense attention and explicitly says no indexer state is read. The required-weight list also does not include indexer tensors. The indexer tensors may remain unused in this runtime route; their omission from `dense.bin` should be documented, not treated as an adapter or model corruption.

## RMSNorm offset

The offset convention is consistent across the two supported input routes:

- Upstream Qwen4 conversion applies the Gemma zero-centred RMSNorm correction (`+1`) to ordinary norm weights through its inherited Qwen3-Next/Qwen3.5 conversion path. The Qwen4 exporter explicitly adds `+1` for the indexer Q/K layer norms that the inherited generic rule does not catch.
- Strata's Safetensors MTP packer defaults to `norm_offset=1.0` and adds it to every norm vector.
- Strata's GGUF MTP packer explicitly documents that GGUF norms already contain the `+1.0` offset and writes them directly, without adding it a second time.

Therefore, the published llama.cpp-style MTP GGUF must go through the GGUF packer path. Do not pass GGUF norm vectors through the Safetensors offset operation or add another `+1.0`.

## Read-only preflight added

`validate_mtp_gguf.py` prints the actual GGUF metadata values used by the packer, derives the trunk layer, checks the required tensor names, and verifies that the derived MTP block is `blk.40`. It only reads the GGUF metadata and tensor directory; it does not dequantize tensor payloads, create runtime files, or run inference.

Run it in the existing audit venv on the MSI:

```bash
RUN="$HOME/omp-v3-binary-audit"
curl -fsSL "https://raw.githubusercontent.com/robertosantosx2/Strata/9ea936b9c4e14e35336b232387991922881a58d2/docs/experiments/2026-12-09-omp-v3-binary-audit/validate_mtp_gguf.py" -o "$RUN/validate_mtp_gguf.py"
cd "$RUN"
. .venv/bin/activate
python validate_mtp_gguf.py
```

The command above fetches the read-only script directly from the published PR branch into the existing audit folder. Expected runtime is a few seconds; check for the final `PASS` line and the printed `block_count`, `nextn_predict_layers`, and `derived_trunk_layer=40`.

## Current decision

- Static tensor-name compatibility: **looks complete** against the packer's required tensor list.
- MTP block placement: **not yet verified from decoded GGUF metadata**; read-only preflight is prepared.
- Norm offset: **source-level convention matched**; avoid double offset.
- QSA indexer omission: **not a blocker for the inspected dense-attention runtime path**.
- Conversion to `rt/`, packer tests, and MSI runtime: **not yet run**.

No claim of inference compatibility or performance is made until the preflight, actual packer conversion, runtime smoke test, and output-parity checks pass.
