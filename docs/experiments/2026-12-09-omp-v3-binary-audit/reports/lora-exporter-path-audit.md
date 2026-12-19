# OMP-v3 LoRA exporter path audit

Date: 2026-12-09

## Executive result

**Resolved at source and pipeline level.** The 30-pair discrepancy between the PEFT Safetensors inventory (250 A/B pairs) and the published LoRA GGUF inventory (220 A/B pairs) is explained by OMP-v3's explicit post-conversion `merge-qkv-gate` transformation. It is not a missing-weight defect. The transformation is performed by OMP's utility, not by the generic llama.cpp LoRA converter.

The published model card describes the GGUF as an F16 llama.cpp adapter with merged `attn_qkv_gate` tensors. OMP's pipeline documents the sequence `convert_lora_to_gguf.py` followed by `tools/lora_adapters.py merge-qkv-gate`.

## Pinned source evidence

- [OMP `tools/lora_adapters.py`](https://github.com/wolfiesch/omp-lora/blob/4db1d5a80d70f230c5a3c66ad59482e5dbfc2d16/tools/lora_adapters.py), commit `4db1d5a80d70f230c5a3c66ad59482e5dbfc2d16`.
- [OMP `docs/pipeline.md`](https://github.com/wolfiesch/omp-lora/blob/bac521d9cce5243e50172dace8892c5c4da703bb/docs/pipeline.md), commit `bac521d9cce5243e50172dace8892c5c4da703bb`.
- [Published OMP-v3 LoRA model card](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora).
- [llama.cpp `conversion/qwen.py`](https://github.com/ggml-org/llama.cpp/blob/f65aea3569828d3793785562a66080cbace65c21/conversion/qwen.py), blob `f65aea3569828d3793785562a66080cbace65c21`.

The Qwen4 base-model exporter maps the linear-attention QKV and gate base weights into one `attn_qkv_gate` projection. The generic llama.cpp LoRA path does not automatically merge those LoRA factors: `_merge_shared_input()` bypasses its normal shared-input fusion when the tensor exposes `get_lora_A_B()`. OMP therefore runs its own explicit fix-up after conversion.

## Exact matrix construction

For each linear-attention block, the generic converter emits two independent LoRA updates:

- `ΔWq = Bq @ Aq`
- `ΔWz = Bz @ Az`

Both have rank `r=16`. OMP's `merge_qkv_gate()` rewrites them as one LoRA update for the concatenated base projection:

- `Amerged = concat(Aq, Az, axis=0)`, with rank `2r=32`.
- `Bmerged` is block diagonal: `Bq` in the upper-left block and `Bz` in the lower-right block.
- The utility multiplies `Bmerged` by `2.0`.

The block-diagonal product preserves the concatenated update:

`Bmerged @ Amerged = [Bq @ Aq ; Bz @ Az]`

llama.cpp scales each LoRA tensor by `alpha / rank`. Doubling the rank from 16 to 32 halves that scale, so doubling `Bmerged` preserves the original effective update at the same `adapter.lora.alpha`. This scale correction is explicitly documented and implemented in OMP's utility.

## Exact count reconciliation

| Stage | A/B pairs | Individual tensors |
|---|---:|---:|
| PEFT Safetensors | 250 | 500 |
| Generic llama.cpp conversion | 250 | 500 |
| OMP `merge-qkv-gate` result | 220 | 440 |

The 30 linear-attention blocks each replace two pairs (QKV and gate) with one fused pair. Four tensors become two per block: a reduction of 60 individual tensors, exactly matching the observed 500-to-440 difference.

The audited published GGUF contains one `attn_qkv_gate` A/B pair per linear-attention block. Its A shape `[2048, 32]` and B shape `[32, 12288]` in the audit's GGUF dimension convention are consistent with rank 32.

## What remains to verify

**Established:** the OMP fix-up source, algebra, rank doubling, factor-of-two scale correction, layer scope, output naming, and tensor-count reconciliation.

**Not independently recomputed from raw converter output:** a per-layer numerical comparison between the published GGUF A/B matrices and the result of applying OMP's utility to the unmodified converter output. This remains a useful binary-integrity check, but it is no longer an unresolved explanation for the count difference.

## Decision

- The 30-pair difference is explained by OMP's intentional QKV/gate consolidation.
- Do not classify the 60 removed raw tensor entries as missing weights.
- Keep the numerical reconstruction as a separate optional integrity check; do not block the MTP packer work on it.
- The adapter remains tied to the OMP-v3 adapted trunk. This audit does not establish compatibility with the user's GSQ-RCO IQ3_XXS trunk.