# OMP-v3 LoRA GGUF ↔ Safetensors semantic mapping audit

Date: 2026-12-09  
Source commit: `b601316efd045cffc1965bf7f57599d5f5db7405`

## Executive result

The initial literal-name comparison reported zero common names between the LoRA GGUF and PEFT Safetensors files. That is expected: the two formats use different naming schemes, and the GGUF export also fuses LoRA modules for Qwen4 linear-attention blocks. The zero-name overlap is **not evidence of missing weights**.

The binary inventories show an exact count reconciliation:

| Structure | PEFT Safetensors | LoRA GGUF |
|---|---:|---:|
| Attention-block adapter pairs | 10 blocks × 7 = 70 | 10 blocks × 7 = 70 |
| Linear-attention-block adapter pairs | 30 blocks × 6 = 180 | 30 blocks × 5 = 150 |
| Total LoRA A/B pairs | **250** | **220** |
| Total tensors (A and B) | **500** | **440** |

The 30-pair difference is exactly one pair per each of the 30 linear-attention blocks.

## Observed layer pattern

The Safetensors header has 40 layers. Layers 3, 7, 11, 15, 19, 23, 27, 31, 35 and 39 have seven target modules each:

- `self_attn.q_proj`
- `self_attn.k_proj`
- `self_attn.v_proj`
- `self_attn.o_proj`
- shared-expert `gate_proj`, `up_proj`, `down_proj`

The other 30 layers have six target modules each:

- `linear_attn.in_proj_qkv`
- `linear_attn.in_proj_z`
- `linear_attn.out_proj`
- shared-expert `gate_proj`, `up_proj`, `down_proj`

The GGUF inventory follows the same layer partition:

- The ten attention layers contain seven A/B pairs each.
- The 30 linear-attention layers contain five A/B pairs each.
- In those linear-attention layers, GGUF names include `attn_qkv_gate.weight.lora_a/b` and `ssm_out.weight.lora_a/b`, alongside the three shared-expert pairs.

## Strongly indicated export mapping

The shapes support the interpretation that the GGUF exporter fuses the two source linear-attention adapters `in_proj_qkv` and `in_proj_z` into the single `attn_qkv_gate` adapter pair, while mapping `out_proj` to `ssm_out`.

Evidence from the actual inventories:

- Safetensors `in_proj_qkv.lora_A` and `in_proj_z.lora_A` each have shape `[16, 2048]`; the GGUF fused `attn_qkv_gate.lora_a` has shape `[2048, 32]` (GGUF dimension order).
- Safetensors `in_proj_qkv.lora_B` has shape `[8192, 16]` and `in_proj_z.lora_B` has shape `[4096, 16]`; the GGUF fused `attn_qkv_gate.lora_b` has shape `[32, 12288]` (GGUF dimension order).
- Safetensors `out_proj.lora_A/B` dimensions correspond to the GGUF `ssm_out.lora_a/b` dimensions under GGUF's reversed shape convention.
- All three shared-expert adapter pairs remain separately represented.

This is a shape- and count-consistent mapping, not yet a numerical equivalence proof. To establish exact export semantics, the exporter/converter implementation must be inspected or the reconstructed A/B matrices compared numerically after applying the documented fusion operation.

## Consequence for the audit

Do not interpret `common_names = 0`, `gguf_only = 440`, or `safetensors_only = 500` as a failed conversion. Those fields measure literal key equality only and are not a semantic comparison.

The existing `tensor-comparison.md` is retained as the raw literal-name comparison output. This addendum supplies the correct interpretation and count reconciliation. A future comparator should normalize PEFT names to GGUF names and model the linear-attention fusion explicitly.

## Remaining checks

1. Inspect the exact GGUF LoRA exporter mapping for Qwen4 linear-attention modules.
2. Confirm A/B orientation and fusion order from converter source.
3. Numerically compare representative fused matrices against the source Safetensors values; do not infer equality from shapes alone.
4. Verify the LoRA adapter's source base revision. Its `adapter_config.json` reports `revision: null`, so the immutable training-base revision is still unknown.
5. Keep this LoRA conversion audit separate from MTP draft-head compatibility. The 32-tensor MTP GGUF is a distinct artifact and does not contain the PEFT LoRA weights.

## Current decision

The LoRA GGUF and Safetensors inventories are structurally reconcilable at the tensor-count and layer-pattern level. This removes the apparent 60-tensor discrepancy as a red flag, but it does not establish numerical equivalence, PEFT loadability in Strata, or compatibility with the user's GSQ-RCO trunk.
