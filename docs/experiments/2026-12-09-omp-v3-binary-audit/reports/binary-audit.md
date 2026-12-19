# Qwen4 OMP-v3 — Binary artifact audit

Generated locally from downloaded artifacts.

## Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf

- Size: 1288912480 bytes
- SHA-256: `c1f90c14b954a746172700ebc79185dbf86e5bc5e32dceca9744a6dd7b4bdfeb`
- Tensor count: 32

| Tensor | Shape | Type | Offsets |
|---|---|---|---|
| `output.weight` | `[2048, 248320]` | `14` | `` |
| `token_embd.weight` | `[2048, 248320]` | `12` | `` |
| `blk.40.attn_k.weight` | `[2048, 512]` | `12` | `` |
| `blk.40.attn_k_norm.weight` | `[256]` | `0` | `` |
| `blk.40.attn_output.weight` | `[4096, 2048]` | `12` | `` |
| `blk.40.attn_q.weight` | `[2048, 8192]` | `12` | `` |
| `blk.40.attn_q_norm.weight` | `[256]` | `0` | `` |
| `blk.40.attn_v.weight` | `[2048, 512]` | `14` | `` |
| `blk.40.ffn_down_exps.weight` | `[512, 2048, 256]` | `14` | `` |
| `blk.40.ffn_down_shexp.weight` | `[512, 2048]` | `14` | `` |
| `blk.40.ffn_gate_exps.weight` | `[2048, 512, 256]` | `12` | `` |
| `blk.40.ffn_gate_inp.weight` | `[2048, 256]` | `0` | `` |
| `blk.40.ffn_gate_inp_shexp.weight` | `[2048]` | `0` | `` |
| `blk.40.ffn_gate_shexp.weight` | `[2048, 512]` | `12` | `` |
| `blk.40.ffn_up_exps.weight` | `[2048, 512, 256]` | `12` | `` |
| `blk.40.ffn_up_shexp.weight` | `[2048, 512]` | `12` | `` |
| `blk.40.hc_attn_down_inject.weight` | `[8192, 260]` | `30` | `` |
| `blk.40.hc_attn_norm.weight` | `[8192]` | `0` | `` |
| `blk.40.hc_attn_up.weight` | `[256, 8192]` | `30` | `` |
| `blk.40.hc_ffn_down_inject.weight` | `[8192, 260]` | `30` | `` |
| `blk.40.hc_ffn_norm.weight` | `[8192]` | `0` | `` |
| `blk.40.hc_ffn_up.weight` | `[256, 8192]` | `30` | `` |
| `blk.40.indexer.k_norm.weight` | `[128]` | `0` | `` |
| `blk.40.indexer.k_proj.weight` | `[2048, 128]` | `30` | `` |
| `blk.40.indexer.q_norm.weight` | `[128]` | `0` | `` |
| `blk.40.indexer.q_proj.weight` | `[2048, 512]` | `30` | `` |
| `blk.40.nextn.eh_proj.weight` | `[4096, 2048]` | `12` | `` |
| `blk.40.nextn.enorm.weight` | `[2048]` | `0` | `` |
| `blk.40.nextn.hc_head_down.weight` | `[8192, 256]` | `30` | `` |
| `blk.40.nextn.hc_head_norm.weight` | `[8192]` | `0` | `` |
| `blk.40.nextn.hc_head_up.weight` | `[256, 8192]` | `30` | `` |
| `blk.40.nextn.hnorm.weight` | `[8192]` | `0` | `` |

## Qwen4-35B-A3B-omp-v3-lora-f16.gguf

- Size: 50167424 bytes
- SHA-256: `be8617a284b66a6ffbc9ddb370505af55902d5b25a7fd860abfdbda21024de16`
- Tensor count: 440

| Tensor | Shape | Type | Offsets |
|---|---|---|---|
| `blk.0.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.0.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.1.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.1.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.10.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.10.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.12.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.12.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.13.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.13.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.14.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.14.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.16.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.16.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.17.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.17.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.18.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.18.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.2.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.2.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.20.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.20.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.21.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.21.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.22.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.22.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.24.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.24.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.25.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.25.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.26.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.26.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.28.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.28.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.29.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.29.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.30.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.30.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.32.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.32.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.33.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.33.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.34.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.34.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.36.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.36.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.37.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.37.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.38.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.38.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.4.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.4.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.5.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.5.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.6.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.6.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.8.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.8.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.9.attn_qkv_gate.weight.lora_a` | `[2048, 32]` | `1` | `` |
| `blk.9.attn_qkv_gate.weight.lora_b` | `[32, 12288]` | `1` | `` |
| `blk.0.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.0.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.0.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.0.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.0.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.0.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.0.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.0.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.1.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.1.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.1.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.1.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.1.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.1.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.1.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.1.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.10.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.10.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.10.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.10.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.10.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.10.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.10.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.10.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.11.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.11.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.11.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.11.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.11.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.11.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.11.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.11.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.11.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.11.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.11.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.11.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.11.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.11.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.12.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.12.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.12.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.12.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.12.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.12.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.12.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.12.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.13.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.13.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.13.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.13.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.13.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.13.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.13.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.13.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.14.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.14.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.14.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.14.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.14.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.14.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.14.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.14.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.15.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.15.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.15.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.15.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.15.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.15.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.15.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.15.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.15.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.15.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.15.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.15.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.15.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.15.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.16.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.16.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.16.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.16.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.16.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.16.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.16.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.16.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.17.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.17.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.17.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.17.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.17.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.17.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.17.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.17.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.18.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.18.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.18.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.18.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.18.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.18.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.18.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.18.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.19.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.19.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.19.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.19.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.19.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.19.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.19.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.19.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.19.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.19.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.19.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.19.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.19.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.19.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.2.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.2.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.2.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.2.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.2.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.2.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.2.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.2.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.20.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.20.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.20.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.20.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.20.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.20.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.20.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.20.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.21.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.21.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.21.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.21.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.21.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.21.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.21.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.21.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.22.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.22.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.22.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.22.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.22.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.22.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.22.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.22.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.23.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.23.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.23.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.23.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.23.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.23.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.23.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.23.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.23.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.23.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.23.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.23.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.23.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.23.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.24.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.24.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.24.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.24.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.24.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.24.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.24.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.24.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.25.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.25.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.25.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.25.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.25.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.25.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.25.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.25.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.26.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.26.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.26.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.26.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.26.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.26.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.26.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.26.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.27.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.27.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.27.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.27.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.27.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.27.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.27.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.27.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.27.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.27.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.27.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.27.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.27.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.27.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.28.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.28.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.28.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.28.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.28.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.28.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.28.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.28.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.29.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.29.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.29.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.29.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.29.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.29.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.29.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.29.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.3.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.3.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.3.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.3.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.3.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.3.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.3.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.3.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.3.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.3.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.3.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.3.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.3.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.3.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.30.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.30.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.30.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.30.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.30.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.30.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.30.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.30.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.31.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.31.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.31.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.31.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.31.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.31.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.31.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.31.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.31.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.31.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.31.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.31.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.31.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.31.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.32.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.32.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.32.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.32.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.32.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.32.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.32.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.32.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.33.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.33.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.33.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.33.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.33.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.33.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.33.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.33.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.34.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.34.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.34.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.34.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.34.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.34.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.34.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.34.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.35.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.35.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.35.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.35.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.35.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.35.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.35.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.35.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.35.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.35.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.35.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.35.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.35.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.35.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.36.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.36.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.36.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.36.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.36.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.36.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.36.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.36.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.37.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.37.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.37.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.37.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.37.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.37.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.37.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.37.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.38.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.38.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.38.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.38.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.38.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.38.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.38.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.38.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.39.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.39.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.39.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.39.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.39.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.39.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.39.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.39.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.39.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.39.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.39.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.39.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.39.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.39.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.4.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.4.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.4.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.4.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.4.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.4.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.4.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.4.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.5.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.5.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.5.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.5.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.5.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.5.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.5.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.5.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.6.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.6.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.6.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.6.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.6.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.6.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.6.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.6.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.7.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.7.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.7.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.7.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.7.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.7.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.7.attn_k.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.7.attn_k.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.7.attn_output.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.7.attn_output.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.7.attn_q.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.7.attn_q.weight.lora_b` | `[16, 8192]` | `1` | `` |
| `blk.7.attn_v.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.7.attn_v.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.8.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.8.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.8.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.8.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.8.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.8.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.8.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.8.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.9.ssm_out.weight.lora_a` | `[4096, 16]` | `1` | `` |
| `blk.9.ssm_out.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.9.ffn_down_shexp.weight.lora_a` | `[512, 16]` | `1` | `` |
| `blk.9.ffn_down_shexp.weight.lora_b` | `[16, 2048]` | `1` | `` |
| `blk.9.ffn_gate_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.9.ffn_gate_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |
| `blk.9.ffn_up_shexp.weight.lora_a` | `[2048, 16]` | `1` | `` |
| `blk.9.ffn_up_shexp.weight.lora_b` | `[16, 512]` | `1` | `` |

## adapter_model.safetensors

- Size: 76755200 bytes
- SHA-256: `e90db3faf59d24b3ec7c3433565d5aa57d094ef824d2ad34aafeed8246cf66f4`
- Tensor count: 500

| Tensor | Shape | Type | Offsets |
|---|---|---|---|
| `base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[0, 131072]` |
| `base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[131072, 655360]` |
| `base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[655360, 786432]` |
| `base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[786432, 1048576]` |
| `base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[1048576, 1310720]` |
| `base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[1310720, 1441792]` |
| `base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[1441792, 1474560]` |
| `base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[1474560, 1605632]` |
| `base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[1605632, 1736704]` |
| `base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[1736704, 1769472]` |
| `base_model.model.model.language_model.layers.0.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[1769472, 1900544]` |
| `base_model.model.model.language_model.layers.0.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[1900544, 1933312]` |
| `base_model.model.model.language_model.layers.1.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[1933312, 2064384]` |
| `base_model.model.model.language_model.layers.1.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[2064384, 2588672]` |
| `base_model.model.model.language_model.layers.1.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[2588672, 2719744]` |
| `base_model.model.model.language_model.layers.1.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[2719744, 2981888]` |
| `base_model.model.model.language_model.layers.1.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[2981888, 3244032]` |
| `base_model.model.model.language_model.layers.1.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[3244032, 3375104]` |
| `base_model.model.model.language_model.layers.1.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[3375104, 3407872]` |
| `base_model.model.model.language_model.layers.1.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[3407872, 3538944]` |
| `base_model.model.model.language_model.layers.1.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[3538944, 3670016]` |
| `base_model.model.model.language_model.layers.1.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[3670016, 3702784]` |
| `base_model.model.model.language_model.layers.1.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[3702784, 3833856]` |
| `base_model.model.model.language_model.layers.1.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[3833856, 3866624]` |
| `base_model.model.model.language_model.layers.10.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[3866624, 3997696]` |
| `base_model.model.model.language_model.layers.10.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[3997696, 4521984]` |
| `base_model.model.model.language_model.layers.10.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[4521984, 4653056]` |
| `base_model.model.model.language_model.layers.10.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[4653056, 4915200]` |
| `base_model.model.model.language_model.layers.10.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[4915200, 5177344]` |
| `base_model.model.model.language_model.layers.10.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[5177344, 5308416]` |
| `base_model.model.model.language_model.layers.10.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[5308416, 5341184]` |
| `base_model.model.model.language_model.layers.10.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[5341184, 5472256]` |
| `base_model.model.model.language_model.layers.10.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[5472256, 5603328]` |
| `base_model.model.model.language_model.layers.10.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[5603328, 5636096]` |
| `base_model.model.model.language_model.layers.10.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[5636096, 5767168]` |
| `base_model.model.model.language_model.layers.10.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[5767168, 5799936]` |
| `base_model.model.model.language_model.layers.11.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[5799936, 5832704]` |
| `base_model.model.model.language_model.layers.11.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[5832704, 5963776]` |
| `base_model.model.model.language_model.layers.11.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[5963776, 6094848]` |
| `base_model.model.model.language_model.layers.11.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[6094848, 6127616]` |
| `base_model.model.model.language_model.layers.11.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[6127616, 6258688]` |
| `base_model.model.model.language_model.layers.11.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[6258688, 6291456]` |
| `base_model.model.model.language_model.layers.11.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[6291456, 6422528]` |
| `base_model.model.model.language_model.layers.11.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[6422528, 6455296]` |
| `base_model.model.model.language_model.layers.11.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[6455296, 6717440]` |
| `base_model.model.model.language_model.layers.11.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[6717440, 6848512]` |
| `base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[6848512, 6979584]` |
| `base_model.model.model.language_model.layers.11.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[6979584, 7503872]` |
| `base_model.model.model.language_model.layers.11.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[7503872, 7634944]` |
| `base_model.model.model.language_model.layers.11.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[7634944, 7667712]` |
| `base_model.model.model.language_model.layers.12.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[7667712, 7798784]` |
| `base_model.model.model.language_model.layers.12.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[7798784, 8323072]` |
| `base_model.model.model.language_model.layers.12.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[8323072, 8454144]` |
| `base_model.model.model.language_model.layers.12.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[8454144, 8716288]` |
| `base_model.model.model.language_model.layers.12.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[8716288, 8978432]` |
| `base_model.model.model.language_model.layers.12.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[8978432, 9109504]` |
| `base_model.model.model.language_model.layers.12.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[9109504, 9142272]` |
| `base_model.model.model.language_model.layers.12.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[9142272, 9273344]` |
| `base_model.model.model.language_model.layers.12.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[9273344, 9404416]` |
| `base_model.model.model.language_model.layers.12.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[9404416, 9437184]` |
| `base_model.model.model.language_model.layers.12.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[9437184, 9568256]` |
| `base_model.model.model.language_model.layers.12.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[9568256, 9601024]` |
| `base_model.model.model.language_model.layers.13.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[9601024, 9732096]` |
| `base_model.model.model.language_model.layers.13.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[9732096, 10256384]` |
| `base_model.model.model.language_model.layers.13.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[10256384, 10387456]` |
| `base_model.model.model.language_model.layers.13.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[10387456, 10649600]` |
| `base_model.model.model.language_model.layers.13.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[10649600, 10911744]` |
| `base_model.model.model.language_model.layers.13.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[10911744, 11042816]` |
| `base_model.model.model.language_model.layers.13.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[11042816, 11075584]` |
| `base_model.model.model.language_model.layers.13.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[11075584, 11206656]` |
| `base_model.model.model.language_model.layers.13.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[11206656, 11337728]` |
| `base_model.model.model.language_model.layers.13.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[11337728, 11370496]` |
| `base_model.model.model.language_model.layers.13.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[11370496, 11501568]` |
| `base_model.model.model.language_model.layers.13.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[11501568, 11534336]` |
| `base_model.model.model.language_model.layers.14.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[11534336, 11665408]` |
| `base_model.model.model.language_model.layers.14.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[11665408, 12189696]` |
| `base_model.model.model.language_model.layers.14.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[12189696, 12320768]` |
| `base_model.model.model.language_model.layers.14.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[12320768, 12582912]` |
| `base_model.model.model.language_model.layers.14.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[12582912, 12845056]` |
| `base_model.model.model.language_model.layers.14.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[12845056, 12976128]` |
| `base_model.model.model.language_model.layers.14.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[12976128, 13008896]` |
| `base_model.model.model.language_model.layers.14.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[13008896, 13139968]` |
| `base_model.model.model.language_model.layers.14.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[13139968, 13271040]` |
| `base_model.model.model.language_model.layers.14.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[13271040, 13303808]` |
| `base_model.model.model.language_model.layers.14.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[13303808, 13434880]` |
| `base_model.model.model.language_model.layers.14.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[13434880, 13467648]` |
| `base_model.model.model.language_model.layers.15.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[13467648, 13500416]` |
| `base_model.model.model.language_model.layers.15.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[13500416, 13631488]` |
| `base_model.model.model.language_model.layers.15.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[13631488, 13762560]` |
| `base_model.model.model.language_model.layers.15.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[13762560, 13795328]` |
| `base_model.model.model.language_model.layers.15.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[13795328, 13926400]` |
| `base_model.model.model.language_model.layers.15.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[13926400, 13959168]` |
| `base_model.model.model.language_model.layers.15.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[13959168, 14090240]` |
| `base_model.model.model.language_model.layers.15.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[14090240, 14123008]` |
| `base_model.model.model.language_model.layers.15.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[14123008, 14385152]` |
| `base_model.model.model.language_model.layers.15.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[14385152, 14516224]` |
| `base_model.model.model.language_model.layers.15.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[14516224, 14647296]` |
| `base_model.model.model.language_model.layers.15.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[14647296, 15171584]` |
| `base_model.model.model.language_model.layers.15.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[15171584, 15302656]` |
| `base_model.model.model.language_model.layers.15.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[15302656, 15335424]` |
| `base_model.model.model.language_model.layers.16.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[15335424, 15466496]` |
| `base_model.model.model.language_model.layers.16.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[15466496, 15990784]` |
| `base_model.model.model.language_model.layers.16.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[15990784, 16121856]` |
| `base_model.model.model.language_model.layers.16.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[16121856, 16384000]` |
| `base_model.model.model.language_model.layers.16.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[16384000, 16646144]` |
| `base_model.model.model.language_model.layers.16.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[16646144, 16777216]` |
| `base_model.model.model.language_model.layers.16.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[16777216, 16809984]` |
| `base_model.model.model.language_model.layers.16.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[16809984, 16941056]` |
| `base_model.model.model.language_model.layers.16.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[16941056, 17072128]` |
| `base_model.model.model.language_model.layers.16.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[17072128, 17104896]` |
| `base_model.model.model.language_model.layers.16.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[17104896, 17235968]` |
| `base_model.model.model.language_model.layers.16.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[17235968, 17268736]` |
| `base_model.model.model.language_model.layers.17.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[17268736, 17399808]` |
| `base_model.model.model.language_model.layers.17.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[17399808, 17924096]` |
| `base_model.model.model.language_model.layers.17.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[17924096, 18055168]` |
| `base_model.model.model.language_model.layers.17.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[18055168, 18317312]` |
| `base_model.model.model.language_model.layers.17.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[18317312, 18579456]` |
| `base_model.model.model.language_model.layers.17.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[18579456, 18710528]` |
| `base_model.model.model.language_model.layers.17.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[18710528, 18743296]` |
| `base_model.model.model.language_model.layers.17.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[18743296, 18874368]` |
| `base_model.model.model.language_model.layers.17.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[18874368, 19005440]` |
| `base_model.model.model.language_model.layers.17.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[19005440, 19038208]` |
| `base_model.model.model.language_model.layers.17.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[19038208, 19169280]` |
| `base_model.model.model.language_model.layers.17.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[19169280, 19202048]` |
| `base_model.model.model.language_model.layers.18.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[19202048, 19333120]` |
| `base_model.model.model.language_model.layers.18.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[19333120, 19857408]` |
| `base_model.model.model.language_model.layers.18.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[19857408, 19988480]` |
| `base_model.model.model.language_model.layers.18.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[19988480, 20250624]` |
| `base_model.model.model.language_model.layers.18.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[20250624, 20512768]` |
| `base_model.model.model.language_model.layers.18.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[20512768, 20643840]` |
| `base_model.model.model.language_model.layers.18.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[20643840, 20676608]` |
| `base_model.model.model.language_model.layers.18.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[20676608, 20807680]` |
| `base_model.model.model.language_model.layers.18.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[20807680, 20938752]` |
| `base_model.model.model.language_model.layers.18.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[20938752, 20971520]` |
| `base_model.model.model.language_model.layers.18.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[20971520, 21102592]` |
| `base_model.model.model.language_model.layers.18.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[21102592, 21135360]` |
| `base_model.model.model.language_model.layers.19.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[21135360, 21168128]` |
| `base_model.model.model.language_model.layers.19.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[21168128, 21299200]` |
| `base_model.model.model.language_model.layers.19.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[21299200, 21430272]` |
| `base_model.model.model.language_model.layers.19.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[21430272, 21463040]` |
| `base_model.model.model.language_model.layers.19.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[21463040, 21594112]` |
| `base_model.model.model.language_model.layers.19.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[21594112, 21626880]` |
| `base_model.model.model.language_model.layers.19.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[21626880, 21757952]` |
| `base_model.model.model.language_model.layers.19.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[21757952, 21790720]` |
| `base_model.model.model.language_model.layers.19.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[21790720, 22052864]` |
| `base_model.model.model.language_model.layers.19.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[22052864, 22183936]` |
| `base_model.model.model.language_model.layers.19.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[22183936, 22315008]` |
| `base_model.model.model.language_model.layers.19.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[22315008, 22839296]` |
| `base_model.model.model.language_model.layers.19.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[22839296, 22970368]` |
| `base_model.model.model.language_model.layers.19.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[22970368, 23003136]` |
| `base_model.model.model.language_model.layers.2.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[23003136, 23134208]` |
| `base_model.model.model.language_model.layers.2.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[23134208, 23658496]` |
| `base_model.model.model.language_model.layers.2.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[23658496, 23789568]` |
| `base_model.model.model.language_model.layers.2.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[23789568, 24051712]` |
| `base_model.model.model.language_model.layers.2.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[24051712, 24313856]` |
| `base_model.model.model.language_model.layers.2.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[24313856, 24444928]` |
| `base_model.model.model.language_model.layers.2.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[24444928, 24477696]` |
| `base_model.model.model.language_model.layers.2.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[24477696, 24608768]` |
| `base_model.model.model.language_model.layers.2.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[24608768, 24739840]` |
| `base_model.model.model.language_model.layers.2.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[24739840, 24772608]` |
| `base_model.model.model.language_model.layers.2.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[24772608, 24903680]` |
| `base_model.model.model.language_model.layers.2.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[24903680, 24936448]` |
| `base_model.model.model.language_model.layers.20.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[24936448, 25067520]` |
| `base_model.model.model.language_model.layers.20.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[25067520, 25591808]` |
| `base_model.model.model.language_model.layers.20.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[25591808, 25722880]` |
| `base_model.model.model.language_model.layers.20.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[25722880, 25985024]` |
| `base_model.model.model.language_model.layers.20.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[25985024, 26247168]` |
| `base_model.model.model.language_model.layers.20.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[26247168, 26378240]` |
| `base_model.model.model.language_model.layers.20.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[26378240, 26411008]` |
| `base_model.model.model.language_model.layers.20.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[26411008, 26542080]` |
| `base_model.model.model.language_model.layers.20.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[26542080, 26673152]` |
| `base_model.model.model.language_model.layers.20.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[26673152, 26705920]` |
| `base_model.model.model.language_model.layers.20.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[26705920, 26836992]` |
| `base_model.model.model.language_model.layers.20.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[26836992, 26869760]` |
| `base_model.model.model.language_model.layers.21.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[26869760, 27000832]` |
| `base_model.model.model.language_model.layers.21.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[27000832, 27525120]` |
| `base_model.model.model.language_model.layers.21.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[27525120, 27656192]` |
| `base_model.model.model.language_model.layers.21.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[27656192, 27918336]` |
| `base_model.model.model.language_model.layers.21.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[27918336, 28180480]` |
| `base_model.model.model.language_model.layers.21.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[28180480, 28311552]` |
| `base_model.model.model.language_model.layers.21.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[28311552, 28344320]` |
| `base_model.model.model.language_model.layers.21.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[28344320, 28475392]` |
| `base_model.model.model.language_model.layers.21.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[28475392, 28606464]` |
| `base_model.model.model.language_model.layers.21.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[28606464, 28639232]` |
| `base_model.model.model.language_model.layers.21.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[28639232, 28770304]` |
| `base_model.model.model.language_model.layers.21.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[28770304, 28803072]` |
| `base_model.model.model.language_model.layers.22.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[28803072, 28934144]` |
| `base_model.model.model.language_model.layers.22.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[28934144, 29458432]` |
| `base_model.model.model.language_model.layers.22.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[29458432, 29589504]` |
| `base_model.model.model.language_model.layers.22.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[29589504, 29851648]` |
| `base_model.model.model.language_model.layers.22.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[29851648, 30113792]` |
| `base_model.model.model.language_model.layers.22.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[30113792, 30244864]` |
| `base_model.model.model.language_model.layers.22.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[30244864, 30277632]` |
| `base_model.model.model.language_model.layers.22.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[30277632, 30408704]` |
| `base_model.model.model.language_model.layers.22.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[30408704, 30539776]` |
| `base_model.model.model.language_model.layers.22.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[30539776, 30572544]` |
| `base_model.model.model.language_model.layers.22.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[30572544, 30703616]` |
| `base_model.model.model.language_model.layers.22.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[30703616, 30736384]` |
| `base_model.model.model.language_model.layers.23.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[30736384, 30769152]` |
| `base_model.model.model.language_model.layers.23.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[30769152, 30900224]` |
| `base_model.model.model.language_model.layers.23.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[30900224, 31031296]` |
| `base_model.model.model.language_model.layers.23.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[31031296, 31064064]` |
| `base_model.model.model.language_model.layers.23.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[31064064, 31195136]` |
| `base_model.model.model.language_model.layers.23.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[31195136, 31227904]` |
| `base_model.model.model.language_model.layers.23.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[31227904, 31358976]` |
| `base_model.model.model.language_model.layers.23.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[31358976, 31391744]` |
| `base_model.model.model.language_model.layers.23.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[31391744, 31653888]` |
| `base_model.model.model.language_model.layers.23.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[31653888, 31784960]` |
| `base_model.model.model.language_model.layers.23.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[31784960, 31916032]` |
| `base_model.model.model.language_model.layers.23.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[31916032, 32440320]` |
| `base_model.model.model.language_model.layers.23.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[32440320, 32571392]` |
| `base_model.model.model.language_model.layers.23.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[32571392, 32604160]` |
| `base_model.model.model.language_model.layers.24.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[32604160, 32735232]` |
| `base_model.model.model.language_model.layers.24.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[32735232, 33259520]` |
| `base_model.model.model.language_model.layers.24.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[33259520, 33390592]` |
| `base_model.model.model.language_model.layers.24.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[33390592, 33652736]` |
| `base_model.model.model.language_model.layers.24.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[33652736, 33914880]` |
| `base_model.model.model.language_model.layers.24.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[33914880, 34045952]` |
| `base_model.model.model.language_model.layers.24.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[34045952, 34078720]` |
| `base_model.model.model.language_model.layers.24.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[34078720, 34209792]` |
| `base_model.model.model.language_model.layers.24.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[34209792, 34340864]` |
| `base_model.model.model.language_model.layers.24.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[34340864, 34373632]` |
| `base_model.model.model.language_model.layers.24.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[34373632, 34504704]` |
| `base_model.model.model.language_model.layers.24.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[34504704, 34537472]` |
| `base_model.model.model.language_model.layers.25.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[34537472, 34668544]` |
| `base_model.model.model.language_model.layers.25.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[34668544, 35192832]` |
| `base_model.model.model.language_model.layers.25.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[35192832, 35323904]` |
| `base_model.model.model.language_model.layers.25.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[35323904, 35586048]` |
| `base_model.model.model.language_model.layers.25.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[35586048, 35848192]` |
| `base_model.model.model.language_model.layers.25.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[35848192, 35979264]` |
| `base_model.model.model.language_model.layers.25.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[35979264, 36012032]` |
| `base_model.model.model.language_model.layers.25.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[36012032, 36143104]` |
| `base_model.model.model.language_model.layers.25.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[36143104, 36274176]` |
| `base_model.model.model.language_model.layers.25.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[36274176, 36306944]` |
| `base_model.model.model.language_model.layers.25.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[36306944, 36438016]` |
| `base_model.model.model.language_model.layers.25.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[36438016, 36470784]` |
| `base_model.model.model.language_model.layers.26.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[36470784, 36601856]` |
| `base_model.model.model.language_model.layers.26.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[36601856, 37126144]` |
| `base_model.model.model.language_model.layers.26.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[37126144, 37257216]` |
| `base_model.model.model.language_model.layers.26.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[37257216, 37519360]` |
| `base_model.model.model.language_model.layers.26.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[37519360, 37781504]` |
| `base_model.model.model.language_model.layers.26.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[37781504, 37912576]` |
| `base_model.model.model.language_model.layers.26.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[37912576, 37945344]` |
| `base_model.model.model.language_model.layers.26.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[37945344, 38076416]` |
| `base_model.model.model.language_model.layers.26.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[38076416, 38207488]` |
| `base_model.model.model.language_model.layers.26.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[38207488, 38240256]` |
| `base_model.model.model.language_model.layers.26.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[38240256, 38371328]` |
| `base_model.model.model.language_model.layers.26.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[38371328, 38404096]` |
| `base_model.model.model.language_model.layers.27.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[38404096, 38436864]` |
| `base_model.model.model.language_model.layers.27.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[38436864, 38567936]` |
| `base_model.model.model.language_model.layers.27.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[38567936, 38699008]` |
| `base_model.model.model.language_model.layers.27.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[38699008, 38731776]` |
| `base_model.model.model.language_model.layers.27.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[38731776, 38862848]` |
| `base_model.model.model.language_model.layers.27.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[38862848, 38895616]` |
| `base_model.model.model.language_model.layers.27.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[38895616, 39026688]` |
| `base_model.model.model.language_model.layers.27.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[39026688, 39059456]` |
| `base_model.model.model.language_model.layers.27.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[39059456, 39321600]` |
| `base_model.model.model.language_model.layers.27.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[39321600, 39452672]` |
| `base_model.model.model.language_model.layers.27.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[39452672, 39583744]` |
| `base_model.model.model.language_model.layers.27.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[39583744, 40108032]` |
| `base_model.model.model.language_model.layers.27.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[40108032, 40239104]` |
| `base_model.model.model.language_model.layers.27.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[40239104, 40271872]` |
| `base_model.model.model.language_model.layers.28.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[40271872, 40402944]` |
| `base_model.model.model.language_model.layers.28.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[40402944, 40927232]` |
| `base_model.model.model.language_model.layers.28.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[40927232, 41058304]` |
| `base_model.model.model.language_model.layers.28.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[41058304, 41320448]` |
| `base_model.model.model.language_model.layers.28.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[41320448, 41582592]` |
| `base_model.model.model.language_model.layers.28.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[41582592, 41713664]` |
| `base_model.model.model.language_model.layers.28.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[41713664, 41746432]` |
| `base_model.model.model.language_model.layers.28.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[41746432, 41877504]` |
| `base_model.model.model.language_model.layers.28.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[41877504, 42008576]` |
| `base_model.model.model.language_model.layers.28.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[42008576, 42041344]` |
| `base_model.model.model.language_model.layers.28.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[42041344, 42172416]` |
| `base_model.model.model.language_model.layers.28.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[42172416, 42205184]` |
| `base_model.model.model.language_model.layers.29.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[42205184, 42336256]` |
| `base_model.model.model.language_model.layers.29.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[42336256, 42860544]` |
| `base_model.model.model.language_model.layers.29.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[42860544, 42991616]` |
| `base_model.model.model.language_model.layers.29.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[42991616, 43253760]` |
| `base_model.model.model.language_model.layers.29.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[43253760, 43515904]` |
| `base_model.model.model.language_model.layers.29.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[43515904, 43646976]` |
| `base_model.model.model.language_model.layers.29.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[43646976, 43679744]` |
| `base_model.model.model.language_model.layers.29.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[43679744, 43810816]` |
| `base_model.model.model.language_model.layers.29.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[43810816, 43941888]` |
| `base_model.model.model.language_model.layers.29.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[43941888, 43974656]` |
| `base_model.model.model.language_model.layers.29.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[43974656, 44105728]` |
| `base_model.model.model.language_model.layers.29.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[44105728, 44138496]` |
| `base_model.model.model.language_model.layers.3.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[44138496, 44171264]` |
| `base_model.model.model.language_model.layers.3.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[44171264, 44302336]` |
| `base_model.model.model.language_model.layers.3.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[44302336, 44433408]` |
| `base_model.model.model.language_model.layers.3.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[44433408, 44466176]` |
| `base_model.model.model.language_model.layers.3.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[44466176, 44597248]` |
| `base_model.model.model.language_model.layers.3.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[44597248, 44630016]` |
| `base_model.model.model.language_model.layers.3.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[44630016, 44761088]` |
| `base_model.model.model.language_model.layers.3.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[44761088, 44793856]` |
| `base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[44793856, 45056000]` |
| `base_model.model.model.language_model.layers.3.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[45056000, 45187072]` |
| `base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[45187072, 45318144]` |
| `base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[45318144, 45842432]` |
| `base_model.model.model.language_model.layers.3.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[45842432, 45973504]` |
| `base_model.model.model.language_model.layers.3.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[45973504, 46006272]` |
| `base_model.model.model.language_model.layers.30.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[46006272, 46137344]` |
| `base_model.model.model.language_model.layers.30.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[46137344, 46661632]` |
| `base_model.model.model.language_model.layers.30.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[46661632, 46792704]` |
| `base_model.model.model.language_model.layers.30.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[46792704, 47054848]` |
| `base_model.model.model.language_model.layers.30.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[47054848, 47316992]` |
| `base_model.model.model.language_model.layers.30.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[47316992, 47448064]` |
| `base_model.model.model.language_model.layers.30.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[47448064, 47480832]` |
| `base_model.model.model.language_model.layers.30.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[47480832, 47611904]` |
| `base_model.model.model.language_model.layers.30.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[47611904, 47742976]` |
| `base_model.model.model.language_model.layers.30.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[47742976, 47775744]` |
| `base_model.model.model.language_model.layers.30.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[47775744, 47906816]` |
| `base_model.model.model.language_model.layers.30.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[47906816, 47939584]` |
| `base_model.model.model.language_model.layers.31.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[47939584, 47972352]` |
| `base_model.model.model.language_model.layers.31.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[47972352, 48103424]` |
| `base_model.model.model.language_model.layers.31.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[48103424, 48234496]` |
| `base_model.model.model.language_model.layers.31.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[48234496, 48267264]` |
| `base_model.model.model.language_model.layers.31.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[48267264, 48398336]` |
| `base_model.model.model.language_model.layers.31.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[48398336, 48431104]` |
| `base_model.model.model.language_model.layers.31.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[48431104, 48562176]` |
| `base_model.model.model.language_model.layers.31.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[48562176, 48594944]` |
| `base_model.model.model.language_model.layers.31.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[48594944, 48857088]` |
| `base_model.model.model.language_model.layers.31.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[48857088, 48988160]` |
| `base_model.model.model.language_model.layers.31.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[48988160, 49119232]` |
| `base_model.model.model.language_model.layers.31.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[49119232, 49643520]` |
| `base_model.model.model.language_model.layers.31.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[49643520, 49774592]` |
| `base_model.model.model.language_model.layers.31.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[49774592, 49807360]` |
| `base_model.model.model.language_model.layers.32.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[49807360, 49938432]` |
| `base_model.model.model.language_model.layers.32.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[49938432, 50462720]` |
| `base_model.model.model.language_model.layers.32.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[50462720, 50593792]` |
| `base_model.model.model.language_model.layers.32.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[50593792, 50855936]` |
| `base_model.model.model.language_model.layers.32.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[50855936, 51118080]` |
| `base_model.model.model.language_model.layers.32.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[51118080, 51249152]` |
| `base_model.model.model.language_model.layers.32.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[51249152, 51281920]` |
| `base_model.model.model.language_model.layers.32.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[51281920, 51412992]` |
| `base_model.model.model.language_model.layers.32.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[51412992, 51544064]` |
| `base_model.model.model.language_model.layers.32.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[51544064, 51576832]` |
| `base_model.model.model.language_model.layers.32.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[51576832, 51707904]` |
| `base_model.model.model.language_model.layers.32.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[51707904, 51740672]` |
| `base_model.model.model.language_model.layers.33.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[51740672, 51871744]` |
| `base_model.model.model.language_model.layers.33.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[51871744, 52396032]` |
| `base_model.model.model.language_model.layers.33.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[52396032, 52527104]` |
| `base_model.model.model.language_model.layers.33.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[52527104, 52789248]` |
| `base_model.model.model.language_model.layers.33.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[52789248, 53051392]` |
| `base_model.model.model.language_model.layers.33.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[53051392, 53182464]` |
| `base_model.model.model.language_model.layers.33.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[53182464, 53215232]` |
| `base_model.model.model.language_model.layers.33.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[53215232, 53346304]` |
| `base_model.model.model.language_model.layers.33.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[53346304, 53477376]` |
| `base_model.model.model.language_model.layers.33.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[53477376, 53510144]` |
| `base_model.model.model.language_model.layers.33.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[53510144, 53641216]` |
| `base_model.model.model.language_model.layers.33.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[53641216, 53673984]` |
| `base_model.model.model.language_model.layers.34.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[53673984, 53805056]` |
| `base_model.model.model.language_model.layers.34.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[53805056, 54329344]` |
| `base_model.model.model.language_model.layers.34.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[54329344, 54460416]` |
| `base_model.model.model.language_model.layers.34.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[54460416, 54722560]` |
| `base_model.model.model.language_model.layers.34.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[54722560, 54984704]` |
| `base_model.model.model.language_model.layers.34.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[54984704, 55115776]` |
| `base_model.model.model.language_model.layers.34.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[55115776, 55148544]` |
| `base_model.model.model.language_model.layers.34.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[55148544, 55279616]` |
| `base_model.model.model.language_model.layers.34.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[55279616, 55410688]` |
| `base_model.model.model.language_model.layers.34.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[55410688, 55443456]` |
| `base_model.model.model.language_model.layers.34.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[55443456, 55574528]` |
| `base_model.model.model.language_model.layers.34.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[55574528, 55607296]` |
| `base_model.model.model.language_model.layers.35.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[55607296, 55640064]` |
| `base_model.model.model.language_model.layers.35.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[55640064, 55771136]` |
| `base_model.model.model.language_model.layers.35.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[55771136, 55902208]` |
| `base_model.model.model.language_model.layers.35.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[55902208, 55934976]` |
| `base_model.model.model.language_model.layers.35.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[55934976, 56066048]` |
| `base_model.model.model.language_model.layers.35.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[56066048, 56098816]` |
| `base_model.model.model.language_model.layers.35.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[56098816, 56229888]` |
| `base_model.model.model.language_model.layers.35.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[56229888, 56262656]` |
| `base_model.model.model.language_model.layers.35.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[56262656, 56524800]` |
| `base_model.model.model.language_model.layers.35.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[56524800, 56655872]` |
| `base_model.model.model.language_model.layers.35.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[56655872, 56786944]` |
| `base_model.model.model.language_model.layers.35.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[56786944, 57311232]` |
| `base_model.model.model.language_model.layers.35.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[57311232, 57442304]` |
| `base_model.model.model.language_model.layers.35.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[57442304, 57475072]` |
| `base_model.model.model.language_model.layers.36.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[57475072, 57606144]` |
| `base_model.model.model.language_model.layers.36.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[57606144, 58130432]` |
| `base_model.model.model.language_model.layers.36.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[58130432, 58261504]` |
| `base_model.model.model.language_model.layers.36.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[58261504, 58523648]` |
| `base_model.model.model.language_model.layers.36.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[58523648, 58785792]` |
| `base_model.model.model.language_model.layers.36.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[58785792, 58916864]` |
| `base_model.model.model.language_model.layers.36.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[58916864, 58949632]` |
| `base_model.model.model.language_model.layers.36.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[58949632, 59080704]` |
| `base_model.model.model.language_model.layers.36.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[59080704, 59211776]` |
| `base_model.model.model.language_model.layers.36.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[59211776, 59244544]` |
| `base_model.model.model.language_model.layers.36.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[59244544, 59375616]` |
| `base_model.model.model.language_model.layers.36.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[59375616, 59408384]` |
| `base_model.model.model.language_model.layers.37.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[59408384, 59539456]` |
| `base_model.model.model.language_model.layers.37.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[59539456, 60063744]` |
| `base_model.model.model.language_model.layers.37.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[60063744, 60194816]` |
| `base_model.model.model.language_model.layers.37.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[60194816, 60456960]` |
| `base_model.model.model.language_model.layers.37.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[60456960, 60719104]` |
| `base_model.model.model.language_model.layers.37.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[60719104, 60850176]` |
| `base_model.model.model.language_model.layers.37.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[60850176, 60882944]` |
| `base_model.model.model.language_model.layers.37.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[60882944, 61014016]` |
| `base_model.model.model.language_model.layers.37.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[61014016, 61145088]` |
| `base_model.model.model.language_model.layers.37.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[61145088, 61177856]` |
| `base_model.model.model.language_model.layers.37.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[61177856, 61308928]` |
| `base_model.model.model.language_model.layers.37.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[61308928, 61341696]` |
| `base_model.model.model.language_model.layers.38.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[61341696, 61472768]` |
| `base_model.model.model.language_model.layers.38.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[61472768, 61997056]` |
| `base_model.model.model.language_model.layers.38.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[61997056, 62128128]` |
| `base_model.model.model.language_model.layers.38.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[62128128, 62390272]` |
| `base_model.model.model.language_model.layers.38.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[62390272, 62652416]` |
| `base_model.model.model.language_model.layers.38.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[62652416, 62783488]` |
| `base_model.model.model.language_model.layers.38.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[62783488, 62816256]` |
| `base_model.model.model.language_model.layers.38.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[62816256, 62947328]` |
| `base_model.model.model.language_model.layers.38.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[62947328, 63078400]` |
| `base_model.model.model.language_model.layers.38.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[63078400, 63111168]` |
| `base_model.model.model.language_model.layers.38.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[63111168, 63242240]` |
| `base_model.model.model.language_model.layers.38.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[63242240, 63275008]` |
| `base_model.model.model.language_model.layers.39.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[63275008, 63307776]` |
| `base_model.model.model.language_model.layers.39.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[63307776, 63438848]` |
| `base_model.model.model.language_model.layers.39.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[63438848, 63569920]` |
| `base_model.model.model.language_model.layers.39.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[63569920, 63602688]` |
| `base_model.model.model.language_model.layers.39.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[63602688, 63733760]` |
| `base_model.model.model.language_model.layers.39.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[63733760, 63766528]` |
| `base_model.model.model.language_model.layers.39.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[63766528, 63897600]` |
| `base_model.model.model.language_model.layers.39.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[63897600, 63930368]` |
| `base_model.model.model.language_model.layers.39.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[63930368, 64192512]` |
| `base_model.model.model.language_model.layers.39.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[64192512, 64323584]` |
| `base_model.model.model.language_model.layers.39.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[64323584, 64454656]` |
| `base_model.model.model.language_model.layers.39.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[64454656, 64978944]` |
| `base_model.model.model.language_model.layers.39.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[64978944, 65110016]` |
| `base_model.model.model.language_model.layers.39.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[65110016, 65142784]` |
| `base_model.model.model.language_model.layers.4.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[65142784, 65273856]` |
| `base_model.model.model.language_model.layers.4.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[65273856, 65798144]` |
| `base_model.model.model.language_model.layers.4.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[65798144, 65929216]` |
| `base_model.model.model.language_model.layers.4.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[65929216, 66191360]` |
| `base_model.model.model.language_model.layers.4.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[66191360, 66453504]` |
| `base_model.model.model.language_model.layers.4.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[66453504, 66584576]` |
| `base_model.model.model.language_model.layers.4.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[66584576, 66617344]` |
| `base_model.model.model.language_model.layers.4.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[66617344, 66748416]` |
| `base_model.model.model.language_model.layers.4.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[66748416, 66879488]` |
| `base_model.model.model.language_model.layers.4.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[66879488, 66912256]` |
| `base_model.model.model.language_model.layers.4.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[66912256, 67043328]` |
| `base_model.model.model.language_model.layers.4.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[67043328, 67076096]` |
| `base_model.model.model.language_model.layers.5.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[67076096, 67207168]` |
| `base_model.model.model.language_model.layers.5.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[67207168, 67731456]` |
| `base_model.model.model.language_model.layers.5.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[67731456, 67862528]` |
| `base_model.model.model.language_model.layers.5.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[67862528, 68124672]` |
| `base_model.model.model.language_model.layers.5.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[68124672, 68386816]` |
| `base_model.model.model.language_model.layers.5.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[68386816, 68517888]` |
| `base_model.model.model.language_model.layers.5.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[68517888, 68550656]` |
| `base_model.model.model.language_model.layers.5.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[68550656, 68681728]` |
| `base_model.model.model.language_model.layers.5.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[68681728, 68812800]` |
| `base_model.model.model.language_model.layers.5.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[68812800, 68845568]` |
| `base_model.model.model.language_model.layers.5.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[68845568, 68976640]` |
| `base_model.model.model.language_model.layers.5.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[68976640, 69009408]` |
| `base_model.model.model.language_model.layers.6.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[69009408, 69140480]` |
| `base_model.model.model.language_model.layers.6.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[69140480, 69664768]` |
| `base_model.model.model.language_model.layers.6.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[69664768, 69795840]` |
| `base_model.model.model.language_model.layers.6.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[69795840, 70057984]` |
| `base_model.model.model.language_model.layers.6.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[70057984, 70320128]` |
| `base_model.model.model.language_model.layers.6.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[70320128, 70451200]` |
| `base_model.model.model.language_model.layers.6.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[70451200, 70483968]` |
| `base_model.model.model.language_model.layers.6.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[70483968, 70615040]` |
| `base_model.model.model.language_model.layers.6.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[70615040, 70746112]` |
| `base_model.model.model.language_model.layers.6.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[70746112, 70778880]` |
| `base_model.model.model.language_model.layers.6.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[70778880, 70909952]` |
| `base_model.model.model.language_model.layers.6.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[70909952, 70942720]` |
| `base_model.model.model.language_model.layers.7.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[70942720, 70975488]` |
| `base_model.model.model.language_model.layers.7.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[70975488, 71106560]` |
| `base_model.model.model.language_model.layers.7.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[71106560, 71237632]` |
| `base_model.model.model.language_model.layers.7.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[71237632, 71270400]` |
| `base_model.model.model.language_model.layers.7.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[71270400, 71401472]` |
| `base_model.model.model.language_model.layers.7.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[71401472, 71434240]` |
| `base_model.model.model.language_model.layers.7.self_attn.k_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[71434240, 71565312]` |
| `base_model.model.model.language_model.layers.7.self_attn.k_proj.lora_B.weight` | `[512, 16]` | `F32` | `[71565312, 71598080]` |
| `base_model.model.model.language_model.layers.7.self_attn.o_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[71598080, 71860224]` |
| `base_model.model.model.language_model.layers.7.self_attn.o_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[71860224, 71991296]` |
| `base_model.model.model.language_model.layers.7.self_attn.q_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[71991296, 72122368]` |
| `base_model.model.model.language_model.layers.7.self_attn.q_proj.lora_B.weight` | `[8192, 16]` | `F32` | `[72122368, 72646656]` |
| `base_model.model.model.language_model.layers.7.self_attn.v_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[72646656, 72777728]` |
| `base_model.model.model.language_model.layers.7.self_attn.v_proj.lora_B.weight` | `[512, 16]` | `F32` | `[72777728, 72810496]` |
| `base_model.model.model.language_model.layers.8.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[72810496, 72941568]` |
| `base_model.model.model.language_model.layers.8.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[72941568, 73465856]` |
| `base_model.model.model.language_model.layers.8.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[73465856, 73596928]` |
| `base_model.model.model.language_model.layers.8.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[73596928, 73859072]` |
| `base_model.model.model.language_model.layers.8.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[73859072, 74121216]` |
| `base_model.model.model.language_model.layers.8.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[74121216, 74252288]` |
| `base_model.model.model.language_model.layers.8.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[74252288, 74285056]` |
| `base_model.model.model.language_model.layers.8.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[74285056, 74416128]` |
| `base_model.model.model.language_model.layers.8.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[74416128, 74547200]` |
| `base_model.model.model.language_model.layers.8.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[74547200, 74579968]` |
| `base_model.model.model.language_model.layers.8.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[74579968, 74711040]` |
| `base_model.model.model.language_model.layers.8.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[74711040, 74743808]` |
| `base_model.model.model.language_model.layers.9.linear_attn.in_proj_qkv.lora_A.weight` | `[16, 2048]` | `F32` | `[74743808, 74874880]` |
| `base_model.model.model.language_model.layers.9.linear_attn.in_proj_qkv.lora_B.weight` | `[8192, 16]` | `F32` | `[74874880, 75399168]` |
| `base_model.model.model.language_model.layers.9.linear_attn.in_proj_z.lora_A.weight` | `[16, 2048]` | `F32` | `[75399168, 75530240]` |
| `base_model.model.model.language_model.layers.9.linear_attn.in_proj_z.lora_B.weight` | `[4096, 16]` | `F32` | `[75530240, 75792384]` |
| `base_model.model.model.language_model.layers.9.linear_attn.out_proj.lora_A.weight` | `[16, 4096]` | `F32` | `[75792384, 76054528]` |
| `base_model.model.model.language_model.layers.9.linear_attn.out_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[76054528, 76185600]` |
| `base_model.model.model.language_model.layers.9.mlp.shared_expert.down_proj.lora_A.weight` | `[16, 512]` | `F32` | `[76185600, 76218368]` |
| `base_model.model.model.language_model.layers.9.mlp.shared_expert.down_proj.lora_B.weight` | `[2048, 16]` | `F32` | `[76218368, 76349440]` |
| `base_model.model.model.language_model.layers.9.mlp.shared_expert.gate_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[76349440, 76480512]` |
| `base_model.model.model.language_model.layers.9.mlp.shared_expert.gate_proj.lora_B.weight` | `[512, 16]` | `F32` | `[76480512, 76513280]` |
| `base_model.model.model.language_model.layers.9.mlp.shared_expert.up_proj.lora_A.weight` | `[16, 2048]` | `F32` | `[76513280, 76644352]` |
| `base_model.model.model.language_model.layers.9.mlp.shared_expert.up_proj.lora_B.weight` | `[512, 16]` | `F32` | `[76644352, 76677120]` |

## Adapter configuration

```json
{
  "alora_invocation_tokens": null,
  "alpha_pattern": {},
  "arrow_config": null,
  "astra_config": null,
  "auto_mapping": {
    "base_model_class": "Qwen4MoeForConditionalGeneration",
    "parent_library": "transformers.models.qwen4_moe.modeling_qwen4_moe"
  },
  "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
  "bias": "none",
  "corda_config": null,
  "ensure_weight_tying": false,
  "eva_config": null,
  "exclude_modules": null,
  "fan_in_fan_out": false,
  "inference_mode": true,
  "init_lora_weights": true,
  "kasa_config": null,
  "layer_replication": null,
  "layers_pattern": null,
  "layers_to_transform": null,
  "loftq_config": {},
  "lora_alpha": 32,
  "lora_bias": false,
  "lora_dropout": 0.0,
  "lora_ga_config": null,
  "megatron_config": null,
  "megatron_core": "megatron.core",
  "modules_to_save": null,
  "monteclora_config": null,
  "peft_type": "LORA",
  "peft_version": "0.22.0",
  "qalora_group_size": 16,
  "r": 16,
  "rank_pattern": {},
  "revision": null,
  "target_modules": "model\\.language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\\.(in_proj_qkv|in_proj_z|out_proj)|mlp\\.shared_expert\\.(gate_proj|up_proj|down_proj))",
  "target_parameters": null,
  "task_type": null,
  "trainable_token_indices": null,
  "use_bdlora": null,
  "use_dora": false,
  "use_qalora": false,
  "use_rslora": false,
  "velora_config": null
}
```
