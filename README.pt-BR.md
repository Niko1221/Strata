# Hakua / Strata 0.11.23

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Esta tradução é um resumo. Consulte o [README em inglês](README.md) para ver todas as alterações.

Fork do Strata voltado para Windows para chat local, análise de arquivos e tarefas com agentes.

## Novidades na 0.11.22

- **1. Soft-clamp e guarda contra não-finitos para residuais HC de 4 trilhas (`hp_control.hpp`, `kv_stream.cu`, `q4_engine.cu`)**: Mantém paridade bit a bit na faixa normal (`|x| <= 32768`), aplica corte suave C¹ (`< 60000`, abaixo do máximo FP16 `65504`), teto L2 e sanitização imediata de `NaN/±Inf`. `STRATA_HP_RESIDUAL_MIX_NUM` permite ajustar a sincronização entre trilhas contra deriva.
- **2. Detecção de fail-open consecutivo e auto-reset no Light-Cone v2.3 (`hp_lightcone_qsa_decode_v23.hpp`, `hp_lightcone_bridge.cu`)**: Monitoramento 100% na GPU (sem sincronização D2H, compatível com CUDA Graph) que reinicia `d_has_prev_q` imediatamente em consultas não-finitas ou após 2 passos consecutivos em fail-open total.
- **3. Estado recorrente GDN estritamente em FP32 (`fused_gdn.cu`, `q4_gdn.cu`, `q4_batch_bw.cu`)**: Substitui `__expf` aproximado por `expf(min(gate, 0))` IEEE 754 estrito com proteção contra não-finitos no motor principal e no Q4 Lite (`STRATA_GDN_STRICT_FP32=1` ativo por padrão).
- **Pseudo-P2P/SI nativo do Windows em 2 GPUs e camada Blackwell para sm_86**: **267,45 tok/s** medidos (`dual_layer_suffix`, 64/64 exact IDs) em RTX 5060 Ti 16GB + RTX 3080 10GB com PLE em SSD (`--ple-io direct`, suporte a n-gram BF16 e mmproj BF16).

## Instalação e atualização

Conclua as solicitações em andamento, feche o Strata pela bandeja do sistema e verifique os hashes SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.23) - [English](README.md) - [日本語](README.ja.md) - [Guia de instalação](docs/HAKUA_INSTALL.md)
