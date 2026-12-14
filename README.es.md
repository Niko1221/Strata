# Hakua / Strata 0.11.22

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Esta traducción es un resumen. Consulta el [README en inglés](README.md) para ver todos los detalles.

Fork de Strata orientado a Windows para chat local, análisis de archivos y tareas con agentes.

## Novedades en 0.11.22

- **1. Soft-clamp y guardia anti-no-finitos para residuales HC de 4 carriles (`hp_control.hpp`, `kv_stream.cu`, `q4_engine.cu`)**: Mantiene identidad bit a bit en el rango normal (`|x| <= 32768`), aplica recorte suave C¹ (`< 60000`, por debajo del máximo FP16 `65504`), tope L2 y saneamiento inmediato de `NaN/±Inf`. `STRATA_HP_RESIDUAL_MIX_NUM` permite ajustar la sincronización entre carriles para mitigar la deriva.
- **2. Detección consecutiva de fail-open y auto-reinicio en Light-Cone v2.3 (`hp_lightcone_qsa_decode_v23.hpp`, `hp_lightcone_bridge.cu`)**: Monitorización 100 % en GPU (sin sincronización D2H, compatible con CUDA Graph) que reinicia `d_has_prev_q` de inmediato ante consultas no finitas o tras 2 pasos consecutivos en fail-open completo.
- **3. Estado recurrente GDN estrictamente en FP32 (`fused_gdn.cu`, `q4_gdn.cu`, `q4_batch_bw.cu`)**: Sustituye `__expf` aproximado por `expf(min(gate, 0))` IEEE 754 estricto con protección ante valores no finitos tanto en el motor principal como en Q4 Lite (`STRATA_GDN_STRICT_FP32=1` activo por defecto).
- **Pseudo-P2P/SI nativo de Windows en 2 GPU y capa Blackwell para sm_86**: **267.45 tok/s** verificados (`dual_layer_suffix`, 64/64 exact IDs) en RTX 5060 Ti 16GB + RTX 3080 10GB con PLE en SSD (`--ple-io direct`, compatible con n-gram BF16 y mmproj BF16).

## Instalación y actualización

Finaliza las solicitudes en curso, cierra Strata desde la bandeja del sistema y verifica las sumas SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.11.22) - [English](README.md) - [日本語](README.ja.md) - [Guía de instalación](docs/HAKUA_INSTALL.md)
