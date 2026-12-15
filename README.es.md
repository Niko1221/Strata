# Hakua / Strata 0.12.6

![Hakua / Strata v0.12.6 Showcase — Cat-Eared Hakua (はくあ)](docs/assets/strata_hakua_v0_12_6_banner.jpg)

> Esta traducción es un resumen. Consulta el [README en inglés](README.md) para ver todos los detalles y resultados.

Fork de Strata para Windows orientado a chat local, análisis de archivos y tareas con agentes.

## Novedades de 0.12.6

- **Recompilación portátil de todos los motores con CUDA 13.5.37 + C++20 + AVX-512 + endurecimiento de memoria**: 8 arquitecturas GPU (`sm_75..sm_120` + PTX `compute_120`), `/GS /guard:cf /CETCOMPAT` y despacho en tiempo de ejecución `AVX-512 ⇔ AVX2 ⇔ Scalar`.
- **Engram `Q8_0` nativo (`fmt=4`) y verificación real en 2 GPUs de `DeepSeek-V4.1-Flash-1214` (332.28 GiB)**: 0 NaN, 0 OOM y solo `20.38 ms/tok` de espera Engram desde SATA en RTX 5060 Ti 16GB + RTX 3080 10GB.
- **SDK independiente de puente hardware ([`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge))**: `AVX-512 ⇔ AVX2` + `PCIe 3.0 ⇔ Pseudo-PCIe 4.0` (hasta `3.34×`) y anillo N-GPU.
- **Implementaciones de papers Qwen4, Lean 4.37.0 (15/15 teoremas), suite 1M NIAH / Pagoda / Pelican y paquete oficial All-in-One (`SHA256SUMS`)**.

## Instalación y actualización

Finaliza las solicitudes activas, cierra Strata desde la bandeja del sistema y verifica `SHA256SUMS`.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.6) - [English](README.md) - [日本語](README.ja.md) - [Guía de instalación](docs/HAKUA_INSTALL.md)
