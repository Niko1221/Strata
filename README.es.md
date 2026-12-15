# Hakua / Strata 0.12.5

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Esta traducción es un resumen. Consulta el [README en inglés](README.md) para ver todos los detalles.

El fork de Strata para Windows enfocado en chat local, análisis de archivos y tareas de agente.

## Novedades en 0.12.5

- **Paquete Todos los Motores (`Strata-All-Engines-v0.12.5-windows-x64-cuda135.zip`)**: incluye todos los motores Strata — `strata-dsv41.exe` (sin ggml CUDA 13.5), `strata.exe` (Qwen4 / Q4-Lite), Dense (`strata_dense` / `strata-q38.exe`), `strata-hy4.exe`, `strata-inkling.exe`, `strata-inkling2.exe`, `strata-q36.exe`, junto con Host/UI y SafeConstellations.
- **Optimizaciones físicas en `strata-dsv41.exe` (`27bdea234`)**: caché L2 persistente (hasta 16 MiB en RTX 5060 Ti 32 MiB L2) + streams CUDA de alta prioridad, reparto Roofline ponderado por ancho de banda (RTX 5060 Ti 448 GB/s 19 capas + RTX 3080 760 GB/s 21 capas), Engram Direct I/O (`DS4_EG_DIRECT=1` + caché 1 GiB) y **caché Knapsack solo en la primera carga (`hakua_knapsack_profile.bin`)**.
- **Panel local oculto de Cámara y Micrófono (`Ctrl+Shift+M`)**: oculto por defecto, Start/Stop explícito con permiso del SO, `Capture -> Chat` (Vision `mmproj`), medidor de nivel en vivo, `Voice -> Draft` y grabación local.
- **Zero-ggml + Pseudo-P2P/SI (SLI) + Guardias Hakua**: conserva mHC 4-stream, Light-Cone v2.3 y Qwen4 2-GPU 131K (~3,200 tok/s Prefill / ~150 tok/s Decode).

## Instalación y actualización

Finaliza las solicitudes en curso, cierra Strata desde la bandeja del sistema y verifica la suma SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.5) - [English](README.md) - [日本語](README.ja.md) - [Guía de instalación](docs/HAKUA_INSTALL.md)
