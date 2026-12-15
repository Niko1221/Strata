# Hakua / Strata 0.12.5

![Hakua / Strata v0.11.21 Qwen4-35B-A3B 2-GPU Pseudo-P2P/SI Benchmark](docs/images/qwen4-v01121-2gpu-benchmark.jpg)

![Hakua / Strata v0.11.22 HC 4-Stream Residual & Light-Cone Guard](docs/images/qwen4-hc-pidgin-guard.jpg)

> Esta tradução é um resumo. Veja o [README em inglês](README.md) para todos os detalhes.

O fork do Strata para Windows focado em chat local, análise de arquivos e tarefas de agente.

## Novidades em 0.12.5

- **Pacote Todos os Motores (`Strata-All-Engines-v0.12.5-windows-x64-cuda135.zip`)**: inclui todos os motores Strata — `strata-dsv41.exe` (sem ggml CUDA 13.5), `strata.exe` (Qwen4 / Q4-Lite), Dense (`strata_dense` / `strata-q38.exe`), `strata-hy4.exe`, `strata-inkling.exe`, `strata-inkling2.exe`, `strata-q36.exe`, além de Host/UI e SafeConstellations.
- **Otimizações físicas em `strata-dsv41.exe` (`27bdea234`)**: cache L2 persistente (até 16 MiB na RTX 5060 Ti 32 MiB L2) + streams CUDA de alta prioridade, divisão Roofline ponderada por largura de banda (RTX 5060 Ti 448 GB/s 19 camadas + RTX 3080 760 GB/s 21 camadas), Engram Direct I/O (`DS4_EG_DIRECT=1` + cache 1 GiB) e **cache Knapsack apenas no primeiro carregamento (`hakua_knapsack_profile.bin`)**.
- **Painel local oculto de Câmera e Microfone (`Ctrl+Shift+M`)**: oculto na UI padrão, Start/Stop explícito com permissão do SO, `Capture -> Chat` (Vision `mmproj`), medidor RMS em tempo real, `Voice -> Draft` e gravação local.
- **Zero-ggml + Pseudo-P2P/SI (SLI) + Guardas Hakua**: mantém mHC 4-stream, Light-Cone v2.3 e Qwen4 2-GPU 131K (~3.200 tok/s Prefill / ~150 tok/s Decode).

## Instalação e atualização

Conclua as solicitações em andamento, feche o Strata na bandeja do sistema e verifique a soma SHA-256.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.5) - [English](README.md) - [日本語](README.ja.md) - [Guia de instalação](docs/HAKUA_INSTALL.md)
