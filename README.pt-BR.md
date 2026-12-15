# Hakua / Strata 0.12.6

![Hakua / Strata v0.12.6 Showcase — Cat-Eared Hakua (はくあ)](docs/assets/strata_hakua_v0_12_6_banner.jpg)

> Esta tradução é um resumo. Consulte o [README em inglês](README.md) para detalhes completos.

Fork do Strata para Windows voltado para chat local, análise de arquivos e tarefas com agentes.

## Novidades da versão 0.12.6

- **Recompilação portátil de todos os motores com CUDA 13.5.37 + C++20 + AVX-512 + hardening de memória**: 8 arquiteturas GPU (`sm_75..sm_120` + PTX `compute_120`), `/GS /guard:cf /CETCOMPAT` e despacho em tempo de execução `AVX-512 ⇔ AVX2 ⇔ Scalar`.
- **Engram `Q8_0` nativo (`fmt=4`) e verificação real em 2 GPUs de `DeepSeek-V4.1-Flash-1214` (332,28 GiB)**: zero NaN, zero OOM e apenas `20,38 ms/tok` de espera Engram via SATA (RTX 5060 Ti 16GB + RTX 3080 10GB).
- **SDK independente de ponte de hardware ([`zapabob/hakua-hw-bridge`](https://github.com/zapabob/hakua-hw-bridge))**: `AVX-512 ⇔ AVX2` + `PCIe 3.0 ⇔ Pseudo-PCIe 4.0` (até `3,34×`) e anel N-GPU.
- **Implementações de papers Qwen4, Lean 4.37.0 (15/15 teoremas), suíte 1M NIAH / Pagoda / Pelican e pacote oficial All-in-One (`SHA256SUMS`)**.

## Instalação e atualização

Conclua as solicitações em andamento, feche o Strata pela bandeja do sistema e valide `SHA256SUMS`.

[Release files](https://github.com/zapabob/Strata/releases/tag/v0.12.6) - [English](README.md) - [日本語](README.ja.md) - [Guia de instalação](docs/HAKUA_INSTALL.md)
