# Bring-up MI50 / Radeon Pro VII (gfx906) — foco: funcionar

Este fork (`wesiofilhoIF/Strata-mi50_amd-pro-VII`) é para fazer **MI50 / Radeon Pro VII 16 GB (Vega20, gfx906)** funcionar no Strata sobre ROCm atual. O foco é bring-up e correção (não tamanho de contexto/modelo).

## Estado verificado (host local, 2026-12-09)

- Host: CachyOS, kernel 7.3.8-1-cachyos, Xeon E5-1650 v3, 15 GiB RAM, swap 31 GiB (5,3 GiB em uso no momento da leitura).
- GPUs PCI visíveis: **GT 520** (`10de:1040`) + **FirePro W5100** (`1002:6649`, Bonaire). **Nenhuma MI50/gfx906 visível**.
- ROCm: 10.2.0 (`/opt/rocm`), hipcc/clang 24.0.0git (ROCm LLVM), cmake 4.5.1, ninja presente. `rocminfo`/`rocm-smi` não listam GPU AMD utilizável agora (sem `/dev/kfd` utilizável / sem agente gfx906).
- Fork local: `/home/wesio/src/Strata-mi50_amd-pro-VII` (branch `gfx906/mi50-bringup`, base `v0.2.29` = `3f72fa282`).

## O que este branch já carrega (mods de bring-up, pequenos e rastreáveis)

Base: upstream `Niko1221/Strata` `v0.2.29` (`3f72fa282`).

1. `d0a0fb14b` — cherry-pick do PR upstream #7272 (`ebb011dff`): mapeia macros P2P CUDA->HIP faltantes no compat gfx906 + fallback rocBLAS FP16 para gfx906 no caminho Inkling2. **Motivo:** erro real de build gfx906 reportado no PR. Escopo pequeno (3 arquivos).
2. `15524a3df` — cherry-pick do PR upstream #7274 (`bbd2e58c2`): `STRATA_MMVQ_WAVE_R` opt-in (default 1) para MMVQ Wave64 multi-row no gfx906. **Motivo:** ganho medido em MI50 no PR e baixo risco (default preserva comportamento).

**Não aplicados ainda (grandes / conflitam / precisam validação em hardware):**
- PR #7273 (Q5_0/IQ4_NL/i-quant gfx906) — toca `iq_kernels.cu` e conflita com #8897; aplicar só se o quant/path falhar.
- PR #8897 (14 flags Wave64/gfx906, draft) — grande, mistura muitas áreas e tem relato de `DIFF@100` em cenário híbrido; portar por família/flag só depois do bring-up básico correto.

## Regra de ouro

**Nenhuma "otimização" conta sem prova no engine real.** Toda flag/patch fica default-off até validar:
- build limpo gfx906;
- `rocminfo` mostra a MI50 como `gfx906`;
- engine direto (não launcher) roda prompt curto;
- saída correta (sem NaN/Inf/corrupção óbvia);
- log mostra as opções efetivamente aplicadas (`argv`/env capturados).

## Quando a MI50 chegar (checklist read-only primeiro)

```bash
# inventário (não altera sistema)
./tools/gfx906/inventory.sh

# confirmação manual rápida
lspci -nn | grep -Ei '1002:66a1|1002:66af|vega|instinct|mi50|radeon vii'
ls -l /dev/kfd /dev/dri/renderD* 2>/dev/null
/opt/rocm/bin/rocminfo | grep -E 'Marketing Name|Name:\s+gfx|Uuid|Device Type' | head -60
```

Critério de "GPU pronta para teste": `rocminfo` lista agente GPU `gfx906` (MI50/Radeon VII/Pro VII) com UUID.

## Build (gfx906)

```bash
cmake -S engine -B build/gfx906 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_GEOMETRY=q4_lite

cmake --build build/gfx906 -j "$(nproc)"
```

Notas:
- Isso compila os kernels CUDA como HIP via camada de compat gfx906 do Strata (`engine/cmake/backends/hip.cmake`).
- Não assume `-march=native` para artefato reproduzível; ajustar CPU flags depois, com evidência.

## Smoke test (engine direto, prompt curto)

1. Isolar a MI50 (substituir pelo UUID real do `rocminfo`):
```bash
export ROCR_VISIBLE_DEVICES='<UUID_DA_MI50>'
export HIP_VISIBLE_DEVICES=0
```

2. Rodar o binário/engine direto com prompt curto e capturar log:
```bash
mkdir -p bench/gfx906/manifests/manual
# O build documentado acima produz build/gfx906/strata (engine GGUF).
# Ajuste o modelo e o prompt reais no dia da execução:
# ./build/gfx906/strata --model <CAMINHO_DO_MODELO> --prompt <PROMPT_CURTO> \
#   2>&1 | tee bench/gfx906/manifests/manual/run.log
```

3. Confirmar no log: device gfx906 selecionado, sem fallback inesperado, sem HSA/hip error, sem OOM.

## Se falhar, aplicar mod mínimo (um por vez)

- **Erro de build P2P/HIP symbol**: já coberto por #7272 (neste branch).
- **MMVQ lento mas correto**: testar `STRATA_MMVQ_WAVE_R=2` (já no branch, opt-in).
- **Fault/OOM estranho em host pageable / XNACK**: investigar staging/bounce buffer pequeno (referência: patch omgraae) — só após reproduzir.
- **Erro/corrupção em quant i-quant/Q5_0/IQ4_NL**: avaliar #7273 isolado.
- **Depois de correto**: portar #8897 por família de flag (repack/MMVQ/GDN/attn/router), uma de cada vez, com A/B e golden.

## O que NÃO fazer no bring-up

- Não mexer em BIOS/power cap/voltagem.
- Não instalar pacotes sem pedir.
- Não pinnear PLE em RAM (host tem 16 GB).
- Não declarar "funciona" sem log do engine + saída observada.
- Não somar ganhos de PRs diferentes.
