# TASK_IDEA ADAPTER-EXTRACTION

- goal: вынести наши parity helpers из production `moe_fused_iq.cu` в отдельный header, сохранив поведение #63 и уменьшив конфликтную поверхность upstream-файла.
- idea_algorithm: перенести ровно 32 исходные строки (`g_i8_parity`, `g_i8_dp4a`, `i8_parity_div`, `i8_parity_d_inv`, `i8_parity_code`, `i8_parity_scale`, `i8_parity_dot32`) в `moe_fused_iq_parity.cuh`; header включить один раз внутри существующего anonymous namespace после `dp4a.hpp` и CUDA includes; `i8_parity_init()` и её вызовы оставить в `.cu`.
- idea_diagram: idea-flow.mmd
- constraints: не менять арифметику, порядок `STRATA_DP4A`, `__HIPCC__`/CUDA ветки, env/defaults, launch geometry, ownership, dispatch, KV/layout/graph lifecycle; не переносить `iq_kernels.cu`; divergence trace оставить #68; main/push запрещены без отдельного разрешения.
- expected_effect: production `.cu` теряет 32 строки конфликтной поверхности, общий fork diff не уменьшается; поведение env-off/env-on остаётся побитовым при текстовом переносе.
- evidence: `glm/2026-11-29_session/adapter-extraction/inventory-2026-11-29.md`, SHA `3c00d66f14a8415b611faf11a1d3833f4627196df228e65b27444809c31d9a6b`; N `INVENTORY_APPROVED`.
- base_sha: `2b74ad1c7cfc31deecd4121f101753d3facd959b`
- branch: `task/ADAPTER-EXTRACTION`
