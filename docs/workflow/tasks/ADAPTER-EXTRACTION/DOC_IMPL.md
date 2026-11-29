# DOC_IMPL ADAPTER-EXTRACTION — Stage A

- math: арифметика parity helpers не изменена; перенесены только определения `g_i8_parity`, `g_i8_dp4a`, `i8_parity_div`, `i8_parity_d_inv`, `i8_parity_code`, `i8_parity_scale`, `i8_parity_dot32`.
- code_map: новый `engine/src/prefill/moe_fused_iq_parity.cuh`; `moe_fused_iq.cu` подключает его внутри прежнего anonymous namespace и сохраняет `i8_parity_init()` с двумя вызовами.
- algorithm_argumentation: текстовый перенос 33 исходных строк (22 + 11, включая closing brace `i8_parity_dot32`) уменьшает конфликтную поверхность production `.cu`; порядок восьми `STRATA_DP4A`, HIP/CUDA ветки, env/defaults, launch geometry и ownership/dispatch сохранены.
- algorithm_diagram: algorithm-flow.mmd
- verification: N `CODE_APPROVED_STAGE_A`; text-only transform и header payload PASS; CUDA build rc=0; CTest 5/5 PASS; 200k exact parity PASS; fast 32k 3/3 пары exact parity.
