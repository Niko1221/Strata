# IMPL_PLAN ADAPTER-EXTRACTION — Stage A

- implementation_algorithm: на pinned base `2b74ad1c7cfc31deecd4121f101753d3facd959b` создать `engine/src/prefill/moe_fused_iq_parity.cuh` с `#pragma once`; перенести туда дословные определения `g_i8_parity`, `g_i8_dp4a`, `i8_parity_div`, `i8_parity_d_inv`, `i8_parity_code`, `i8_parity_scale` и `i8_parity_dot32`, сохранив порядок восьми `STRATA_DP4A`. В `moe_fused_iq.cu` подключить header один раз внутри существующего `namespace strata::prefill::fused { namespace { ... } }` после `strata/kernels/dp4a.hpp` и CUDA type/runtime includes. `i8_parity_init()` и вызовы оставить в `.cu` без изменений.
- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts: только `engine/src/prefill/moe_fused_iq.cu` и новый `engine/src/prefill/moe_fused_iq_parity.cuh`; другие production-файлы не трогать.
- source_range_note: бриф указывает `moe_fused_iq.cu:77-98` и `:149-158`, но в pinned HEAD closing brace `i8_parity_dot32` находится на строке 159. Поэтому полный текстовый перенос составляет 33 исходные строки: 22 + 11. Пропуск closing brace сделал бы header некомпилируемым.
- invariants: арифметика, `__HIPCC__`/CUDA ветки, `roundf`/`__fdiv_rn`, env/defaults, launch geometry, ветвления, ownership/dispatch, layout, init/placement/KV/graph и route/trace не меняются.
- delegation: H выполняет только Stage A и workflow artifacts; A проверяет package и решает дальнейшие steps; N выполняет независимый read-only review. Commits/tests/build/GPU/push H не выполняет.
- risks: неверный диапазон строк может оставить orphan closing brace; повторное или внешнее включение header может изменить linkage/Odr; text-only move не доказывает runtime parity без последующей сборки/приёмки A.
- verification: сравнить header после `#pragma once` с `git show HEAD` slices `77-98` и `149-159`; убедиться, что include встречается один раз, `i8_parity_init()` остаётся в `.cu`, определения отсутствуют в `.cu`, а порядок восьми `STRATA_DP4A` сохранён; проверить состав diff и `git diff --check`.
- acceptance: Stage A принимается только после статической проверки текстового переноса и N review; runtime tests/build/GPU выполняются отдельно по разрешению A после текущих speed acceptance.
