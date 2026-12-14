# DOC_IMPL UPSTREAM-7F7DDA380

Мерж исполнен по матрице `merge-plan.json` (6 строк). Код кандидата `50ef0ecca`:
- `cmake/strata_gpu_engine.cmake`: сохранены оба теста (upstream `native_grouped_parity_down_sub8_off` и наш
  `native_expert_down_ref_test`); конфликт был в списке целей, объединён.
- `iq_multi_parity.cpp`: union наборов типов — IQ1 {10,11} от upstream, наши {16..23,29,42,12,13,7,8}.
- `native_grouped_parity.cpp`: union пары IQ1 {10,11,18,21} + наши IQ2/IQ3/GSQ {19,29}/moe_sh9.
- `gemm_w16_parity.cu`: условие upstream `_MSC_VER` (w16 требует MSVC).
- `moe_fused_iq.cu`: сторона upstream — `iq_down_format(WT)` в GU256 (наш main был старее; IQ4_XS-условие есть в обоих).
- `terminal/data/settings-register.json`: upstream; пересборка `tools/settings_register.py --check` — после сборки.

Функциональных изменений нашего поведения не вносилось: все наши якоря либо уже есть в upstream, либо взяты union.
Проверка: сборка q4lite+q36, parity-тесты, smoke ответов, speed-контроль (baseline `8dd9e4f1f`).
