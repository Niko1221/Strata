# TASK_IDEA DIT-DEQ1

- goal: убрать деквант из каждого GEMM в streamed-режиме DiT: блок деквантуется в f16 **один раз** при
  загрузке в слот (GPU-ядром `te_dequant_f16` на copy-stream), compute читает f16 напрямую. Сейчас streamed
  Q5 1036 мс/шаг против 192 resident (5×) — почти всё это деквант Q5→f16 на каждом GEMM каждого шага.
- idea_algorithm: raw-блок копируется в staging (одна на streamer), декант в f16-слот; GEMM получает
  `TE_F16` и указатель слота (f16-лейаут, выравнивание 256). Resident/f16-resident не меняются.
- idea_diagram: idea-flow.mmd
- constraints: результат streamed == resident бит-в-бит; слоты 2× (raw staging + N×f16), бюджет VRAM
  прежний (6 ГиБ); LLM-ядро не трогать.
- expected_effect: шаг streamed приближается к resident (цель ≤1.5×); память Q8 streamed ~1.6 ГБ вместо 0.93.
- base_sha: `08c5cf4ad`
- branch: `task/DIT-DEQ1`
