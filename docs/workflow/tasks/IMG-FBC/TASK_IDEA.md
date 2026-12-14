# TASK_IDEA IMG-FBC

- goal: ускорить 8-шаговый DiT Sakura, пропуская шаг, когда латент между шагами меняется слабо
  (TeaCache-подобное): velocity прошлого шага применяется на текущем интервале сигм.
- idea_algorithm: политика `qi21_step_cache` (rel-L1 по латенту, порог tau); в `qi21_image_main`:
  после euler-шага решается, пропускать ли следующий; отчёт run/skipped; флаг `--fcache off|tau`.
- idea_diagram: idea-flow.mmd
- constraints: результат сравнивается с полным прогоном (тот же seed) — PSNR ≥ 30 дБ; LLM/DiT-ядро
  не меняется (только пайплайн тест-программы); default off.
- expected_effect: ≥10 % ускорения на 512²/768×1152 при PSNR ≥ 30 дБ; иначе ARCHIVED.
- base_sha: `1c63d1472`
- branch: `task/IMG-FBC`
