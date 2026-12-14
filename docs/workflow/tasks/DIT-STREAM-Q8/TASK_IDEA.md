# TASK_IDEA DIT-STREAM-Q8

- goal: дать серверу форка генерацию картинок Qwen-Image-2.1 на 8 ГиБ VRAM, где Q8 DiT (7.07 ГиБ) не
  помещается резидентно, средствами Страты: блочные веса DiT возятся в VRAM из RAM/SSD по той же схеме,
  что уже делает текст-энкодер (`qwen3vl_te.cu`).
- idea_algorithm: политика `qi21_dit_stream` — non-block веса резидентно, блоки трансформера в `slots`
  (2–4) слотах; блок `i+2` копируется на copy-stream, пока считается блок `i`; compute-stream ждёт
  событие загрузки слота, затем освобождает его событием done. Источник байт — mmap GGUF (RAM page cache,
  холодные страницы — SSD).
- idea_diagram: idea-flow.mmd
- constraints:
  - resident-режим и f16-resident остаются как были (тесты `strata-dit-step` не ломаются);
  - streamed обязан давать тот же результат, что resident (те же байты, тот же порядок GEMM);
  - Turbo-расписание 8 шагов, только `strata-image`/сервер; LLM-движок не трогаем;
  - бюджет VRAM стриминга (`QI21_DIT_VRAM_GIB`, default 6) и `--dit-mode auto|resident|streamed`.
- expected_effect: Q8 7.07 ГиБ работает на 8 ГиБ: на устройстве ~resident(non-block)+slots×блок
  (≈0.5 ГиБ), трафик ≈7.07×8 шагов; сервер отдаёт PNG через `POST /v1/images/generations`.
- base_sha: `0e9d64b19e2fbc768b13adf1b089b8fe0681b05f`
- branch: `task/DIT-STREAM-Q8`
