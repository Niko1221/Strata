# REVIEW_REPORT DIT-STREAM-Q8

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение хозяина от 06.12, все роли в одном сеансе; self-approval заменён машинным гейтом)
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA (Q8 DiT на 8 ГиБ; LLM не трогаем) — да.
  - C2 SRP: новая политика `qi21_dit_stream.{hpp,cu}`; в `qi21_dit.cu` только подключение (поля, wp, issue/wait/done) — да.
  - C3 эквивалентность: Q5 streamed vel.bin и PNG (`e3b1d786…`) **бит-в-бит** равны resident — да.
  - C4 раскладки: 297 (gate_layer/proj) и 265 (gate_up) читаются; F из out/gate_up — да.
  - C5 память: Q8 7.59 ГБ при own 1.1–2.1 ГБ, драйвер ≤4.82 ГБ (1024²) — укладывается в 8 ГиБ.
  - C6 тесты: 3×512 fast, 768×1152, 1024², 3×32k LLM stop 41 ток.; серверный e2e (image 36.1 с + чат stop) — да.
  - C7 регрессия LLM: 32k три прогона stop/41; FULL-окна — принятая серия (движок не изменён) — да.
  - C8 артефакты/отчёты: FAST/FULL/INTEGRATION, PATCH, DOC_IMPL, диаграммы, evidence — да.
  - C9 безопасность: prompt через `--prompt-file` (не argv), удаление выходов job, timeout, budget VRAM — да.
  - C10 риски описаны (деквант-оверхед streamed, VAE-раскладка, 297/265) — да.
- rejection_code: none
- verdict: CODE_APPROVED
