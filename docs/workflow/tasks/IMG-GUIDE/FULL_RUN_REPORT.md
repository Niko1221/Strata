# FULL_RUN_REPORT IMG-GUIDE

- RU и EN файлы сверены по цифрам: 512² 8.65 hit / ~11 miss; 768×1152 12.3–12.4 (Viggle) и 23.1
  (Sakura); 1024² 27.9; ChatR 512² 237 с; warm 27.3 с / 16.97 ГБ; слои/профили/флаги совпадают.
- восстановленные из кода факты: prefill 4096 (qwen4) и 2048 (q36) в текущем fork_setup; KV-типы;
  STRATA_DIT_SLOTS/AHEAD; cond-cache.
