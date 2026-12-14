# DECISION_RECORD R1-q36-v028-regress

- decision: FIXED (в main, коммит 8069da9b2)
- root cause (бисекция сборок, не догадка):
  1) чистый upstream v0.2.28 q36 — РАБОТАЕТ (pin -1, 448 с);
  2) наш main (upstream+форк) — ПАДАЕТ (illegal access в H2D ecpu на первом 12k промпте);
  3) main с гибридами i8_expert.cuh+moe_fused_iq.cu, откатанными к upstream — РАБОТАЕТ (189,9 с);
  4) main с НАШИМ i8_expert.cuh и upstream moe_fused_iq — ПАДАЕТ (410 с, та же ошибка).
  Значит корень — наш i8_expert.cuh: merge-гибрид добавил тип 20 в i8_gu_type и 23 в i8_d_type
  (в обе ветки). Huihui/IQ4_XS: down-тип 23 → пошёл в i8-ядро, которое этот тип в общем (не q4_lite)
  пути не умеет корректно → illegal. В v0.2.27 списки были upstream-овые (без 20/gu и 23/d) — и работало.
- fix: engine/src/kernels/cuda/i8_expert.cuh приведён к upstream 209be8e61 (5 строк).
- evidence: q36 (main+fix) Huihui 12k: 128,6 с без ошибки; q4lite (main+fix) агент S2: 50,0 с (все туры ≤8,26 с,
  цель U1); KAT-190k на main+fix — см. glm/2026-12-07_session/u6/kat-190k.json.
- second defect (не исправлен, отдельно): хост-пиннинг экспертов (37/40 слоёв, ~16 ГиБ) на 8-ГБ sm_86/WDDM
  даёт тот же illegal даже на рабочей v0.2.27; обход — --pinned-layers -1. Кандидат на upstream-issue.
- урок: «гибрид-мерж» типов i8 — не безобидное расширение; расширять только под STRATA_Q4_OPT и только
  при наличии парного теста формата.
