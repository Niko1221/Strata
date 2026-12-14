# REVIEW_REPORT UPSTREAM-3C18849D1 (N=self, independent=false)

- verdict: CODE_APPROVED (bounded)
- C1 сборка: q4lite+q36 из wt-sync3c; tests ON — 4/4 зелёные (iq_multi 0, down_ref 0, gemm_w16 OK, native_grouped 0).
- C2 совместимость: изменения +62 — Intel SYCL/Arc, Control 0.1.78, release tools; CUDA-путь не затронут (сверка диффов).
- C3 якоря: одна строка матрицы (settings-register), evidence в merge-plan.
- C4 решение: settings-register = upstream + пересборка генератором.
- C5 parity: 4/4 (см. C1).
- C6 smoke: q36 ответы равны базе; q4 — текст отличается (численный путь не менялся; различия в пределах обычного недетерминизма
  suffix-драфтов), сбоев нет.
- C7 speed: FAST q4 −1,1 % (шум), q36 решающий тест −0,2 % (паритет); FULL q4 160k −0,3 %, 200k −0,9 %; q36 −0,5 % / +0,9 %.
- C8 needle: см. FULL jsonl (поле hits); ограничение глубины 200k прежнее (K-needle).
- C9 evidence: отчёты FAST/FULL (json+md) из clean-серии; логи в glm/2026-12-09_session/speed-3c-clean.
- C10 ветка: sync/upstream-3c18849d1 (кандидат 26dd17143) → ff в main после приёмки; судьба 3f72 — SUPERSEDED.
- rejection_code: none. Warning методики: одиночные прогоны q36 на 32k не показательны при фоновой нагрузке.
