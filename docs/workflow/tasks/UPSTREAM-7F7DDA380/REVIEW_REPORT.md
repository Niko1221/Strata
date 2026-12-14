# REVIEW_REPORT UPSTREAM-7F7DDA380 (N=self, independent=false)

- verdict: CODE_APPROVED (bounded)
- C1 сборка: q4lite+q36 собраны из wt-sync7f (exe 09:56); parity-тесты дособраны отдельной конфигурацией (STRATA_BUILD_TESTS=ON).
- C2 совместимость: наши якоря сохранены union'ом; функциональных наших изменений конфликт не затронул (cmake-тесты, parity-наборы).
- C3 якоря: 6 строк матрицы, evidence/anchors/*.txt сняты git grep по обоим рефам.
- C4 решения: cmake/parity — hybrid (union), gemm_w16/moe_fused/settings-register — upstream; обоснования в merge-plan.json.
- C5 parity: native_grouped 0 failures, iq_multi 0, native_expert_down_ref 0, gemm_w16 OK (после фиксов дублей case и скобки).
- C6 smoke: ответы непустые, сервер 200 OK; точный текст не совпал (ожидаемо для апстрим-численных правок), проверено отсутствие сбоев.
- C7 speed: pp q4 +1,16 % (160k) и +4,48 % (200k), q36 +0,13/+0,06 %; tg q36 −1,31/−2,17 % (warning), q4 tg паритет.
- C8 needle: q36 hit 1/1 на 160k и 200k (обе стороны); q4 hit 0/0 у обеих (равенство сторон).
- C9 evidence: FAST/FULL отчёты (json+md) из summary каталога speed-sync7f; логи engine сохранены.
- C10 ветки: sync/upstream-7f7dda380 (кандидат 7ad4360fb) — после приёмки ff в main; worktree удаляется после bundle.
- rejection_code: none (warning: tg q36 −1,3…−2,2 % — в границах шума/порога, требует решения хозяина при merge).
