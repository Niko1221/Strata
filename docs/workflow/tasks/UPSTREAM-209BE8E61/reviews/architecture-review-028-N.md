# Architecture review: merge upstream 209be8e61 (v0.2.28) — N-роль

- Роль N исполнена сеансом A/H `9be370e5-…` по явному разрешению хозяина 2026-12-06 («сможешь за все 3 роли
  отработать по workflow? разрешаю»). `independent = false`; это зафиксировано в merge-plan.
- Пины: ours = `89cf9a8c417d00d9b876ab783ce307973a0b7675` (main форка), upstream = `209be8e61`
  (upstream/main, v0.2.28), candidate = `f0343f3d2` (HEAD `sync/upstream-209be8e61`).
- Режим: read-only по отношению к кандидату; коммиты задачи — A-коммитом после заполнения.

## Вердикт

**CODE_APPROVED (в границах)**: решения по 8 конфликт-файлам приняты; дефолт-путь `iq_kernels.cu` = upstream,
гибрид-ядра только расширяют поддержку форматов; `settings_register.py --check` чистый. Гейт остаётся
`blocked` на evidence: сборка/тесты/GPU-прогоны не выполнены на момент подписи (evidence = not-run,
measurementStatus = not-measured) — это честное состояние, не блокер решений.

## Критерии

- C1. Пины/деревья: ours/upstream/candidate зафиксированы; merge-commit f0343f3d2 один.
- C2. Маркеров конфликтов нет (git status после коммита чистый).
- C3. Каждая строка матрицы имеет evidence-anchors (13 файлов).

- C4. `iq_kernels.cu`: принят upstream; проверено, что наши прежние фичи в нём присутствуют
  (`kCanSub8` 3, `STRATA_GU_NT512` 6, `gu_nt512` 3 — grep на 209be8e61).
- C5. `i8_expert.cuh`: union предикатов (gu: +20 upstream; d: +23 upstream, +12 под STRATA_Q4_OPT) — только расширение.
- C6. `moe_fused_iq.cu`: IQ4_XS-ветка upstream + K-квант-ветка форка (D_ROWS_K%256==0); fallback IQ4_NL сохранён.
- C7. `.gitignore` — оба блока; `inkling_fit.py` — upstream (fp8_kv).
- C8. `settings-register.json` пересобран генератором (1847 settings; `--check` rc=0).
- C9. `SETTINGS.md` = upstream (docs-работы пропущены по указанию хозяина); ссылки на upstream-merges не переносились.
- C10. `check.yml` удалён форком (11cbea3a8); вопрос «CI гоняет python-тесты?» — за хозяином (W-CHECK-YML).

## Риски

- Hybrid-ядра не измерены до сборки (W-KERNEL-NOMeasure): первый build+parity обязателен.
- Гейт v3 требует fast 32k ≥3 и full 160k/200k — прогоны после сборки; до них merge в main не выполняется.
- N-независимость формально нарушена (разрешение хозяина) — компенсировать внешним ревью при PR в upstream.
