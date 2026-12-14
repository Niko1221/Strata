# TASK_IDEA UPSTREAM-209BE8E61

- goal: влить upstream v0.2.28 (209be8e61, Merge Control 0.1.75.2) в наш форк: 1785 коммитов от базы
  f73230dbd; 8 конфликт-файлов; цель — кандидат, на который переводятся дальнейшие улучшения (DFlash2-порт, K1/K2).
- idea_algorithm: ветка от upstream/main 209be8e61 → merge нашего main 89cf9a8c4 → разрешение 8 конфликтов
  по матрице: iq_kernels = upstream (наши фичи kCanSub8/NT512 уже в апстриме), i8_expert/moe_fused/.gitignore =
  hybrid (union), inkling_fit/SETTINGS.md = upstream, settings-register = пересобран генератором, check.yml =
  удалён форком (решение хозяина открыто).
- idea_diagram: idea-flow.mmd
- constraints: дефолты не меняются; гибрид-ядра — только union поддержки форматов; docs-работы пропускаются
  (указание хозяина); коммиты A; N-роль — по разрешению хозяина 2026-12-06 (все 3 роли).
- expected_effect: кандидат собирается; parity/smoke на Qwen3.6 и Qwen4 без изменения ответов; гейт остаётся
  blocked до build/GPU-evidence.
- base_sha: `209be8e612f987e3f1ccb76f74e2dd16368106eb`
- branch: `sync/upstream-209be8e61`
