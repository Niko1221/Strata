# DECISION_RECORD U4-chunk8192

- decision: accepted-as-setting (код не менялся; рекомендован `--prefill 8192` в стартовом профиле форка)
- reason: pp +20,6 % (32k), +30,6 % (160k), +28,8 % (200k); tg +8–24 %; слоты и cache hit не изменились.
- evidence: FAST_RUN_REPORT.md, glm/2026-12-07_session/u4/*.jsonl, start_qwen4_fork-скрипт обновлён на 8192.
- feedback: единственный пункт плана, закрытый чистой настройкой; гейт MERGED не ставится (нет кода),
  задача фиксируется на G5 как настройка с доказательствами.
