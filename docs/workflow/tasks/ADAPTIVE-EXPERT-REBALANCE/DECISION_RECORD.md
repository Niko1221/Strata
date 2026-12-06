# DECISION_RECORD

- decision: `ARCHIVED/no_change/regress`
- reason: Adaptive apply не прошёл hard gate exact parity на 160k. Prompt-cap fix убрал tg-регрессию, но decode adaptive cadence/cap меняет размещение экспертов и численный результат. Fixed-slots control подтвердил, что placement влияет на ответ. Дальнейшее сведение decode к fixed 32/8 устраняет смысл adaptive apply.
- evidence: `FULL_RUN_REPORT.md`, `metrics.json`, `glm/2026-11-30_session/adaptive-rebalance/full-apply-b1-fail-report.md`, `glm/2026-11-30_session/adaptive-rebalance/fixed-slots-b1-report.md`, `glm/2026-11-30_session/adaptive-rebalance/full-apply-prompt-cap-report.md`.
- feedback: Code follow-up одобрен N, runtime apply отклонён. Shadow diagnostic остаётся потенциально полезным, но его принятие в main — отдельный scope и отдельное решение пользователя. Production code в main не merge.
