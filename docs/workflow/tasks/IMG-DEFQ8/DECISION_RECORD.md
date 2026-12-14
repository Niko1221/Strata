# DECISION_RECORD IMG-DEFQ8

- decision: ACCEPTED — дефолты на Q8+/BF16, низшие кванты остаются opt-in.
- reason: на стенде хранятся только Q8+/BF16; TE8 даёт максимум качества, streamed держит 0.635 ГБ;
  широкая поддержка квантов в коде сохранена по требованию.
- evidence: FAST_RUN_REPORT.md, FULL_RUN_REPORT.md, glm/2026-12-11_session/evidence/defq8_*.
