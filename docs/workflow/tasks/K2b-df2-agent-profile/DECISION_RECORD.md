# DECISION_RECORD K2b-df2-agent-profile

- decision: ARCHIVED (no_change)
- reason: правило cache-heavy→DF2 off даёт 0,2 с против живого DF2 (56,0 vs 55,8, в пределах шума).
  С selq4-паком + learned conf (K2) драфтер в агентном профиле стал нейтральным (было 74,2 с с Q8-паком),
  поэтому отключать его больше незачем. Код остаётся opt-in (`draft_off_when_cached`), по умолчанию молчит.
- evidence: FAST_RUN_REPORT.md (runs 76,3/55,5/56,0; control 55,8; target 61,7), metrics 32k decision pass,
  REVIEW_REPORT CODE_APPROVED C1–C10, сборка G:/tmp/build-k2b-df2 2026-12-06 21:39.
- feedback: побочный результат важнее правила — рычаг 1 (selq4, −175 МиБ VRAM) + рычаг K2 (conf auto 0.35)
  сняли проигрыш DF2 в агенте; в main — только порт DF2 (уже PR #8416), эвристику не вливать.
