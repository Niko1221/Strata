# TASK_IDEA UPSTREAM-7F7DDA380

- goal: влить upstream 7f7dda380 (+285 коммитов от 209be8e61) в наш форк-`main` `8dd9e4f1f` (после R1/R2):
  кандидат для дальнейших работ (U3/DF2-default, хвост настроек), с сохранением всех наших модификаций.
- idea_algorithm: ветка от upstream `7f7dda380` в worktree `wt-sync7f` → merge нашего main `8dd9e4f1f` →
  6 конфликтов по матрице решений (см. `glm/2026-12-08_session/MERGE-COMPARE-7f7dda380.md`):
  * cmake/strata_gpu_engine.cmake — оба теста (upstream sub8-off + наш IQ2-down ref);
  * kernels/iq_multi_parity.cpp — объединение наборов типов (IQ1 {10,11} upstream + наши {16..23,29,42,12,13,7,8});
  * kernels/native_grouped_parity.cpp — объединение (пары IQ1 {10,11,18,21} + наши IQ2/IQ3/GSQ {19,29}/moe_sh9);
  * prefill/gemm_w16_parity.cu — upstream `_MSC_VER`;
  * prefill/moe_fused_iq.cu — upstream (iq_down_format введён апстримом; наш main был старее);
  * terminal/data/settings-register.json — upstream + пересборка генератором (`--check`).
- gates: сборка q4lite и q36; parity-тесты (native_grouped, iq_multi, native_expert_down_ref, gemm_w16);
  smoke ответов (Abiray = build-q4lite-merge028, KAT = build-r2); speed-контроль same-window (baseline `8dd9e4f1f`);
  N-ревью; ff-merge в main и push — по слову хозяина.
- artifacts: merge-plan.json, idea/algorithm (json+mmd), PATCH.diff (7f7dda380..кандидат), отчёты FAST/FULL,
  REVIEW_REPORT (N=self, independent=false), INTEGRATION_REPORT, UPSTREAM_PR_CHECK.
