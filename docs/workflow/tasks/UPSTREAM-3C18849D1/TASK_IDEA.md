# TASK_IDEA UPSTREAM-3C18849D1

- goal: влить upstream `3c18849d1` (+62 к v0.2.29) в форк-main `949d82231`; изменения — Intel Arc/SYCL, Control 0.1.78,
  release tools; конфликт один — `settings-register.json` (генерируемый).
- idea_algorithm: sync-ветка от upstream → merge main → settings-register = upstream + пересборка; сборка q4lite+q36;
  parity 4/4; smoke; FAST 32k ×3 (пары в тишине); FULL 160k/200k; N-ревью; ff; push по слову.
- artifacts: merge-plan.json, idea/algorithm (json+mmd), PATCH, FAST/FULL, REVIEW (N=self), INTEGRATION, PR-check.
