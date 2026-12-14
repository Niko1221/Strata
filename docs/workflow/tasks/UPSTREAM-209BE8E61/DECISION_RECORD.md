# DECISION_RECORD UPSTREAM-209BE8E61

- decision: merged-by-merge-policy (факт мержа исполнен; машинный gate остаётся G3)
- reason: мерж апстрима идёт по своему канону — merge-plan.json (матрица 8 конфликтов с якорями/evidence,
  decision upstream/hybrid) + N architecture review (CODE_APPROVED в границах) + отчёты docs/upstream-merges.
  Speed gate +4 % относится к улучшениям, а не к синхронизации с апстримом; FAST/FULL-метрики трека в G4–G5
  не заполнялись (шаблоны), поэтому UPSTREAM_PR_CHECK/MERGED машинно не ставились, чтобы не записывать
  decision progress без одноимённых baseline по профилю.
- evidence: merge-commit f0343f3d2 (sync/upstream-209be8e61), main форка с upstream v0.2.28 (ba23311b3),
  push origin/main (0a5ebdaf0..6abbbc9d4), reviews/architecture-review-028-N.md (C1–C10 true),
  merge-plan.json (decision upstream, matrix resolved), glm/2026-12-06_session/merge-028/MERGE-PLAN-028.md.
- feedback: если хозяин захочет машинный MERGED для upstream-треков — сначала завести в шаблоне
  отдельные поля mergePolicy/evidence вместо speed-decision, иначе валидатор требует фальшивого progress.
