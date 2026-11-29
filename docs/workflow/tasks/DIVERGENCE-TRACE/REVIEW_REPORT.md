# REVIEW_REPORT DIVERGENCE-TRACE — #68 final runtime acceptance

- Дата: 2026-11-29.
- Reviewer: N `9ba7a8a6-9973-4bce-8a66-93acde030932`.
- Worktree: `E:/tmp/workflow-divergence-trace`.
- Ветка: `task/DIVERGENCE-TRACE`.
- База и HEAD: `ffac21ce7a61a9df02cc91687620c19d3b9936c6`.
- Workflow gate на входе: `G3`.
- C1..C10: PASS.
- rejection_code: отсутствует.
- verdict: `CODE_APPROVED_FINAL`.
- Scope: final runtime acceptance #68. Commit, merge, push и release не одобрены.

## Идентичность

Предыдущий code verdict: `CODE_APPROVED_STAGE_C`, SHA-256 `2c4545999b43e47f1c75a0219714a6bedcb92b83492b4135db68e8f0ce391f11`.

Финальные SHA совпали с брифом:

- `q36_divergence_trace.py`: `695ce9d2f73db2fcc07d80266459c1e6a2eade4f050cf60de2f267cb6e9236ce`.
- `test_q36_divergence_trace.py`: `1c4eb8c70699b34885d041d122d267250f12af6de8b681f3916e22098b2eb2c4`.
- `PATCH.diff`: `abf0d4f8213d40cc579b7c5ff71ad9213b68c6a7fcfeecce35af79c5946e5e3f`.
- `proof-68.json`: `e701cb73609eaca6ea64b208adce98f2b4dd597353df96bb73b8b1b079141f0e`.
- `runtime-proof-68.json`: `a9244a10e1b2061c060c69880b51d0c91efec6211638d69f1cfb1a0eedcd9c0a`.

## Build / CTest

- Candidate build rc=0; exe SHA `d95e189dd0f755d5eadd3264d3d60cb212106911a766882b4b192777a25f28a9`.
- Baseline emitter-only build rc=0; exe SHA `5f2adb80a7a4409339891c80822446754184f84760b9620f0915bd8773fc3f54`.
- Targeted CTest 6/6 PASS, 180.97 s:
  - `q36_metadata_test`;
  - `q36_divergence_trace_test`;
  - `iq_multi_parity`;
  - `gemm_w16_parity`;
  - `native_grouped_parity`;
  - `prefill_fused_q36_test`.
- Python 21/21, wrapper self-test и C++ emitter test PASS по A evidence.

## Baseline emitter-only identity

- Header побайтно равен candidate: SHA `4d80c02af315d7213de99a1ea83a7c68d25705b1bdba01c2d397b1bc102c2f67`.
- Baseline engine побайтно после нормализации newline равен candidate engine с удалёнными ровно четырьмя CLI-carrier строками.
- Baseline config не передаёт `--trace-divergence`; trace включается только через `STRATA_Q36_DIVERGENCE_TRACE=1`.
- Candidate config передаёт `--trace-divergence` и также устанавливает trace env.
- Оба exe имеют разные SHA и используют один toolchain/профиль.

## Default-off smoke

- Main baseline exe `44fb2ed33ee4ae1685e8820e330a75fdebcc2f4456db2c3ef6047d76974d5410`.
- Candidate exe `d95e189dd0f755d5eadd3264d3d60cb212106911a766882b4b192777a25f28a9`.
- Route default, trace off, без CLI flag.
- 2/2 valid, completionTokens=32.
- Exact content/answer parity.
- JSONL records 0/0; независимый подсчёт engine logs также дал 0/0.

## Real AB-pair

Bundle: `real-ab-layout-fix-2026-11-29`.

- Baseline emitter-only `5f2adb80`, route default.
- Candidate `d95e189d`, route fused.
- Prompt SHA `95dce447c0b7fbe77e5a0184b50a2d5a27d3ac21c5dd2b15577815e5f0336bc5`.
- Summary SHA `993ddc3c2a52943203e8e5863488e643615f752652d7057a455fdb12a61b805d`.
- Baseline records SHA `9962bc9f39887458adabe3cbb8706b667a03d51defd17914e898681726c74b13`.
- Candidate records SHA `c569f70fdab78ffe8797b2b23d41b58d701259a848c00403959e32630ad9aec9`.

Независимый пересчёт:

- 2200/2200 records на сторону;
- 440 canonical groups по пять stages;
- sequence `1..2200` и stage order PASS;
- payload mismatches без route/layout: 0;
- route differences: 200; layout differences: 80 — ожидаемые route-specific metadata;
- hash и canonical metadata совпали;
- orphans, parse errors, partial tails и canonical errors отсутствуют;
- compare verdict: `pass`.

## Workflow snapshot

- `state.json`: gate `G3`, base/branch корректны.
- 9/9 зарегистрированных артефактов существуют и совпадают с SHA.
- Полный `PATCH.diff` побайтно равен code diff.
- `proof-68.json`: 49/49 checks true.
- `workflow.py validate --task-id DIVERGENCE-TRACE`: PASS.
- `git diff --check`: PASS.

## WorkflowNote

Подтверждаю следующий `workflowNote` как явный policy exception для diagnostic feature:

> #68 DIVERGENCE-TRACE — diagnostic feature. N scope требует один real AB-pair и default-off smoke; optimization metrics 32k/160k/200k и improvement speed gate не применяются. Final acceptance основан на build rc=0, CTest 6/6, default-off exact parity 2/2 с JSONL 0/0 и real AB 2200/2200 records / 440 groups с payload parity без route/layout. Optimization metrics не fabricate.

Ручное закрытие state machine допустимо только после регистрации этого note и ссылок на `N-final-runtime-review.md`, `runtime-proof-68.json` и raw bundle. Нельзя записывать фиктивные `progress`, speed results или отсутствующие full-window metrics.

## C1–C10

| Критерий | Результат | Доказательство |
|---|---|---|
| C1 `code==TASK_IDEA/PLAN` | PASS | Approved scope и PATCH identity сохранены. |
| C2 correctness | PASS | Build/CTest/default-off/real AB PASS; runtime blockers закрыты. |
| C3 security | PASS | Нет новых входов, секретов или зависимостей. |
| C4 fallback/defaults | PASS | Default-off smoke и unavailable semantics подтверждены. |
| C5 `DOC_IMPL==code` | PASS | Документы соответствуют финальному коду. |
| C6 `DOC_IMPL==TASK_IDEA` | PASS | Scope и exclusions совпадают. |
| C7 evidence protocol | PASS | Raw AB/default-off bundles, SHA и comparator proof зафиксированы. |
| C8 base valid/re-based | PASS | HEAD равен base `ffac21ce7`; exe/source identity разделены и проверены. |
| C9 no subagents/delegation recorded | PASS | A/H/N зафиксированы; N субагентов не запускал. |
| C10 no unapproved dependencies | PASS | Manifests/lockfiles/CI не менялись. |

## Итог

Blockers отсутствуют. `CODE_APPROVED_FINAL` выдаётся для #68 DIVERGENCE-TRACE в runtime scope.

Production edits, commits, tests, build, GPU, merge и push в рамках этого review не выполнялись.
