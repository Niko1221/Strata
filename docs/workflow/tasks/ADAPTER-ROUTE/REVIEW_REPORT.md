# REVIEW_REPORT ADAPTER-ROUTE — Stage B final rereview

- Дата: 2026-11-29.
- Reviewer: N `9ba7a8a6-9973-4bce-8a66-93acde030932`.
- Worktree: `E:/tmp/workflow-adapter-route`.
- Ветка: `task/ADAPTER-ROUTE`.
- База и HEAD: `a0c8d17b559274c2a8ec876e7a6800b2f05e919f`.
- Workflow gate на входе: `G4`.
- C1..C10: PASS.
- rejection_code: отсутствует.
- verdict: `CODE_APPROVED_FINAL`.
- Scope: Stage B code/build/runtime acceptance. Commit, merge, push, release и Stage C не одобрены.

## Идентичность production и exe

Production-код не менялся после `CODE_APPROVED_STAGE_B`:

- `q36_engine.cu`, SHA-256 `d87c840cb256aee36eb63998edb44dcedb88275bf95456d67e0181e556b3a130`.
- `q36_route_adapter.cuh`, SHA-256 `8b6ab08b6956bbb952e6950b2d595979d6f91a9a1a509da876a7bf355f4d8079`.
- Production numstat: `+63/-27`.
- Baseline Stage A exe `F:/tmp/workflow-adapter-extraction-build/strata-q36.exe`, SHA-256 `cf98c40af9bdb5aed8aca809d2acde6d204e4976895b439db27a48a9cc42e7a4`.
- Candidate Stage B exe `F:/tmp/workflow-adapter-route-build/strata-q36.exe`, SHA-256 `c1dfb9cbc70e281ca2f351475cd8147190a50c9832a073312b498c0a13f0eaf2`.

Оба exe SHA проверены непосредственно на файлах.

## FULL_BASELINE_EXE_IDENTITY — закрыт

Новый bundle `stage-b-full-compare-2026-11-29` содержит однозначную identity обеих сторон:

- `summary.json` явно фиксирует `baselineExeSha256=cf98c40a…`, `candidateExeSha256=c1dfb9cb…` и route `default` на обеих сторонах.
- Каждая строка `ledger.jsonl` содержит правильные `exe` и `exeSha256` для своей стороны.
- Каждый `engine-config.json` указывает соответствующий exe и `STRATA_Q36_ROUTE_SELECTOR=default`.
- Каждый `engine.log:1` подтверждает фактически запущенный exe path.
- Независимый пересчёт identity/config/log/ledger: PASS.

Предыдущий bundle `stage-b-full-smoke-2026-11-29` больше не используется для acceptance.

## Full runtime evidence

### 160k/512 AB

- 2/2 valid, rc=0, finishReason=`length`, completionTokens=512.
- Baseline Stage A: pp 906.6, tg 16.0.
- Candidate Stage B: pp 908.1, tg 16.0.
- Delta: pp `+0.16545334215751772%`, tg `0%`.
- Content SHA обеих сторон: `aa623c6ccf39c4b153e45923d7f9a6114ef4ab34ea0fcf95f3134a4036b64df5`.
- Answer SHA обеих сторон: `28328411d8c942be47251b722bdcd234368be9b1786ec0fc592140541591aa4e`.
- Peak VRAM 6954/6954 MiB; min RAM 0.02/0.20 GiB.
- Severe regression отсутствует.

### 200k/512 AB

- 2/2 valid, rc=0, finishReason=`length`, completionTokens=512.
- Baseline Stage A: pp 748.1, tg 12.7.
- Candidate Stage B: pp 747.5, tg 12.7.
- Delta: pp `−0.0802031813928683%`, tg `0%`.
- Content SHA обеих сторон: `80da283900013e75ef679585cddda22a3650d526493975add66b9c6b40a24708`.
- Answer SHA обеих сторон: `f1256500ab3b268701490abe4268ac5fee8b51b5eb3133422bee02e5f810f4c0`.
- Peak VRAM 6908/6908 MiB; min RAM 0.26/0.22 GiB.
- Severe regression отсутствует.

Medians/delta пересчитаны из raw ledger и совпали с summary. Actual answer/provenance/content SHA проверены по файлам.

## Финальный G4 snapshot

- `state.json`: gate `G4`, base/branch корректны.
- 10/10 зарегистрированных артефактов существуют и совпадают с SHA.
- `state.metrics` совпадает с `metrics.json`.
- Candidate rows в metrics совпадают с новым raw bundle.
- `FULL_RUN_REPORT.md` обновлён и содержит правильные baseline/candidate identity и результаты.
- `workflow.py validate --task-id ADAPTER-ROUTE`: PASS.
- Build rc=0, CTest 5/5 и fast 32k 6/6 exact parity из предыдущей приёмки остаются действительными; production-код не менялся.

`summary.json` сохраняет `ok=false` только из-за improvement speed gate +4%. Для behavior-pure refactor acceptance основан на exact parity и отсутствии severe regression, поэтому speed gate не является блокером.

## C1–C10

| Критерий | Результат | Доказательство |
|---|---|---|
| C1 `code==TASK_IDEA/PLAN` | PASS | Scope Stage B и six replacements соответствуют approved contract; production SHA не менялись. |
| C2 correctness | PASS | CUDA build rc=0, CTest 5/5, fast/full exact parity; full baseline identity закрыта. |
| C3 security | PASS | Нет новых сетевых входов, shell-вызовов, секретов, прав или зависимостей. |
| C4 fallback/defaults | PASS | Env/defaults/warning/fallback semantics сохранены; full сравнение идёт с route `default` на обеих сторонах. |
| C5 `DOC_IMPL==code` | PASS | `DOC_IMPL.md` соответствует adapter header и шести replacements. |
| C6 `DOC_IMPL==TASK_IDEA` | PASS | Scope, support boundary и запрет Stage C/#68 совпадают. |
| C7 evidence protocol | PASS | Fast 3+3 и full 160k/200k AB имеют корректные refs, windows, profiles, exe identity и raw bundles. |
| C8 base valid/re-based | PASS | HEAD равен base `a0c8d17b5`, production SHA совпадают с approved Stage B. |
| C9 no subagents/delegation recorded | PASS | A/H/N зафиксированы; события G0→G4 согласованы; N субагентов не запускал. |
| C10 no unapproved dependencies | PASS | Manifests, lockfiles, imports, CI и внешние сервисы не менялись. |

## Итог

`FULL_BASELINE_EXE_IDENTITY` закрыт. Stage B получает `CODE_APPROVED_FINAL` в статическом, build/CTest и runtime exact-parity/no-severe-regression scope.

Для state machine G5 A должен зарегистрировать технический verdict `CODE_APPROVED`; содержательный N verdict остаётся `CODE_APPROVED_FINAL`.

Это не commit/merge/push approval. Edits production-кода, commits, tests, build, GPU, merge и push не выполнялись.
