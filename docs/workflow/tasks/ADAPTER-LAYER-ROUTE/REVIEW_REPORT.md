# REVIEW_REPORT ADAPTER-LAYER-ROUTE — Stage C final runtime acceptance

- Дата: 2026-11-29.
- Reviewer: N `9ba7a8a6-9973-4bce-8a66-93acde030932`.
- Worktree: `E:/tmp/workflow-adapter-route`.
- Ветка: `task/ADAPTER-ROUTE`.
- База и HEAD: `78de93b766a486dede9e4c4c744c38a64d2a8839`.
- Workflow gate на входе: `G5`.
- C1..C10: PASS.
- rejection_code: отсутствует.
- verdict: `CODE_APPROVED_FINAL`.
- Scope: Stage C final runtime acceptance. Commit, merge, push, release и Stage D не одобрены.

## Идентичность production и exe

Production-код не менялся после `CODE_APPROVED_STAGE_C`:

- `q36_engine.cu`, SHA-256 `c23a98b7ad14cb2cff89f9966c07f7e1e63275c8043491cb7f1aa65d9597f4cf`.
- `q36_route_adapter.cuh`, SHA-256 `cde0e4d59b2c706f1d832ab79a6d5789ee9a70b06ffc918ffb9496feb78f79b1`.
- Baseline Stage B exe `F:/tmp/workflow-adapter-route-baseline/strata-q36.exe`, SHA-256 `c1dfb9cbc70e281ca2f351475cd8147190a50c9832a073312b498c0a13f0eaf2`.
- Candidate Stage C exe `F:/tmp/workflow-adapter-route-build/strata-q36.exe`, SHA-256 `44fb2ed33ee4ae1685e8820e330a75fdebcc2f4456db2c3ef6047d76974d5410`.

Оба exe SHA проверены непосредственно на файлах.

## Build / CTest

- `build-stage-c-all-final.log:7687`: build rc=0 после 175 шагов.
- `build-stage-c-all-final.log:7827`: общий script rc=7 вызван только hygiene `git_engine` dirty-worktree marker, не ошибкой компиляции.
- `test-stage-c.log`: targeted CTest 5/5 PASS, 181.34 s.

## Fast same-route matrix

Bundle: `stage-c-same-route-fast-2026-11-29`.
Summary SHA-256: `979bdc9d78f2be3665b9379675d7fe4f301dad40f9ba637cf4ba670a15c42b35`.

| route | runs | baseline pp / tg | candidate pp / tg | delta pp / tg | parity |
|---|---:|---:|---:|---:|---|
| default | 3 + 3 | 1468.7 / 21.5 | 1481.1 / 23.3 | +0.8442840607% / +8.3720930233% | PASS |
| fused | 1 + 1 | 1523.0 / 23.0 | 1520.3 / 20.3 | −0.1772816809% / −11.7391304348% | PASS |
| int8 | 1 + 1 | 1481.3 / 22.5 | 1471.4 / 22.9 | −0.6683318707% / +1.7777777778% | PASS |
| grouped | 1 + 1 | 807.1 / 22.7 | 807.0 / 22.4 | −0.0123900384% / −1.3215859031% | PASS |

- Все 12 runs valid: rc=0, finishReason=`length`, completionTokens=32.
- Exe path/SHA, config, provenance, engine log, answer/content SHA и actual route mode проверены для каждого run.
- Default/fused/int8 content SHA совпадают с `60a3efbf…`; grouped same-route content SHA `6e8e364d…` совпал между baseline и candidate.
- Fused/int8/grouped single pairs — route coverage, не performance verdict. Короткий decode 32 tokens и один замер tg не используются для speed/regression acceptance.
- Cross-route exploratory bundle не использовался для behavior-pure verdict.

Хронология: default 3 пары и full AB выполнены последовательно. Для fused/int8/grouped candidate runs были перенесены в repaired bundle и хронологически предшествуют baseline; поле `order=AB` в этих summary номинальное. На exact parity/route coverage это не влияет, но эти пары не используются как парный speed measurement.

## Full default

Bundle: `stage-c-full-compare-2026-11-29`.
Summary SHA-256: `6b04a66a5a9a3ef27d7dc458e615b6d716df9baa43756b1447bd7a61dd687444`.

### 160k/512 AB

- 2/2 valid, rc=0, finishReason=`length`, completionTokens=512.
- Baseline Stage B: pp 907.9, tg 16.4.
- Candidate Stage C: pp 908.1, tg 16.3.
- Delta: pp `+0.022028857803735313%`, tg `−0.609756097560965%`.
- Content SHA обеих сторон: `aa623c6ccf39c4b153e45923d7f9a6114ef4ab34ea0fcf95f3134a4036b64df5`.
- Answer SHA обеих сторон: `28328411d8c942be47251b722bdcd234368be9b1786ec0fc592140541591aa4e`.
- Peak VRAM 6991/6991 MiB; min RAM 0.24/0.26 GiB.

### 200k/512 AB

- 2/2 valid, rc=0, finishReason=`length`, completionTokens=512.
- Baseline Stage B: pp 748.2, tg 12.9.
- Candidate Stage C: pp 748.2, tg 12.8.
- Delta: pp `0%`, tg `−0.7751937984496138%`.
- Content SHA обеих сторон: `80da283900013e75ef679585cddda22a3650d526493975add66b9c6b40a24708`.
- Answer SHA обеих сторон: `f1256500ab3b268701490abe4268ac5fee8b51b5eb3133422bee02e5f810f4c0`.
- Peak VRAM 6945/6945 MiB; min RAM 0.26/0.08 GiB.

Severe regression отсутствует: pp в пределах шума, full tg −0.61% и −0.78%. `summary.json` сохраняет `ok=false` только из-за improvement speed gate +4%; `behaviorPureOk=true`, `speedGateIgnored=true`, `failure=null`.

## G5 snapshot

- `state.json`: gate `G5`, base/branch корректны.
- 11/11 зарегистрированных артефактов существуют и совпадают с SHA.
- `state.metrics` совпадает с `metrics.json`.
- Candidate rows metrics совпадают с raw fast/full ledgers.
- `FAST_RUN_REPORT.md` и `FULL_RUN_REPORT.md` зарегистрированы и соответствуют raw evidence.
- `workflow.py validate --task-id ADAPTER-LAYER-ROUTE`: PASS.
- `git diff --check`: PASS.
- Независимый `stage-c-runtime-proof.json`, SHA-256 `fbb005d0d9e4be6459aa3f572b1279e64a0521624f5c1e4dd94551f5a3e68c16`: full 4/4 и fast 12/12 PASS.

## C1–C10

| Критерий | Результат | Доказательство |
|---|---|---|
| C1 `code==TASK_IDEA/PLAN` | PASS | Production SHA неизменны после code review; scope Stage C сохранён. |
| C2 correctness | PASS | Build rc=0, CTest 5/5, fast/full exact parity; severe regression отсутствует. |
| C3 security | PASS | Нет новых входов, секретов, shell-вызовов, прав или зависимостей. |
| C4 fallback/defaults | PASS | Same-route matrix покрывает default/fused/int8/grouped; actual route mode подтверждён. |
| C5 `DOC_IMPL==code` | PASS | Production contract и предыдущий code review остаются действительными. |
| C6 `DOC_IMPL==TASK_IDEA` | PASS | Runtime evidence соответствует approved Stage C scope. |
| C7 evidence protocol | PASS | Fast 12/12, full 4/4, exe/config/log/answer identity, SHA и raw bundles зафиксированы. |
| C8 base valid/re-based | PASS | HEAD равен base `78de93b76`; baseline/candidate exe identity разделены и проверены. |
| C9 no subagents/delegation recorded | PASS | A/H/N зафиксированы; события G0→G5 согласованы; N субагентов не запускал. |
| C10 no unapproved dependencies | PASS | Manifests, lockfiles, imports, CI и внешние сервисы не менялись. |

## Итог

Blockers отсутствуют. Stage C получает `CODE_APPROVED_FINAL` в behavior-pure runtime scope: build/CTest, same-route coverage и full exact-parity/no-severe-regression evidence подтверждены.

Improvement speed gate +4% к behavior-pure refactor не применяется. Single-pair fast routes не являются speed verdict.

Для state machine A должен зарегистрировать технический verdict `CODE_APPROVED`; содержательный N verdict остаётся `CODE_APPROVED_FINAL`.

Это не commit/merge/push approval. Production edits, commits, tests, build, GPU, merge и push в рамках этого review не выполнялись.
