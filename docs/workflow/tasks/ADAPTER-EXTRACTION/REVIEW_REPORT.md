# REVIEW_REPORT ADAPTER-EXTRACTION — Stage A final acceptance

- Дата: 2026-11-29.
- Reviewer: N `9ba7a8a6-9973-4bce-8a66-93acde030932`.
- Worktree: `E:/tmp/workflow-adapter-extraction`.
- Ветка: `task/ADAPTER-EXTRACTION`.
- База и HEAD: `2b74ad1c7cfc31deecd4121f101753d3facd959b`.
- Workflow gate на входе: `G4`.
- C1..C10: PASS.
- rejection_code: отсутствует.
- verdict: `CODE_APPROVED_FINAL`.
- Scope: Stage A code/build/runtime acceptance. Commit, merge, push, release и Stage B/C не одобрены.

## Идентичность кода и сборки

Production-код не менялся после `CODE_APPROVED_STAGE_A`:

- `engine/src/prefill/moe_fused_iq.cu`, SHA-256 `5c66df7e4257b7c212a899c0da8d8270b0f87c8766c8fdf4eb1f8225a77e5b5c`.
- `engine/src/prefill/moe_fused_iq_parity.cuh`, SHA-256 `e28b39489d361a7eb906fa21f84e3b5c6d0bdfed29f4218ddcd3bcac8dad8361`.
- Candidate exe `F:/tmp/workflow-adapter-extraction-build/strata-q36.exe`, SHA-256 `cf98c40af9bdb5aed8aca809d2acde6d204e4976895b439db27a48a9cc42e7a4`.
- Baseline exe `F:/tmp/fix-manual-fused-parity-build/strata-q36.exe`, SHA-256 `d239b775c58e0459f8deabbae7cf8924a4f83e06e5a283dc5871cb665fc8c80f`.

Оба exe SHA проверены непосредственно на файлах. Build log использует источник `E:/tmp/workflow-adapter-extraction/engine` и компилирует изменённый `moe_fused_iq.cu`; это не перенесённый cache от другого дерева.

## Сборка и CTest

- `build-stage-a-all-final.log:7726`: `build rc=0` после 175 шагов.
- `build-stage-a-all-final.log:7866`: общий script rc=7 вызван только hygiene-отказом из-за dirty worktree (`git_engine`), не ошибкой компиляции.
- Финальная сборка пяти test targets завершила все 10 шагов, включая link; ранние `build-stage-a-tests*.log` с отсутствующим `cl.exe` были superseded успешным запуском через `vcvars64.bat`.
- `ctest-stage-a.log`: 5/5 PASS, 180.34 s:
  - `q36_metadata_test` — PASS;
  - `iq_multi_parity` — PASS;
  - `gemm_w16_parity` — PASS;
  - `native_grouped_parity` — PASS;
  - `prefill_fused_q36_test` — PASS.

## Независимый пересчёт runtime evidence

### Fast 32k

- 3 baseline + 3 candidate, 6/6 valid, rc=0, finishReason=`length`, completionTokens=32.
- Content SHA у всех шести: `60a3efbf594d9fb272555ecc57a9a9cf85bd6aa0e47eb835dec265b8432653e3`.
- Answer SHA у всех шести: `7176c3a2541baf6ec4bca333e6112e3de3da3037493b31f385845bd0cdc42ec0`.
- Baseline medians: pp 1468.0, tg 21.7.
- Candidate medians: pp 1469.3, tg 22.8.
- Delta: pp `+0.08855585831062385%`, tg `+5.069124423963145%`.
- Summary пересчитан из `fast-32k-2026-11-29/ledger.jsonl`; значения совпали.

Ограничение: fast 32k использует `STRATA_Q36_ROUTE_SELECTOR=default` на обеих сторонах. Поэтому это общий smoke, а не route-specific proof изменённого fused path. Изменённый путь покрыт `prefill_fused_q36_test` и full runs ниже с candidate=`fused`.

### 160k/512 AB

- 2/2 valid, rc=0, finishReason=`length`, completionTokens=512.
- Baseline route=`default`, candidate route=`fused`, trace=0.
- Content SHA обеих сторон: `aa623c6ccf39c4b153e45923d7f9a6114ef4ab34ea0fcf95f3134a4036b64df5`.
- Answer SHA обеих сторон: `28328411d8c942be47251b722bdcd234368be9b1786ec0fc592140541591aa4e`.
- pp 908.8 → 931.6, delta `+2.508802816901423%`.
- tg 16.3 → 16.2, delta `−0.613496932515345%`.
- Peak VRAM 6991/6990 MiB; min RAM 0.30/0.30 GiB.
- Severe regression отсутствует.

### 200k/512 AB

- 2/2 valid, rc=0, finishReason=`length`, completionTokens=512.
- Baseline route=`default`, candidate route=`fused`, trace=0.
- Content SHA обеих сторон: `80da283900013e75ef679585cddda22a3650d526493975add66b9c6b40a24708`.
- Answer SHA обеих сторон: `f1256500ab3b268701490abe4268ac5fee8b51b5eb3133422bee02e5f810f4c0`.
- pp 748.2 → 763.5, delta `+2.044907778668792%`.
- tg 12.9 → 12.9, delta `0%`.
- Peak VRAM 6944/6944 MiB; min RAM 0.26/0.25 GiB.
- Severe regression отсутствует.

Для 160k и 200k `summary.json` сохраняет `ok=false` только из-за improvement speed gate +4%; `failure=null`, `answerParity=true`, все runs valid. Для behavior-pure refactor acceptance основан на exact parity и отсутствии severe regression, поэтому speed gate не является блокером.

Actual answer/provenance SHA, content SHA, finishReason и completion tokens проверены по файлам, а не только по summary.

## Workflow snapshot

- `state.json`: gate `G4`, base/branch корректны, `codeAuthor=H`.
- 9/9 зарегистрированных артефактов существуют и совпадают с SHA в state.
- `state.metrics` побайтно по структуре совпадает с `metrics.json`.
- Candidate rows в `metrics.json` совпадают с raw ledgers; full exe identity подтверждена run-файлами.
- `workflow.py validate --task-id ADAPTER-EXTRACTION`: PASS.
- `FULL_RUN_REPORT.md` остаётся шаблоном. На G4 это допустимо; его нужно заполнить до `UPSTREAM_PR_CHECK`.

## C1–C10

| Критерий | Результат | Доказательство |
|---|---|---|
| C1 `code==TASK_IDEA/PLAN` | PASS | Изменены только два разрешённых production-файла; текст перенесён без арифметических изменений. Исходные 32 строки уточнены до 33 с closing brace в `IMPL_PLAN.md:7`. |
| C2 correctness | PASS | CUDA build rc=0, CTest 5/5, fast 6/6 exact, 160k/200k 2/2 exact; answer/content SHA проверены. |
| C3 security | PASS | Нет новых сетевых входов, shell-вызовов, секретов, прав или зависимостей; production delta — только header extraction. |
| C4 fallback/defaults | PASS | Env/defaults, HIP/CUDA ветки, launch geometry и dispatch не изменены; baseline route=`default` сохраняет прежний путь. |
| C5 `DOC_IMPL==code` | PASS | `DOC_IMPL.md:3-7` соответствует новому header, include в прежнем anonymous namespace и сохранённому `i8_parity_init()`. |
| C6 `DOC_IMPL==TASK_IDEA` | PASS | Scope совпадает; уточнение 32→33 строки документировано и не меняет цель. |
| C7 fast protocol >=3x32k | PASS | 3 baseline + 3 candidate, все valid и exact; medians/delta пересчитаны из raw ledger. |
| C8 base valid/re-based | PASS | HEAD равен base `2b74ad1c7`, ветка `task/ADAPTER-EXTRACTION`, production SHA совпадают с approved Stage A. |
| C9 no subagents/delegation recorded | PASS | A/H/N зафиксированы в `participants.json`; события G0→G4 согласованы; N субагентов не запускал и self-approval не делает. |
| C10 no unapproved dependencies | PASS | Не менялись manifests, lockfiles, imports, CI, workflow hooks и внешние сервисы. |

## Итог

`CODE_APPROVED_FINAL` для Stage A: статический contract, CUDA build, targeted CTest и runtime exact-parity/no-severe-regression evidence подтверждены.

Для state machine G5 A должен зарегистрировать технический verdict `CODE_APPROVED`; содержательный N verdict остаётся `CODE_APPROVED_FINAL`. Это требование `workflow.py:validate_review`, не понижение acceptance.

Edits production-кода, commits, tests, build, GPU, merge и push в рамках этого review не выполнялись.
