# REVIEW_REPORT ADAPTIVE-EXPERT-REBALANCE — #65 final runtime verdict

- Дата: 2026-11-30.
- Reviewer: N `9ba7a8a6-9973-4bce-8a66-93acde030932`.
- Worktree: `E:/tmp/workflow-adaptive-rebalance`.
- Ветка: `task/ADAPTIVE-EXPERT-REBALANCE`.
- База: `4be1261acaf7dae1734c4c90f0036f04db7d01ab`.
- Предыдущий fix HEAD: `3cc3f72a350e1518c0132f942525af8cc5eb346e`.
- Prompt-cap follow-up: незакоммиченный diff поверх `3cc3f72a3`.
- Runtime exe SHA-256: `dcb21af82f096d52d0571317d9a66b248e60fe07f239c29908e9667f7bda7ad2`.
- Workflow gate на входе: `G4`.
- C1..C10 code review: PASS.
- verdict: `CODE_APPROVED` — только code follow-up.
- runtime_verdict: `REJECTED`.
- rejection_code: `RUNTIME_EXACT_PARITY_FAIL`.
- Рекомендация: `ARCHIVED` / `no_change` / `regress`.
- Merge production: запрещён.
- Scope: финальный независимый runtime verdict. Tests, build, GPU, commits, production/workflow state и cleanup не выполнялись и не одобряются.

Code approval не означает runtime acceptance. Apply-режим отклонён по exact parity; task-ветка сохраняется как checkpoint, production main не меняется.

## Build / tests / identity

- Production build `rc=0`.
- Exe SHA `dcb21af82f096d52d0571317d9a66b248e60fe07f239c29908e9667f7bda7ad2`.
- CTest 13/13 PASS, 201.13 s.
- Marker gate 29/29, commits 16/16.
- Static-proof 46/46 PASS.
- Marker JSON SHA-256 `deb47fb3c058e220c3c68e03cf4f311d3ff079e218c19513789340845066e187`; build/CTest log SHA совпали с build summary.
- `PATCH.diff` SHA `47a96cd3c634d32606394d5c939bfaf02887c6cd02c2e1ff22aadd004321c850`.

## Новый 160k apply после prompt-cap fix

Bundle: `glm/2026-11-30_session/adaptive-rebalance/acceptance-b1/full-apply-prompt-cap/`.

- Summary SHA-256: `714bd055705c43245afd2b506a12e24b1737c5eba94c6930209d6f58309103ad`.
- Ledger SHA-256: `9e661eebe1cd213b6d703d3be9eec917fd03b1456f8ef88d5d957b5afd889429`.
- Runs: 2/2 valid, `rc=0`, `finishReason=length`, completionTokens=512.
- Baseline pp 906.7 / tg 15.9.
- Candidate pp 907.0 / tg 15.8.
- Delta pp +0.033087%, tg -0.628931%.
- Exact parity: FAIL.
- Baseline content SHA: `aa623c6ccf39c4b153e45923d7f9a6114ef4ab34ea0fcf95f3134a4036b64df5`.
- Candidate content SHA: `883a231deceb153fe4311dc431ab9aefa05a28fecc5436e40db41424b4e09eec`.
- Первое различие: индекс 201 при нулевом счёте, то есть 202-й символ при однобазовом счёте. Длины ответов 1556 и 1581 символов.

Answer/provenance/exe SHA, наличие console/engine log/resources и validity полей независимо пересчитаны; расхождений нет.

## Фактическая работа policy

Raw engine log подтверждает:

- Prompt decisions печатают `apply_cap=2048`.
- Фактический prompt rebalance выполнил 340 swaps и 568238080 H2D bytes.
- Decode сначала использовал cadence 64 / cap 8 четыре раза, затем cadence 32 / cap 16 семь раз.
- Decode выполнил 144 swaps.
- Всего: 14 candidate rebalances, 14 executed, 484 swaps, 808945664 H2D bytes.
- Лимит 16 decisions не достигнут; truncation marker отсутствует.

Prompt-cap mismatch был частично исправлен: первое расхождение сместилось с индекса 59 на 201. Однако decode adaptive placement по-прежнему меняет численный путь и ответ, поэтому hard parity gate не пройден.

Скоростного выигрыша нет: pp +0.0331%, tg -0.6289%. Даже без parity fail это не удовлетворяет target 5% / minimum 4%.

## Placement control

Предыдущий fixed-slots control на exe `137ea473d…`:

- 160k AB exact parity PASS.
- 0 swaps, 0 H2D bytes.
- Fixed-slots content SHA `7ead0a1cf0d687a8bb58eda6389826ffc0ea4ad232f4f0478224c29715f1a4cb` отличается от normal baseline `aa623c6c…`.
- Normal baseline vs fixed-slots: первое различие на позиции 181.
- Normal baseline vs apply до prompt-cap fix: первое различие на позиции 59.

Вывод: pure policy без реальных swaps semantics-preserving, но placement меняет численный результат. Apply fail вызван реальными swaps/placement, а не ошибкой pure policy или diagnostics.

Full default-off main/candidate 160k/200k AB/BA ранее дал 8/8 exact parity без регрессии; новый baseline в 160k apply bundle также совпал с normal baseline SHA. Default-off contract остаётся валидным.

## Shadow scope

Shadow diagnostic остаётся полезным: он считает decisions/planned swaps/H2D и не меняет placement. Но принятие shadow diagnostic в main — отдельный scope и отдельное решение пользователя. Текущий apply acceptance не разрешает включить shadow в production и не разрешает merge всей task-ветки.

Если shadow нужен, требуется отдельная задача/ветка, где apply path исключён или по умолчанию отключён, с собственными C1–C10 и runtime evidence.

## C1–C10 code review

Code follow-up остаётся `CODE_APPROVED`: prompt cap/frequency сохранены, decode schedule не сломан, shadow no-apply, diagnostics разделяют policy `cap` и фактический `apply_cap`, scheduler test покрывает prompt 2048 и decode cap, core diff минимален, новых зависимостей нет.

Runtime acceptance отклонён отдельно по `RUNTIME_EXACT_PARITY_FAIL`.

## Итог

`ARCHIVED` / `no_change` / `regress`.

Причины:

1. Apply 160k после prompt-cap fix сохраняет exact parity FAIL.
2. Decode adaptive swaps меняют placement и численный результат.
3. Требуемый speed gain отсутствует.
4. Fixed-slots control подтверждает, что placement влияет на output, а pure policy без swaps semantics-preserving.

Merge production запрещён. Raw evidence и task-ветка сохраняются как checkpoint; cleanup не одобрен. Shadow diagnostic может быть рассмотрен только отдельным scope.

Изменён только этот `REVIEW_REPORT.md`.
