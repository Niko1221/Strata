# REVIEW_REPORT STREAM-DEPTH-3-4 — #64 pre-archive review

- Дата: 2026-11-30.
- Reviewer: N `9ba7a8a6-9973-4bce-8a66-93acde030932`.
- Worktree: `E:/tmp/workflow-stream-depth`.
- Ветка: `task/STREAM-DEPTH-3-4`.
- База и HEAD: `5bf71e8e627bcf2cf007a89983fe521e6af7f3a0`.
- Workflow gate на входе: `G4`.
- C1..C10: PASS.
- rejection_code: отсутствует.
- verdict: `CODE_APPROVED`.
- Runtime acceptance: `REJECTED`.
- Рекомендация: `ARCHIVED` / `no_change` / `regress`.
- Merge: запрещён.
- Область: независимое ревью реализации и доказательств перед архивацией. Это не одобрение commit, merge, push, release или cleanup.

`CODE_APPROVED` означает отсутствие блокеров реализации в контрольной копии. Он не означает acceptance opt-in depth 3/4: runtime exact parity и performance gates не пройдены, поэтому слияние в production запрещено.

## Идентичность кандидата

SHA кандидата и тестов совпали с H-report и state:

- `engine/src/qwen35/q36_stream_depth.cuh`: `03bfe34a9aad2daf327db4bdebf308fbdb0b7a6b9754f7047813cc1fc070f2b0`.
- `engine/src/qwen35/q36_stream_plan.cuh`: `02fa2f23a1e6decac924121c0f69517d4bffc3e4657ab53bc8607d2008f88bb9`.
- `engine/src/qwen35/q36_stream_ring.cuh`: `e3457743577ab5b2d6bb1840bcdb927035830a71b1ce1dc484d7d905c5c85858`.
- `engine/src/qwen35/q36_engine.cu`: `5989c733a61bc17952e173b6ee936984cfc02c145b0ef8125be3fb6b85387f31`.
- `engine/tests/prefill/q36_stream_depth_test.cpp`: `8b782fbed856d26301f006f73612d13fddc73aefd2381f1321966d79c8d4037b`.
- `engine/tests/prefill/q36_stream_plan_test.cpp`: `2cadae1d49a37e6608359e591585e86cb5ada85d33bf4320af48265e4eb92e3a`.
- `engine/CMakeLists.txt`: `68e2a68cc2baf24f8a674a8747be9fc347d59b7849b89080d3e9fd983c74de36`.
- `PATCH.diff`: `f0ea45637bef708e1f9fb14cf6aa3800ad8e5815ec32a5c70ed01f9de58b8592`.

`PATCH.diff` побайтно равен полному diff отслеживаемых и неотслеживаемых файлов и содержит ровно семь заявленных code/test путей. `hybrid_fit.hpp` и его прежний test не изменены. Numstat ядра остаётся `+33/-132`; numstat кода и тестов `+528/-132`.

Workflow snapshot: gate `G4`, base/branch корректны, 12/12 зарегистрированных артефактов существуют и совпадают с SHA. `events.jsonl` содержит согласованный переход `G3 -> G4`; `state.review` остаётся `pending`. `git diff --check` PASS.

## Ревью реализации

- `q36_stream_depth.cuh:16` строго разбирает `STRATA_Q36_STREAM_DEPTH` в диапазоне 1..4; unset/empty дают 2, invalid даёт 2 с diagnostic.
- `q36_stream_depth.cuh:25` сохраняет прежний pool=2 для default и depth=1; depth 3/4 включает кольцо соответствующей глубины; `STRATA_Q36_STAGING_ONE` даёт pool=1.
- `q36_stream_depth.cuh:30` разделяет pool и prefetch: depth=1 остаётся полным pool=2 с prefetch=1.
- `q36_stream_plan.cuh:28` не расширяет старый planner: копирует `HybridIn`, подставляет staging pool и вызывает прежний `hybrid_plan_with`. Порядок fallback — запрошенный pool, затем depth=2, затем staging=0.
- `q36_stream_ring.cuh:34` сохраняет copy order и lifetime guards: `ev_used` перед повторным kick, `ev_copy` перед take, `ev_mread` перед перезаписью pinned host buffer; reader threads join-ятся перед перезаписью и в деструкторе.
- `q36_stream_ring.cuh:98` не выполняет streaming операции при `graph_mode`; core дополнительно выбирает eager hybrid rows в graph path.
- `q36_stream_ring.cuh:141` освобождает частично выделенные extras и безопасно снижает depth до 2 при отказе дополнительного staging/event/pinned-host allocation.
- `q36_engine.cu:4558` читает env один раз, `q36_engine.cu:4567` строит plan, `q36_engine.cu:4573` назначает effective pool/prefetch, `q36_engine.cu:4698` вызывает allocation adapter.
- Host-only tests покрывают parse, pool/prefetch, ring index, kick schedule, warm count, depth=1, staging-one, planner equivalence и fallback 4 -> 2 -> 0.

Блокеры реализации не найдены. Особенно важно: controlled probes подтверждают корректность ring schedule/lifetime при фиксированном placement, поэтому runtime parity failure нельзя объявлять дефектом кольца.

## Build / CTest

- Candidate build: `buildRc=0`; exe `F:/tmp/workflow-stream-depth-build/strata-q36.exe`, SHA-256 `84c98c2db0bcd1be2b5178cc7258c8581f428cb2e0e6ab453ac77c958bc4b707`.
- Общий script `rc=7` вызван только hygiene gate `dirty worktree`; компиляция и linking успешны.
- Targeted CTest: 14/14 PASS, 197.56 s.
- Baseline exe: `F:/tmp/workflow-divergence-trace-build/strata-q36.exe`, SHA-256 `d95e189dd0f755d5eadd3264d3d60cb212106911a766882b4b192777a25f28a9`.

## Независимый пересчёт сырых доказательств

Проверены 22 raw runs: 9 fast depth runs, 2 default-off runs, 2 full 160k runs, 2 full 200k runs, 9 fixed-13 runs и 2 fixed-8 runs. Для каждого run проверены наличие answer/provenance/console/engine log/resources, их SHA, exe path/SHA, `rc=0`, `error=null`, `finishReason=length`, completion tokens, requested/actual stream depth. Расхождений нет.

| Bundle | Runs | Независимый результат |
|---|---:|---|
| default-off 32k | 2/2 | main/candidate exact content+answer parity, actual depth 2/2 |
| fast 32k depth 2/3/4 | 9/9 | depth 2 и 3: один SHA `60a3efbf…`; depth 4: другой SHA `6e8e364d…` во всех 3/3 |
| full 160k depth 3 | 2/2 | exact parity FAIL; pp +0.077143%; tg -5.521472% |
| full 200k depth 3 | 2/2 | exact parity FAIL; pp -0.053483%; tg -1.550388% |
| fixed 13 slots, 32k | 9/9 | depth 2/3/4 дают одинаковый content SHA в 3/3 на глубину |
| fixed 8 slots, 160k | 2/2 | depth 2/3 дают одинаковый content SHA; actual depth 2/3 подтверждён |

Summary SHA:

- `acceptance-fast-depth-dirs/summary.json`: `f1cfde2e114a4a00bb86885e66f3d9aacad96a5f28930b3676aefe5e2cfa8482`.
- `acceptance-fast-depth-dirs/default-off/summary.json`: `5270de7dce0d3c146dd220f38e76dabb4c9f013146edc738d159f6622dbc8ff3`.
- `full-depth3/summary.json`: `c4f53062dcb8237633f46d20c2d420c15271e9e5778cc4e1594e038bcca5fb8c`.
- `full-depth3-200k/summary.json`: `1d3561bd88f70274dc45b74f4fb08ad15bc16f3e22e0d05db47c21a67244face`.
- `fixed-slots-13-probe-3/summary.json`: `d5dc31286b1737c702edb3a672e261bb633c884f3b73da6e4e015db1c4b280dd`.
- `fixed-slots-8-160k-probe/summary.json`: `1aaa9125d3869040136992222a681b60ec211b7d7fdf092af424d2b909a13b04`.

Медианы и content sets пересчитаны из rows и совпали с summary. Full 160k bundle является fail-fast partial: 2 из 8 запланированных runs, остановлен после первого parity failure. Это достаточное отрицательное доказательство для архивации, но не полная acceptance matrix. Depth 4 не допущен к full после fast parity failure.

## Placement confound

Raw engine logs подтверждают, что увеличение staging pool уменьшает число VRAM slots и меняет CPU/GPU expert path:

- 32k: depth 2/3/4 — 26/19/13 slots, staging 0.80/1.20/1.59 GiB.
- 160k: baseline depth 2 — 9 slots и 0.80 GiB; candidate depth 3 — 2 slots и 1.20 GiB.
- 200k: baseline depth 2 — 3 slots и 0.80 GiB; candidate depth 3 — 0 slots и 1.20 GiB.

Поэтому auto-depth сравнение не изолирует ring effect. Фиксированные slots устраняют этот confound и дают exact parity, что подтверждает диагноз A.

## Runtime verdict

- Depth 4 уже на fast 32k нарушает exact parity 3/3.
- Depth 3 нарушает exact parity на 160k и 200k.
- На 160k pp +0.0771% и tg -5.5215%; на 200k pp -0.0535% и tg -1.5504%. Требуемый end-to-end выигрыш не получен.
- Controlled fixed-slot probes проходят, поэтому корректность ring adapter подтверждена, но acceptance feature — нет.

Рекомендую `ARCHIVED` / `no_change` / `regress`: сохранить task-ветку как checkpoint, не мержить в main и не выполнять cleanup raw evidence. Повторная попытка требует отдельного дизайна, сохраняющего placement/answer parity.

## C1–C10

| Критерий | Результат | Доказательство |
|---|---|---|
| C1 `code==TASK_IDEA/PLAN` | PASS | Scope depth 1/2/3/4, fallback, graph safety и минимальный core residue соответствуют TASK_IDEA/IMPL_PLAN. |
| C2 correctness | PASS | Build rc=0, CTest 14/14, host tests и fixed-slot runtime probes подтверждают code correctness. Feature acceptance отдельно FAIL по parity/performance. |
| C3 security | PASS | Новых внешних входов, секретов, shell-вызовов, прав или сетевых зависимостей нет; env разбирается строго. |
| C4 fallback/defaults | PASS | Default-off exact parity 2/2; planner fallback 4 -> 2 -> 0 и allocation fallback покрыты кодом/tests. |
| C5 `DOC_IMPL==code` | PASS | DOC_IMPL соответствует headers, core call sites, lifetime и graph guards. |
| C6 `DOC_IMPL==TASK_IDEA` | PASS | Реализация сохраняет opt-in scope, default=2, depth=1 diagnostic и exclusions. |
| C7 evidence protocol | PASS | Raw runs, SHA, exe/config/log/answer identity, medians и parity пересчитаны. Partial/fail-fast bundles явно названы; для отрицательного archival verdict доказательств достаточно. |
| C8 base valid/re-based | PASS | HEAD равен base `5bf71e8e6`; branch корректна; baseline/candidate exe identity разделены и проверены. |
| C9 no subagents/delegation recorded | PASS | `participants.json` фиксирует A/H/N; N субагентов не запускал и self-approval не делает. |
| C10 no unapproved dependencies | PASS | Manifests, lockfiles, imports, CI и внешние сервисы не менялись. |

## Итог

Blockers отсутствуют. Выдан `CODE_APPROVED` только для code checkpoint #64. Рекомендация — `ARCHIVED` / `no_change` / `regress`; merge запрещён из-за runtime exact parity и отсутствия требуемого performance gain.

Production edits, commits, tests, build, GPU, merge, push и cleanup в рамках этого review не выполнялись. Изменён только этот `REVIEW_REPORT.md`.
