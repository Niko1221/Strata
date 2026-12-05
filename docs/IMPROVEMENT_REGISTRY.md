# Реестр улучшений Strata

Обновляется главной сессией в том же ходе, где получен результат. Статусы: `planned`, `analysis`, `candidate`, `blocked`, `defer`, `pr-open`, `done`, `not-relevant`.

| ID | Улучшение | Решение | Статус | Owner | Evidence / PR | Next action / блокер |
|---|---|---|---|---|---|---|
| TOOLS-MERGE | upstream merge gate/lifecycle/owner guard | ours, internal | fork-only | b8bd12b8 / main | unit 16/16; selftest 42/42; edge/leakcheck clean; PR #6950 закрыт по решению заказчика | не публиковать повторно |
| TOOLS-MERGE-DOCS | RU+EN MD-отчёты по upstream-изменениям и решениям | ours, internal | done | main | `document`; unit 16/16; selftest 42/42; реальный отчёт 291 commits/697 files/18 decisions/4 conflicts/4 adaptations | включать generated MD в candidate отдельным commit |
| WORKFLOW-V3 | state-machine A/H/N, hooks, metrics и canary | ours, internal | done | main | unit 6/6; hook selftest 7/7; CANARY-001 CLEANUP/ARCHIVED/no_change; архив `301eda3ba` на GitHub | поддерживать guard/state; launch #18 отдельно |
| LAUNCH-OWN-SIZE | launch для GGUF с нестандартным именем | delta | done | main | `ba9ae196e`; health/API/connect/logs/stop OK | monitor 404 — отдельный блокер |
| REFACTOR-SRP | широкий рефакторинг engine/ownership | idea only | not-in-scope | main | `docs/plans/2026-11-24-upstream-safe-refactor.md` | только документ, без candidate/main |
| EXPERT-TYPES | полный routed-expert контракт 10/11/18/21 | delta к upstream | done | main / 3568a3e2 / b8bd12b8 | `a8ebf5d59`; patch SHA `017d5621`; CUDA/non-Q6K rc=0; CTest 5/5; grouped/MMVQ PASS; hygiene rc=0; markers 29/29 | HIP not-run с waiver только для этого patch; отдельная приёмка при появлении toolchain |
| UPSTREAM-MERGE | fork sync с upstream `d46f5f2` | matrix ours/upstream/delta/hybrid | done | helper b8bd12b8 / аналитик 3568a3e2 / main | `cc195b909`; merge-base `923e2df4d`; main ahead upstream `253/0`; analyst APPROVE; main gate pass; push rc=0; RU+EN MD и warning-code fix приняты | поддерживать refs и generated reports |
| UPSTREAM-MERGE-2AF30CCA | fork sync с upstream `2af30cca` | upstream | done | A/H/N | `36e044b045bf18e35e3089a9527fc9c86c57ee88`; merge-base `d46f5f2`; N CODE_APPROVED; static 21/21; markers 29/29; quality/MTP2/resources PASS | 200k order-adjusted tg -1.58% — warning, обратная пара +0.54%; HIP not-run |
| UPSTREAM-MERGE-4560D0379 | fork sync с upstream v0.2.23 `4560d0379` | matrix ours/upstream | done | A/H/N | accepted candidate/main `c54211739bf8998c0c1d5730494f78a0b77c7b7a`; N APPROVED; schema/gate PASS; markers 29/29; runtime/quality/MTP2/copy_session/fallback exact parity; push origin/main rc=0 | performance descriptive; HIP/SYCL/Metal/CPU и full sanitizer not-run |
| Q35-MANUAL-FUSED | manual fused prompt experts с exact parity для IQ4_XS GU/down | ours | done | A/H/N | candidate `84e25d0f1`; 200k first pp +2.2449%/tg +6.3830%; clean 200k repeat pp +2.1658%/tg −2.4000%; 160k pp +2.5336%, BA outlier не воспроизведён; exact parity 200k/160k; N `MERGE_READY_CLEAN_REPEAT` | speed gate +4% FAIL; пользовательское исключение отдельно; push не выполнялся |
| Q35-ADAPT-REBALANCE | adaptive expert-slot rebalance/prefetch по L/U | idea only | planned | main | docs/architecture/qwen35-core/improvements.md #1; план wolf: #65 — единственная незакрытая из пяти | отдельный TASK_IDEA; ожидаемый эффект +3–8% tg, не замер |
| Q35-ADAPT-SUPER | adaptive super-chunk по ctx/VRAM/slots | idea only | no_change | main | docs/architecture/qwen35-core/improvements.md #2; план wolf #6: 160k N16 +4,58% pp/−22,94% tg, 200k N16 +3,85%/−7,59% tg, другой ответ | auto-policy не реализуется; вне очереди, повторное открытие — только новым TASK_IDEA |
| Q35-STREAM-DEPTH | stream depth 2→3/4 с lifetime guards | idea only | archived | main | #64 (30.11): A/B depth=2/3/4 и fixed-slot probes; ring adapter корректен, auto-depth 3/4 нарушает exact parity, pp/tg выигрыша нет; production-код не влит | не production; повторно не открывать без нового замера |
| Q35-MMQ-METADATA | device-side MMQ route metadata без D2H | idea only | not-relevant | main | docs/architecture/qwen35-core/improvements.md #4; H package сохранён | исключён порогом 5%: верхний диапазон +1–3% pp; code/build/GPU не запускались |
| Q35-CPU-HANDOFF | event-driven CPU MoE handoff | idea only | not-relevant | main | docs/architecture/qwen35-core/improvements.md #5 | исключён порогом 5%: верхний диапазон +1–4% tg |
| INTEGRATION-COMBO | default/FA/FDEC/both snapshot | ours | done-snapshot | main / 3568a3e2 | 8/8 rc=0; raw audit 8/8; quality 16/22 + needle PASS; MTP2 answer Принято; eager/copy equal=True | no-regression без repeats не заявлен; HIP not-run; FA optional, FDEC/both не рекомендованы |
| FA-v2 | q36 FA v2 16x32 | ours | combo-reviewed | main / 3568a3e2 | combo 160k pp 579,1/tg 13,7; 200k pp 381,9/tg 11,0; review APPROVE optional snapshot | не default; upstream follow-up только по явному решению |
| FA-PROF-V | слот V в FA_PROF | delta к FA-v2 | not-standalone | main | `FA_PHASE(2)`, пять фаз | включить в FA candidate |
| FDEC-Q8 | decode MMA для upstream INT8 layout | delta | combo-regression | main / 3568a3e2 | combo MTP0/q4_0/graph: 160k tg 12,4 vs 13,2; 200k tg 9,8 vs 10,8; review не рекомендует FDEC/both | не заявлять улучшение в этой конфигурации; не default |
| FDEC-Q4 | decode MMA для rotated Q4 | defer | experiment-only | 3568a3e2 / main | наш q4 KL идентичен без FDEC; upstream Hadamard; KV_Q4 FDEC — отдельный пункт, принят `8e2f2af94` (in main) | experimentRef, Hadamard Q/inverse V, quality; в очередь не входит |
| FDEC-VERDICT | armed/no-route строка | delta к FDEC-Q8 | not-standalone | main | `e31f451b8` на форке | включить в FDEC q8 PR |
| FDEC-GOLDEN-Q8 | golden распаковки q8 | hybrid/часть FDEC-Q8 | analysis | main | golden снят `0c21904e7` (12288 проверок q8/q4); сам FDEC-Q8 по combo — `combo-regression` | нужен только при возобновлении FDEC-Q8 PR; иначе не входит в очередь |
| STAGING-ONE | один staging-буфер | delta | pr-open | main | #6902, CI success | ждать review, не дублировать |
| DOWN-SUB8 | opt-out 8-lane down | delta | pr-open | main | #6898, CI success | ждать review, не дублировать |
| Q4.5 | kit sync/ctx=max | not-relevant | done | main | tracked `packaging/kit` пуст; `ctx=max` только в docs-коммитах | отметить в основном плане; новый reproducer — отдельный дефект |
| Q5.5 | connect/logs/monitor/stop | ours | done | main | launch/connect/logs/stop OK; `ci-portable-verdict.md`; прямые monitor endpoints 404 — отдельный блокер | installer/source — отдельный QUICKSTART |
| QUICKSTART | три пути 1-click | ours | done | main | installer/source OK; Portable wrapper/inner/engine SHA; functional API/connect/logs/monitor/stop OK; HDD 200k 376,7/11,0, 160k 560,6/13,7 | HDD числа абсолютные, не SSD claim; models remain on D: |
| Q7 | Swift Qwen3.8 32k | ours/existing knobs | blocked | main / 3568a3e2 | A auto 9,8; B8192 18,2; B LM32768 ~63,3 tok/s, затем 503; C20 exit 2 без static expert-profile; build `exp/q7-native-spec0` | unblock: Swift profile + диагностика 503 + повтор C20; quality/C24/D/E not-run |

## Upstream publication protocol

- Issue/PR text is English; internal discussion and reports are Russian.
- Before drafting: read `.github/CONTRIBUTING.md`, `.github/pull_request_template.md`, `AGENTS.md` and applicable target-repo policies.
- Search open and closed issues/PRs for duplicates; use the required area prefix and one problem per PR.
- Validation is split into Passed / Failed / Not run; new behavior is opt-in and the default remains byte-identical.
- Build every touched backend and make no unverified claim. Re-snapshot refs and anchors against the current upstream SHA before posting.

## Upstream snapshot

- 2026-11-28 merge `4560d03793482ef367294cfbd86a4df8d5679e72` (v0.2.23) выполнен: main `c54211739bf8998c0c1d5730494f78a0b77c7b7a`, merge-base `2af30ccaa0729177c4725ee2073f72bf550e2f86`; qwen35 diff пуст; N `APPROVED_UPSTREAM_4560D0379_CANDIDATE`; schema/gate PASS; push origin/main rc=0.
- Runtime: 32k/160k/200k AB/BA exact parity; repeat 3+3 pp-сигнал не повторён; MTP2, quality 16/22, copy_session и cuBLAS fallback exact parity. Performance descriptive, speed progress не заявляется.
- Backup tag: `upstream-0.2.23-premerge-2026-11-28` на `34bd46b86641d4fe34b3ab523e31b816718347e1`.
- Generated RU+EN report: `docs/upstream-merges/4560d0379348-c54211739bf8-2026-11-28.*.md`.
- 2026-11-25 merge `2af30ccaa0729177c4725ee2073f72bf550e2f86` выполнен: main `36e044b045bf18e35e3089a9527fc9c86c57ee88`, merge-base `d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`; qwen35 diff пуст.
- Performance: 160k Δpp/Δtg -0.22%/-0.91%; 200k order-adjusted Δpp/Δtg +0.02%/-1.58%, raw median tg -2.24%, обратная пара +0.54%; регрессия не подтверждена.

- 2026-11-25 merge выполнен: upstream `d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`, merge-base `923e2df4d`, main `cc195b909a1a6878a2a44bf9cabb1462e3d55d6a`; main ahead/behind к upstream `253/0`; push main и candidate-ветки rc=0.
- Refs и состояние дерева зафиксированы в `glm/2026-11-24_session/final-upstream-snapshot-2026-11-24.log`.
- Read-only supersession review `final-upstream-supersession-review-2026-11-24.md`: новый upstream не заменяет пакет целиком; перед merge нужен re-anchor анализ и повторная сборка/GPU-приёмка.
