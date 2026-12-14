# Workflow v3

Регламент для участниц A/H/N без субагентов и self-approval. Инструмент: `tools/workflow/workflow.py`.

## Роли

- A — главная/архитектор/интегратор: TASK_IDEA, диаграмма идеи, прогоны, коммиты, push, merge и очистка.
- H — helper: IMPL_PLAN, PATCH, DOC_IMPL и диаграмма алгоритма кода в отдельной task-ветке.
- N — аналитик: read-only REVIEW_REPORT по C1–C10, включая соответствие диаграмм спецификациям.

Текущие session id хранятся в `participants.json`. Cutover выполнен: guard использует новый реестр A/H/N, полномочия старого reviewer отозваны.

## Внутренние stage одного пункта

- Один пункт плана выполняется в одном task-worktree и одной task-ветке.
- Внутренние stage не создают отдельные plan items, worktree и повторные merge/cleanup циклы.
- Каждый stage проходит свой evidence/N review и фиксируется промежуточным commit A в том же рабочем дереве.
- `main` не двигается до приёмки всего пункта; после финального acceptance выполняется один merge и один post-item cleanup.
- Разные policy-решения, а не внутренние implementation slices, оформляются отдельными tasks.

Пример: #67 Stage A/B/C — одна задача и одна ветка; Stage C начинается от промежуточного Stage B commit без пересоздания дерева.

## Новые файлы после #67

- После #67 substantive logic новых улучшений по возможности размещается в новых файлах или узких адаптерах.
- Существующее ядро редактируется минимально: подключение новых файлов, необходимые поля состояния и вызовы адаптеров.
- Перед G3 и PR A проверяет core diff; если алгоритм, fallback или scheduling остались в ядре без явной необходимости, пакет возвращается H на перенос.
- Это архитектурное правило, а не permission/hook; настройки сеансов его не заменяют.

## Команды

```text
python tools/workflow/workflow.py init --task-id TASK-001 --base-sha HEAD --branch task/TASK-001
python tools/workflow/workflow.py status --task-id TASK-001
python tools/workflow/workflow.py record --task-id TASK-001 --name TASK_IDEA --path docs/workflow/tasks/TASK-001/TASK_IDEA.md --author A
python tools/workflow/workflow.py diagram --task-id TASK-001 --kind idea --spec docs/workflow/tasks/TASK-001/idea.json --out docs/workflow/tasks/TASK-001/idea-flow.mmd --author A
python tools/workflow/workflow.py diagram --task-id TASK-001 --kind algorithm --spec docs/workflow/tasks/TASK-001/algorithm.json --out docs/workflow/tasks/TASK-001/algorithm-flow.mmd --author H
python tools/workflow/workflow.py metrics --task-id TASK-001 --file docs/workflow/tasks/TASK-001/metrics.json
python tools/workflow/workflow.py review --task-id TASK-001 --verdict CODE_APPROVED --report docs/workflow/tasks/TASK-001/REVIEW_REPORT.md
python tools/workflow/workflow.py record --task-id TASK-001 --name CLEANUP_REPORT --path docs/workflow/tasks/TASK-001/CLEANUP_REPORT.json --author A --status PASS
python tools/workflow/workflow.py transition --task-id TASK-001 --to G1
python tools/workflow/workflow.py validate --task-id TASK-001
```

`init` создаёт полный набор MD-шаблонов, `idea.json`, `algorithm.json`, `metrics.template.json` и `CLEANUP_REPORT.json`. Артефакты регистрируются с SHA-256; изменение файла после регистрации блокирует validate.

## Гейты

| Gate | Обязательно |
|---|---|
| G0 | baseline и task созданы |
| G1 | TASK_IDEA, IDEA и IDEA_DIAGRAM от A |
| G2 | IMPL_PLAN от H |
| G3 | PATCH, DOC_IMPL, ALGORITHM и ALGORITHM_DIAGRAM от H |
| G4 | fast 32k ≥3 и FAST_RUN_REPORT |
| G5 | REVIEW_REPORT от N, C1–C10 true, CODE_APPROVED |
| UPSTREAM_PR_CHECK | full 160k/200k, progress на обоих, INTEGRATION_REPORT approved |
| MERGED | UPSTREAM_PR_CHECK pass |
| ARCHIVED | no_change/regress/critical_risk на любом full-окне |
| CLEANUP | CLEANUP_REPORT от A после приёмки всего пункта, bundle/ZIP проверены, локальные ветки/worktree очищены |

Пропуск gate, self-approval, неверный author, отсутствующий artifact, чужой baseline window/profile и одновременная запись блокируются.

## Git guard

Hook использует strict allowlist, а не denylist мутаций. Conservative shell tokenizer проверяет каждый simple command segment: dynamic executable, собранный через quotes/escaping/variables/command substitution/glob/braces, wrapper positions и compound commands блокируются fail-closed до раннего `return $null`. Разрешается только literal executable token `git`/`git.exe`, включая absolute path с forward slashes, и literal `-C <repo>` перед subcommand. Backslash в Git invocation запрещён, поэтому escaped forms вроде `\git` возвращают `Invalid` до role/gate проверок. Прочие `-c`, aliases, неизвестные subcommands/options и несколько целей запрещены.

Read-only allowlist требует точный global prefix `--no-pager --no-optional-locks -c core.fsmonitor=false`. Для `diff`, `log` и `show` дополнительно обязательны `--no-ext-diff --no-textconv`. Read-only forms не читают worktree content: `status` запрещён, `diff` разрешён только как `--cached [-- <literal_path>]` или `<ref> <ref> [-- <literal_path>]`, поэтому clean/LFS filters не запускаются. `log`/`show` читают commit/tree. Остальные safe inventory forms — `branch -vv`/`--show-current`, `worktree list [--porcelain]`, `rev-parse`, `merge-base`, `for-each-ref` и `symbolic-ref --short HEAD`.

Build/test detection переиспользует `Read-ShellTokens`: нормализуется executable leaf в каждом simple command segment с учётом assignments, wrappers и absolute/relative paths. Любой Python invocation (`python`, `python2`, `python3`, `python3.x`, `pythonw`, `py`, `pyw`, `pyw2`, `pyw3`, `pyw3.x`, включая `.exe`) классифицируется как A-only build/test boundary независимо от аргументов, поэтому `-m unittest`/`doctest`/`nose` и `-c` runners не обходят guard. Escaped/quoted/dynamic executable формы также блокируются fail-closed. Detection для `pytest`, `ninja`, `ctest`, `cmake --build` и `build_strata_nommq` сохранён.

A-only setup — только `worktree add <literal_path> <literal_branch>` при наличии task state. Commit разрешён только A на `UPSTREAM_PR_CHECK` в формах `-m`, `-F`/`--file`; push и merge — только A на `MERGED`, без force/amend/no-verify и произвольных options. Остальные mutating subcommands блокируются.

## CLEANUP

Переход `MERGED -> CLEANUP` или `ARCHIVED -> CLEANUP` выполняет A после локальной очистки. `CLEANUP_REPORT.json` регистрируется как artifact с `status=PASS` и содержит:

- `before`/`after` inventory веток и worktree;
- `deletedBranches` и `removedWorktrees`;
- `keptBranches`, обязательно включающий `main` и текущую task branch;
- `toolsDocsOnly` — список сохраняемых tools/docs-only путей;
- `bundleVerify=PASS` и `zipCrc=PASS`; вместо ZIP CRC допускается пустой `dirtyWorktrees`;
- `remoteMutated=false` и `postState.branches` без удалённых веток.

Перед удалением A проверяет сохранённый bundle и CRC ZIP-архива только для dirty temporary worktree; это не архив ветки или логов. Очистка только локальная: remote-ветки, remote worktree и shared state не меняются. `main`, текущая task branch и перечисленные tools/docs exceptions сохраняются. Hook разрешает A только `git branch -D` и `git worktree remove` на `MERGED`/`ARCHIVED`; H/N/foreign блокируются.

## Архивация веток и удаление логов

- «Архивация ветки» означает close/archive/mark merged на GitHub, а не создание ZIP.
- Перед закрытием или архивацией ветки A фиксирует в отчёте/PR: какая ветка, какое решение (merged/rejected/superseded/no_change) и почему, со ссылкой на evidence, PR или main commit.
- Ветки, влитые в main, должны быть отмечены на GitHub как merged. Предпочтительный путь — merged PR; локальный ff-only/push сам по себе не считается доказательством GitHub merged badge, поэтому фактическое состояние ветки проверяется после публикации.

Формат объяснения закрытия — как тело коммита:

```text
Ветка и решение:
Что сделано:
Что проверено (build/tests/runtime/evidence):
Каково было ожидание:
Результат: полностью подтвердилось / частично / сверх ожиданий / не подтвердилось / только портит
Почему закрываем:
Ссылки: commit, PR, docs summary
```

- ZIP не используется для архивации веток и raw logs. Для dirty temporary worktree ZIP допускается только как явно выбранный обратимый способ сохранения незакоммиченного состояния.
- Перед добавлением любого raw log в список удаления A обязана подготовить docs coverage manifest: каждый лог → проверенная docs summary с provenance и рабочими ссылками; coverage должен быть PASS.
- Только после docs coverage PASS и отдельного подтверждения списка+размера разрешено удаление originals и post-check. ZIP не заменяет docs coverage.

## Диаграммы

A описывает абстрактную идею в `idea.json` и генерирует `idea-flow.mmd` до G1. H описывает алгоритм реализации в `algorithm.json` и генерирует `algorithm-flow.mmd` до G3. Обе спецификации используют один формат:

```json
{
  "taskId": "TASK-001",
  "title": "Короткое название",
  "nodes": [
    {"id": "start", "label": "Старт", "shape": "start"},
    {"id": "check", "label": "Условие выполнено?", "shape": "decision"},
    {"id": "finish", "label": "Завершение", "shape": "end"}
  ],
  "edges": [
    {"from": "start", "to": "check"},
    {"from": "check", "to": "finish", "label": "да"}
  ]
}
```

`shape`: `start`, `end`, `decision` или `process`. Команда `diagram` проверяет уникальность узлов, ссылки рёбер, лимиты и роль автора, затем детерминированно записывает Mermaid `flowchart TD` и регистрирует оба артефакта с SHA-256. `validate` заново строит ожидаемый текст и блокирует ручную правку диаграммы в обход спецификации. Генерация и повторная регистрация через `record` разрешены только для файлов в каталоге текущей задачи с расширениями `.json` и `.mmd`. Внешний Mermaid-рендерер не требуется.

## Метрики

Fast run — 32k, минимум три прогона. Full run — 160k и 200k отдельно, по одному прогону. Нельзя сравнивать разные окна или профили.

Merge разрешён только при `progress` на 160k И 200k. `no_change` архивируется. Регресс 32k при progress full является флагом для анализа, а не автоматическим approve.

Raw-логи хранятся в `glm/YYYY-MM-DD_session`; в docs попадают проверенные сводки. Перед удалением raw log обязателен docs coverage manifest с provenance и проверенными ссылками; ZIP не используется.

## Qoder

A/H/N — отдельные сеансы в одном workspace. H работает в task-worktree, N читает candidate read-only, A применяет approved diff в main.

Qoder блокирует forwarding делегированной задачи, поэтому маршрут такой: A→H, H→A, A→N, N→A. Перед отправкой A проверяет target через `read_chat_session` и `wait_chat_sessions timeoutMs=0`, затем использует `callbackMode=supervise`.

Callback завершения turn — только уведомление, не verdict и не приёмка. A обязан прочитать финальное сообщение H/N, проверить путь/SHA/статус, сохранить результат и отправить ACK в тот же постоянный сеанс. H/N перед завершением возвращают путь, SHA и статус; временные review-чаты запрещены.

`qoder-settings.json` содержит конфигурацию hooks, активированную на cutover. Локальный `.qoder/settings.json` подключён к workflow guard; tracked template остаётся в docs.

## Canary CANARY-001

- Задача: `STRATA_Q36_READ_WINDOWS=2` для KAT IQ4_XS.
- Fast 32k: baseline median 1439.3, candidate 1435.8, delta -0.24%, шум.
- Full 160k: pp 886.7→896.6 (+1.12%), tg 14.8→15.9.
- Full 200k: pp 731.2→735.7 (+0.62%), tg 12.4→12.5.
- N: `CODE_APPROVED`, C1–C10 PASS.
- Итог: оба full pp внутри шумового диапазона 1–1.5%, поэтому `no_change` и `ARCHIVED`; merge не выполнялся.
- Архивная ветка: `task/CANARY-001`, commit `301eda3ba`; локальный worktree и ветка удалены, удалённая ветка сохранена.
