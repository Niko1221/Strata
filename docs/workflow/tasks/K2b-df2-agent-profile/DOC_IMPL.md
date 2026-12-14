# DOC_IMPL K2b-df2-agent-profile

## Что сделано (H, ветка feat/k2b-df2-agent-profile)

1. `terminal/serve/server_parts/draft_conf_learn.py` — файл-политика K2/K2b (чистый Python, ядро движка не менялось):
   - K2 (opt-in `"draft_conf": "auto"`): уверенность драфтера из скользящего accept последних 8 прогонов
     (`draft-accept.json` рядом с cwd): `accept >= 70 % -> 0.35`, `50..70 % -> 0.5`, `< 50 % -> 0.8`;
     ручное `--draft-conf`/число в cfg не переопределяется.
   - K2b (opt-in `"draft_off_when_cached": true`): профиль «cache-heavy» не включает драфтер.
     Условие: `--conversation-cache-mib > 0` и `--prompt-cache-every <= 1024` (по умолчанию 16384 — правило не срабатывает).
     Флаги читаются из `cfg["args"]` (`_flag_int`), т.к. бенч/лаунчер передают их аргументами движка.
2. `terminal/serve/server.py` — вызов политики на общем пути запуска (и в qwen4-ветке) до сборки аргументов:
   при срабатывании правила из аргументов снимаются `--draft*`, ставится `--spec 2`; иначе действует K2-conf.

## Opt-in и поведение по умолчанию

- Без `draft_off_when_cached` сервер ведёт себя как раньше: вызовы K2/K2b ничего не меняют.
- Правило влияет только на стартовые флаги; движок и формат запросов не тронуты.

## Юнит-доказательство (06.12, engine_args)

Вход: args c `--spec 6 --conversation-cache-mib 4096 --prompt-cache-every 512`, `draft_off_when_cached: true`, DF2-пак selq4.
- K2b on : draft: False | spec: ['2']; в логе `[strata] K2b: cache-heavy profile - the drafter stays off (spec 2)`.
- Правило off: draft: True | spec: ['6'].
Коммиты: `9ecb0e1a9` (политика), `69cb1bc33` (чтение флага из args).

Границы правила (юнит, 06.12): cache 4096 + pce 512 → off; cache 4096 без pce (default 16384) → drafter остаётся;
без cache при pce 512 → остаётся; pce 1024 → off, pce 1025 → остаётся; флаг не задан → правило молчит.

## Обоснование порога 1024 / 4096

Замер S2-профиля (cache 4096 + prompt-cache 512/tail): агентный сценарий 61,7 с без DF2 против 74,2 с с DF2;
в сетке Abiray 95,6 против 99,7. При плотных чекпойнтах каждый тур переиспользует почти весь префикс, генерация
короткая (256 токенов), и окно/верификация драфтера дороже выигрыша.
