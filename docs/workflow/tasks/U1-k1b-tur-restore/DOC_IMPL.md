# DOC_IMPL U1-k1b-tur-restore (шаг 1: диагностика)

## Что сделано
`engine/src/q4lite/q4_serve.hpp` (наш q4lite-слой): при `STRATA_Q4_PROFILE=1` serve печатает в stderr профиль
стадий prefill каждого запроса — `strata profile: prefill N rows (M reused):` + `E.profile_report(true)`.
Профилировщик и метки стадий уже существуют (bench-путь печатал его; в serve он был молчалив). Поведение,
флаги движка и ответы не меняются — только вывод диагностики.

## Зачем
План U1 требует сначала установить, где тур теряет 8–11 с: prefill дельты (PLE gather/hash, GEMM экспертов,
attention) или restore чекпойнта. Без этого любая правка была бы слепой.

## SRP
Правка — в q4lite-файле serve (наш слой), ядро (forward) не тронуто; общий generate.cpp не менялся.

## Следующие шаги (по данным профиля)
- Если доминирует restore: проверить политику `STRATA_CKPT_POOL_READY`/park_pool_plan при conversation cache
  (готовый тур-чекпойнт в RAM) и перекрытие копии с prefill дельты.
- Если доминирует prefill: передать данные в U2 (fused-порог дельт 1024) и закрыть U1 как no_change с evidence.
