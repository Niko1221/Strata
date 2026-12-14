# TASK_IDEA R2-q36-upstream-sync

## Факт
Наш форк-main несёт СТАРУЮ версию `engine/src/qwen35/q36_engine.cu`: diff к апстриму v0.2.28 —
2005 вставок / 1770 удалений (это не только наши adapter/trace: при мерже 209be8e61 файл остался форковым,
и новые возможности апстрима в форк НЕ попали). Что потеряно (найдено чтением upstream-файла):
- GDN-чекпойнт-ring: `STRATA_Q36_CKPT_N/EVERY`, `ckpt_save/ckpt_maybe/ckpt_resume`;
- `resume_len()` + `pick_session()` по чекпойнтам: новый промпт возобновляется из новейшего чекпойнта ≤ общего
  префикса, хвост отбрасывается, attention-KV НЕ копируется (ячейки перезаписываются по мере чтения — причинность);
- `kv_mode`/`--kv-type` с ksc/vsc (масштабы KV) в Sess.
Проверено на чистой апстрим-сборке (`G:/tmp/build-up028`): с `STRATA_Q36_CKPT_N=4` агентный сценарий Huihui
даёт reused=16384 на турах 2–5 БЕЗ нашего кода.

## Сравнение алгоритмов (U6 наш vs upstream)
| аспект | наш q36_conv_cache (U6) | upstream GDN ring |
|---|---|---|
| что в снимке | KV attention (kc/vq байты) + conv/S/hlast | conv/S/hlast (ring) |
| память | 242,8 МиБ/slot (pageable) | килобайты/мегабайты, без KV |
| точка | каждая prefill-дельта (2048) | каждые CKPT_EVERY токенов (default 4096) + decode |
| откат | восстановление KV-копий | уверенность в причинности: KV ячеек >p перезаписываются до чтения |
| зрелость | self-made, диагностика u6dbg | в апстриме, resume_len/pick_session, инвалидация суффиксов |
Вывод: upstream-реализация лучше по памяти и зрелости; наш U6 — дублирование (ARCHIVED).

## Задача R2
Влить upstream-версию q36_engine.cu в форк, вернув поверх неё наши точки: route adapter
(q36_route_adapter.cuh), divergence trace (opt-in), прочие форк-хуки — проверить список по диффу 209..main.
Приёмка: Huihui агент reused>0 (как на up028), скорость не хуже форк-эталона (123,7 с U6/189,4 базовый),
q36 190k needle OK; q4lite не затронут.

## Сравнение сборок (07.12, ночь)
- R2-сборка = форк + upstream q36_engine.cu: reuse ЕСТЬ (reused 16384/20480), но агент медленный:
  195,3 с, pp 280–370, tg 12–14; лог: «ignoring --super-chunk (not an option of this engine)», слотов 9,
  «prompt experts on the fused int8 kernels».
- Форк-сборка (наш q36): агент 123,7 с (с нашim U6-ring), pp 630–730, tg 22; слотов 28;
  «super-chunk 8 x 2048», «prompt experts on the native grouped kernels».
Вывод: форк-линия q36 НОВЕЕ по производительности (super-chunk, native grouped, больше слотов), upstream — по
reuse (GDN-ring). Лучшее из двух = форк-линия + перенос upstream-механизма: Ckpt-ring (conv/S/hlast, без KV —
память МБ вместо 242,8 МиБ), ckpt_save/maybe/at_or_below/resume, resume_len/pick_session, вызовы ckpt_maybe.
Наш U6-ring затем заменяется (ARCHIVED).
