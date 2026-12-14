# IMPL_PLAN U6-q36-conv-cache

## Что известно (read-only)
- Движок: `src/qwen35/q36_engine.cu` (5893 стр.); состояние запроса: квантованный KV `kq/vq`
  [kvh][ctx][HD/32][block_bytes] + свёрточные `hist` + рекуррентные (ssm) состояния; позиция/окно — `rs.kv`, `ctx`.
- Образец полного кэша в маленьком движке: `src/hy4flash_gguf/engine.cpp` — `kv_snapshot` в host-вектора,
  опции `--conversation-cache-mib/--conversation-cache-slots` (строки 1406, 1726), pre/post-снимки.
- В главном движке (`generate.cpp`) механика зрелая: чекпойнты префикса, пул, tail-чекпойнт, park; отсюда — контракт
  «reused ≈ prompt − 1».

## План (SRP: новый файл, q36 только подключает)
1. `src/qwen35/q36_conv_cache.cuh` (+ .cu): снимок/восстановление состояния запроса — KV-буферы, hist, ssm;
   снимок пишется в pinned host по позициям чекпойнтов (каждый `--prompt-cache-every N`, tail),
   учёт бюджета `--conversation-cache-mib`, вытеснение LRU, слоты.
2. Хуки в q36-серв-цикле (3 точки): после prefill-чанка — сниму чекпойнт; на запрос — поиск префикса и
   `reused = len(common)`; загрузка снимка в VRAM перед чтением дельты.
3. Совместимость: без флагов — путь побитово прежний (default-off), счётчики reused/checkpoints в строке
   `prompt N = R reused + ...`.
4. Паритет: ответы на temp 0 при кэше и без — по content-sha на 32k (при недетерминизме карты — сравнение
   cold-recall-пробы, как в U4/PR).

## Приёмка
- FAST: Huihui агентный S2 ≤100 с, reused>0 на турах 2–5 (эталон 189,4 с / 0 reused).
- FULL 200k (Huihui super-chunk 8): без регресса pp/tg/needle.
- N-ревью C1–C10; speed gate +4 %.

## Риск
- Снимок KV в RAM: Huihui 32k ≈ 0.3–0.6 ГиБ на чекпойнт → бюджет 4096 МиБ даёт 7–10 чекпойнтов; tail-чекпойнт
  обязателен. Рекуррентные состояние и conv-hist — сверить по гистограмме отпечатков (не по коду).
